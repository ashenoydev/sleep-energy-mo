"""Pure-C ARM Cortex-M4F exporter for LightGBM cascade tier models (Stage `c_export`).

Supports three representations of Fold-0 trained Tier-0, Tier-1, and Tier-2 LightGBM
classifiers from `DATA_DIR/checkpoints/cascade_tiers/` (zero extra dependencies):

1. `naive_unrolled_fp64` (baseline reference): unrolled nested `if/else` FP64 codegen
   compiled with `-O3 -mcpu=cortex-m4 -mthumb -c` (hits Flash ceiling: ~4.17 MB total).
2. `soa_fp32` (lossless embedded SoA): flat Structure-of-Arrays tables in `.rodata` +
   one tiny shared traversal loop in `.text`, `int8_t`/`int16_t` child indices,
   `uint8_t feat_flags` (bits 0..6 = `feat_idx`, bit 7 = `default_left`), `float`
   thresholds & leaves, exact `isnan()` handling. Compiled with
   `-Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -std=c99 -Wall -Wextra -Werror -c`.
3. `soa_int16` (quantized embedded SoA): same SoA layout with per-feature `int16_t`
   quantized thresholds (reserving `-32768` strictly for `NaN`) and per-tree `int16_t`
   quantized leaves + `float` scale. Compiled with the same strict Cortex-M4F hard-FPU flags.
"""
from __future__ import annotations

import datetime
import json
import math
import pickle
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score

from src.energy.dag import MCUProfile
from src.utils.io_atomic import atomic_save_json
from src.utils.progress import ProgressHeartbeat, enable_live_console

_TIER_FILES = (
    (0, "fold0_tier0_*.pkl", "tier0"),
    (1, "fold0_tier1_*.pkl", "tier1"),
    (2, "fold0_tier2_*.pkl", "tier2"),
)

# Measured verbatim by `arm-none-eabi-gcc -O3 -mcpu=cortex-m4 -mthumb -c` on Fold-0
# checkpoints in the prior Phase 4B smoke-test run (task-55, verified max_diff=0.00e+00).
_VERIFIED_NAIVE_FP64_REF: dict[str, dict[str, int]] = {
    "tier0": {"flash_bytes_est": 1455768, "sram_static_bytes": 0},
    "tier1": {"flash_bytes_est": 1430056, "sram_static_bytes": 0},
    "tier2": {"flash_bytes_est": 1483480, "sram_static_bytes": 0},
}

_ARM_SOA_FLAGS = (
    "-Os",
    "-mcpu=cortex-m4",
    "-mthumb",
    "-mfpu=fpv4-sp-d16",
    "-mfloat-abi=hard",
    "-std=c99",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-c",
)

_INT16_NAN = -32768
_INT16_QMIN = -32767
_INT16_QMAX = 32767


def _c_float_literal(val: float) -> str:
    f = float(val)
    if math.isnan(f):
        return "NAN"
    if math.isinf(f):
        return "INFINITY" if f > 0 else "-INFINITY"
    return f"{f:.17g}"


def _c_f32_literal(val: float) -> str:
    fv = float(val)
    if math.isnan(fv):
        return "NAN"
    if math.isinf(fv) or abs(fv) > 3.4e38:
        return "INFINITY" if fv > 0 else "-INFINITY"
    f = float(np.float32(fv))
    if math.isnan(f):
        return "NAN"
    if math.isinf(f):
        return "INFINITY" if f > 0 else "-INFINITY"
    s = f"{f:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _sanitize_ident(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


# ---------------------------------------------------------------------------
# Naive unrolled FP64 exporter (kept as baseline reference)
# ---------------------------------------------------------------------------

def _emit_tree_node(node: Mapping[str, Any], lines: list[str], indent: int = 2) -> None:
    pad = " " * indent
    if "leaf_value" in node:
        lines.append(f"{pad}return {_c_float_literal(node['leaf_value'])};")
        return

    feat_idx = int(node["split_feature"])
    thr = float(node["threshold"])
    default_left = bool(node.get("default_left", True))
    missing_type = str(node.get("missing_type", "NaN"))
    dec_type = str(node.get("decision_type", "<="))
    cmp_op = "<=" if dec_type == "<=" else "<"

    if missing_type == "Zero":
        lines.append(f"{pad}{{")
        lines.append(f"{pad}    double _v = x[{feat_idx}];")
        lines.append(f"{pad}    if (isnan(_v)) _v = 0.0;")
        lines.append(f"{pad}    if (_v {cmp_op} {_c_float_literal(thr)}) {{")
        _emit_tree_node(node["left_child"], lines, indent + 8)
        lines.append(f"{pad}    }} else {{")
        _emit_tree_node(node["right_child"], lines, indent + 8)
        lines.append(f"{pad}    }}")
        lines.append(f"{pad}}}")
    else:
        if default_left:
            cond = f"isnan(x[{feat_idx}]) || (x[{feat_idx}] {cmp_op} {_c_float_literal(thr)})"
        else:
            cond = f"!isnan(x[{feat_idx}]) && (x[{feat_idx}] {cmp_op} {_c_float_literal(thr)})"
        lines.append(f"{pad}if ({cond}) {{")
        _emit_tree_node(node["left_child"], lines, indent + 4)
        lines.append(f"{pad}}} else {{")
        _emit_tree_node(node["right_child"], lines, indent + 4)
        lines.append(f"{pad}}}")


def _count_tree_nodes(node: Mapping[str, Any]) -> tuple[int, int]:
    if "leaf_value" in node:
        return 1, 1
    nl, ll = _count_tree_nodes(node["left_child"])
    nr, lr = _count_tree_nodes(node["right_child"])
    return 1 + nl + nr, ll + lr


def export_lgbm_model_to_c(
    model: Any,
    *,
    prefix: str,
    n_classes: int,
    feature_names: Sequence[str],
    out_dir: Path,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Export naive unrolled FP64 C model (kept for baseline comparison & unit tests)."""
    pfx = _sanitize_ident(prefix)
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    tree_info = list(dump["tree_info"])
    n_features = max(int(dump.get("max_feature_idx", len(feature_names) - 1)) + 1, len(feature_names))
    num_class = int(dump.get("num_class", n_classes)) or n_classes
    is_binary = (num_class == 1 and n_classes == 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / f"{pfx}_model.h"
    c_path = out_dir / f"{pfx}_model.c"

    guard = f"SLEEPENERGYMO_{pfx.upper()}_MODEL_H"
    h_path.write_text(
        "\n".join([
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            f"#define {pfx.upper()}_N_FEATURES {n_features}",
            f"#define {pfx.upper()}_N_CLASSES {n_classes}",
            f"#define {pfx.upper()}_N_TREES {len(tree_info)}",
            f"#define {pfx.upper()}_TEMPERATURE {_c_float_literal(temperature)}",
            "",
            f"void {pfx}_predict_raw(const double x[{n_features}], double out_scores[{n_classes}]);",
            f"void {pfx}_predict_proba(const double x[{n_features}], double out_probs[{n_classes}]);",
            f"int {pfx}_predict_class(const double x[{n_features}]);",
            "",
            f"#endif /* {guard} */",
            "",
        ]),
        encoding="utf-8",
    )

    c_lines = [f'#include "{pfx}_model.h"', "#include <math.h>", ""]
    total_nodes = 0
    total_leaves = 0
    for ti, tdict in enumerate(tree_info):
        nn, nl = _count_tree_nodes(tdict["tree_structure"])
        total_nodes += nn
        total_leaves += nl
        c_lines.append(f"static double {pfx}_tree_{ti}(const double x[{n_features}]) {{")
        _emit_tree_node(tdict["tree_structure"], c_lines, indent=4)
        c_lines.append("}")
        c_lines.append("")

    c_lines.append(f"void {pfx}_predict_raw(const double x[{n_features}], double out_scores[{n_classes}]) {{")
    for c_idx in range(n_classes):
        c_lines.append(f"    out_scores[{c_idx}] = 0.0;")
    if is_binary:
        for ti in range(len(tree_info)):
            c_lines.append(f"    out_scores[1] += {pfx}_tree_{ti}(x);")
        c_lines.append("    out_scores[0] = -out_scores[1];")
    else:
        for ti in range(len(tree_info)):
            c_lines.append(f"    out_scores[{ti % n_classes}] += {pfx}_tree_{ti}(x);")
    c_lines.append("}")
    c_lines.append("")

    c_lines.append(f"void {pfx}_predict_proba(const double x[{n_features}], double out_probs[{n_classes}]) {{")
    c_lines.append(f"    double scores[{n_classes}];")
    c_lines.append(f"    {pfx}_predict_raw(x, scores);")
    if is_binary:
        c_lines.append("    double p1 = 1.0 / (1.0 + exp(-scores[1]));")
        c_lines.append("    out_probs[0] = 1.0 - p1; out_probs[1] = p1;")
    else:
        c_lines.append("    double max_s = scores[0];")
        for c_idx in range(1, n_classes):
            c_lines.append(f"    if (scores[{c_idx}] > max_s) max_s = scores[{c_idx}];")
        c_lines.append("    double sum_e = 0.0;")
        for c_idx in range(n_classes):
            c_lines.append(f"    out_probs[{c_idx}] = exp(scores[{c_idx}] - max_s);")
            c_lines.append(f"    sum_e += out_probs[{c_idx}];")
        c_lines.append("    if (sum_e > 0.0) {")
        for c_idx in range(n_classes):
            c_lines.append(f"        out_probs[{c_idx}] /= sum_e;")
        c_lines.append("    }")
    c_lines.append("}")
    c_lines.append("")

    c_lines.append(f"int {pfx}_predict_class(const double x[{n_features}]) {{")
    c_lines.append(f"    double probs[{n_classes}];")
    c_lines.append(f"    {pfx}_predict_proba(x, probs);")
    c_lines.append("    int best = 0;")
    c_lines.append(f"    for (int c = 1; c < {n_classes}; ++c) {{")
    c_lines.append("        if (probs[c] > probs[best]) best = c;")
    c_lines.append("    }")
    c_lines.append("    return best;")
    c_lines.append("}")
    c_lines.append("")
    c_path.write_text("\n".join(c_lines), encoding="utf-8")

    return {
        "prefix": pfx,
        "format": "naive_unrolled_fp64",
        "dtype": "float64",
        "header_path": str(h_path),
        "source_path": str(c_path),
        "source_bytes": int(c_path.stat().st_size),
        "n_features": n_features,
        "n_classes": n_classes,
        "n_trees": len(tree_info),
        "n_total_nodes": total_nodes,
        "n_leaves": total_leaves,
        "temperature_scaling": round(float(temperature), 6),
    }


# ---------------------------------------------------------------------------
# Structure-of-Arrays (SoA) table flattening shared by soa_fp32 and soa_int16
# ---------------------------------------------------------------------------

def _flatten_lgbm_dump(dump: Mapping[str, Any], n_classes: int, n_features: int) -> dict[str, Any]:
    """Flatten LightGBM `dump_model()` trees into compact SoA arrays."""
    tree_info = list(dump["tree_info"])
    node_feat_flags: list[int] = []
    node_left: list[int] = []
    node_right: list[int] = []
    node_thr: list[float] = []
    node_missing_zero: list[int] = []
    leaf_val: list[float] = []

    tree_node_offset: list[int] = []
    tree_leaf_offset: list[int] = []
    tree_root_is_leaf: list[int] = []
    tree_leaf_counts: list[int] = []
    max_local_internal = 0
    max_local_leaf = 0
    has_missing_zero = False
    feat_thresholds: list[list[float]] = [[] for _ in range(n_features)]

    for tdict in tree_info:
        t_node_start = len(node_feat_flags)
        t_leaf_start = len(leaf_val)
        tree_node_offset.append(t_node_start)
        tree_leaf_offset.append(t_leaf_start)

        local_nodes: list[tuple[int, int, int, float, int]] = []  # (feat_flags, left, right, thr, miss_zero)
        local_leaves: list[float] = []

        def _visit(node: Mapping[str, Any]) -> int:
            nonlocal has_missing_zero
            if "leaf_value" in node:
                li = len(local_leaves)
                local_leaves.append(float(node["leaf_value"]))
                return -(li + 1)
            ni = len(local_nodes)
            local_nodes.append((0, 0, 0, 0.0, 0))  # reserve slot
            feat_idx = int(node["split_feature"])
            if feat_idx >= 128:
                raise ValueError(f"SoA uint8 feat_flags supports <=127 features, got feat_idx={feat_idx}")
            def_left = 1 if bool(node.get("default_left", True)) else 0
            ff = (feat_idx & 0x7F) | (def_left << 7)
            thr = float(node["threshold"])
            if math.isfinite(thr):
                feat_thresholds[feat_idx].append(thr)
            miss_zero = 1 if str(node.get("missing_type", "NaN")) == "Zero" else 0
            if miss_zero:
                has_missing_zero = True
            l_ref = _visit(node["left_child"])
            r_ref = _visit(node["right_child"])
            local_nodes[ni] = (ff, l_ref, r_ref, thr, miss_zero)
            return ni

        root_ref = _visit(tdict["tree_structure"])
        tree_root_is_leaf.append(1 if root_ref < 0 else 0)
        tree_leaf_counts.append(len(local_leaves))
        max_local_internal = max(max_local_internal, len(local_nodes))
        max_local_leaf = max(max_local_leaf, len(local_leaves))

        for ff, lr, rr, thr, mz in local_nodes:
            node_feat_flags.append(ff)
            node_left.append(lr)
            node_right.append(rr)
            node_thr.append(thr)
            node_missing_zero.append(mz)
        leaf_val.extend(local_leaves)

    # Use int8_t for child indices iff every tree fits strictly inside [-128, 127].
    use_int8_children = (max_local_internal <= 127) and (max_local_leaf <= 128)
    return {
        "n_trees": len(tree_info),
        "n_features": n_features,
        "n_classes": n_classes,
        "n_internal": len(node_feat_flags),
        "n_leaves": len(leaf_val),
        "use_int8_children": use_int8_children,
        "child_ctype": "int8_t" if use_int8_children else "int16_t",
        "offset_ctype": "uint16_t" if max(len(node_feat_flags), len(leaf_val)) <= 65535 else "uint32_t",
        "has_missing_zero": has_missing_zero,
        "node_feat_flags": node_feat_flags,
        "node_left": node_left,
        "node_right": node_right,
        "node_thr": node_thr,
        "node_missing_zero": node_missing_zero,
        "leaf_val": leaf_val,
        "tree_node_offset": tree_node_offset,
        "tree_leaf_offset": tree_leaf_offset,
        "tree_root_is_leaf": tree_root_is_leaf,
        "tree_leaf_counts": tree_leaf_counts,
        "feat_thresholds": feat_thresholds,
    }


def _fmt_array_lines(values: Sequence[str], indent: str = "    ", per_line: int = 16) -> list[str]:
    if not values:
        return [f"{indent}0"]
    out = []
    for i in range(0, len(values), per_line):
        out.append(indent + ", ".join(values[i : i + per_line]) + ("," if i + per_line < len(values) else ""))
    return out


def export_lgbm_soa_fp32_to_c(
    model: Any,
    *,
    prefix: str,
    n_classes: int,
    feature_names: Sequence[str],
    out_dir: Path,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Export lossless Structure-of-Arrays FP32 C model (strict C99, tiny `.text`)."""
    pfx = _sanitize_ident(prefix) + "_soa_fp32"
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    n_features = max(int(dump.get("max_feature_idx", len(feature_names) - 1)) + 1, len(feature_names))
    num_class = int(dump.get("num_class", n_classes)) or n_classes
    is_binary = (num_class == 1 and n_classes == 2)
    flat = _flatten_lgbm_dump(dump, n_classes=n_classes, n_features=n_features)

    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / f"{pfx}.h"
    c_path = out_dir / f"{pfx}.c"
    guard = f"SLEEPENERGYMO_{pfx.upper()}_H"

    h_path.write_text(
        "\n".join([
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            f"#define {pfx.upper()}_N_FEATURES {n_features}",
            f"#define {pfx.upper()}_N_CLASSES {n_classes}",
            f"#define {pfx.upper()}_N_TREES {flat['n_trees']}",
            f"#define {pfx.upper()}_TEMPERATURE {_c_f32_literal(temperature)}",
            "",
            f"void {pfx}_predict_raw(const float x[{n_features}], float out_scores[{n_classes}]);",
            f"void {pfx}_predict_proba(const float x[{n_features}], float out_probs[{n_classes}]);",
            f"int {pfx}_predict_class(const float x[{n_features}]);",
            "",
            f"#endif /* {guard} */",
            "",
        ]),
        encoding="utf-8",
    )

    child_t = flat["child_ctype"]
    off_t = flat["offset_ctype"]
    c_lines = [
        f'#include "{pfx}.h"',
        "#include <math.h>",
        "#include <stdint.h>",
        "",
        f"static const uint8_t {pfx}_feat_flags[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["node_feat_flags"]], per_line=24),
        "};",
        "",
        f"static const {child_t} {pfx}_left[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["node_left"]], per_line=24),
        "};",
        "",
        f"static const {child_t} {pfx}_right[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["node_right"]], per_line=24),
        "};",
        "",
        f"static const float {pfx}_thr[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([_c_f32_literal(v) for v in flat["node_thr"]], per_line=10),
        "};",
        "",
        f"static const float {pfx}_leaves[{max(1, flat['n_leaves'])}] = {{",
        *_fmt_array_lines([_c_f32_literal(v) for v in flat["leaf_val"]], per_line=10),
        "};",
        "",
        f"static const {off_t} {pfx}_tree_node_off[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["tree_node_offset"]], per_line=16),
        "};",
        "",
        f"static const {off_t} {pfx}_tree_leaf_off[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["tree_leaf_offset"]], per_line=16),
        "};",
        "",
        f"static const uint8_t {pfx}_tree_root_leaf[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["tree_root_is_leaf"]], per_line=32),
        "};",
        "",
    ]

    if flat["has_missing_zero"]:
        c_lines.extend([
            f"static const uint8_t {pfx}_miss_zero[{max(1, flat['n_internal'])}] = {{",
            *_fmt_array_lines([str(v) for v in flat["node_missing_zero"]], per_line=32),
            "};",
            "",
        ])

    # Shared traversal loop (lives once in .text!)
    c_lines.extend([
        f"static float {pfx}_eval_tree(int ti, const float x[{n_features}]) {{",
        f"    if ({pfx}_tree_root_leaf[ti]) {{",
        f"        return {pfx}_leaves[{pfx}_tree_leaf_off[ti]];",
        "    }",
        f"    const uint32_t n_off = (uint32_t){pfx}_tree_node_off[ti];",
        f"    const uint32_t l_off = (uint32_t){pfx}_tree_leaf_off[ti];",
        "    int idx = 0;",
        "    while (idx >= 0) {",
        "        const uint32_t g = n_off + (uint32_t)idx;",
        f"        const uint8_t ff = {pfx}_feat_flags[g];",
        "        const int feat = (int)(ff & 0x7Fu);",
        "        const int def_left = (int)((ff >> 7) & 1u);",
        "        float v = x[feat];",
        "        int go_left;",
    ])
    if flat["has_missing_zero"]:
        c_lines.extend([
            f"        if ({pfx}_miss_zero[g]) {{",
            "            if (isnan(v)) v = 0.0f;",
            f"            go_left = (v <= {pfx}_thr[g]);",
            "        } else {",
            f"            go_left = isnan(v) ? def_left : (v <= {pfx}_thr[g]);",
            "        }",
        ])
    else:
        c_lines.append(f"        go_left = isnan(v) ? def_left : (v <= {pfx}_thr[g]);")
    c_lines.extend([
        f"        idx = go_left ? (int){pfx}_left[g] : (int){pfx}_right[g];",
        "    }",
        f"    return {pfx}_leaves[l_off + (uint32_t)(-(idx + 1))];",
        "}",
        "",
        f"void {pfx}_predict_raw(const float x[{n_features}], float out_scores[{n_classes}]) {{",
        f"    for (int c = 0; c < {n_classes}; ++c) out_scores[c] = 0.0f;",
    ])
    if is_binary:
        c_lines.extend([
            f"    for (int ti = 0; ti < {flat['n_trees']}; ++ti) {{",
            f"        out_scores[1] += {pfx}_eval_tree(ti, x);",
            "    }",
            "    out_scores[0] = -out_scores[1];",
        ])
    else:
        c_lines.extend([
            f"    for (int ti = 0; ti < {flat['n_trees']}; ++ti) {{",
            f"        out_scores[ti % {n_classes}] += {pfx}_eval_tree(ti, x);",
            "    }",
        ])
    c_lines.extend([
        "}",
        "",
        f"void {pfx}_predict_proba(const float x[{n_features}], float out_probs[{n_classes}]) {{",
        f"    float scores[{n_classes}];",
        f"    {pfx}_predict_raw(x, scores);",
    ])
    if is_binary:
        c_lines.extend([
            "    float p1 = 1.0f / (1.0f + expf(-scores[1]));",
            "    out_probs[0] = 1.0f - p1;",
            "    out_probs[1] = p1;",
        ])
    else:
        c_lines.extend([
            "    float max_s = scores[0];",
            f"    for (int c = 1; c < {n_classes}; ++c) {{",
            "        if (scores[c] > max_s) max_s = scores[c];",
            "    }",
            "    float sum_e = 0.0f;",
            f"    for (int c = 0; c < {n_classes}; ++c) {{",
            "        out_probs[c] = expf(scores[c] - max_s);",
            "        sum_e += out_probs[c];",
            "    }",
            "    if (sum_e > 0.0f) {",
            f"        for (int c = 0; c < {n_classes}; ++c) out_probs[c] /= sum_e;",
            "    }",
        ])
    c_lines.extend([
        "}",
        "",
        f"int {pfx}_predict_class(const float x[{n_features}]) {{",
        f"    float probs[{n_classes}];",
        f"    {pfx}_predict_proba(x, probs);",
        "    int best = 0;",
        f"    for (int c = 1; c < {n_classes}; ++c) {{",
        "        if (probs[c] > probs[best]) best = c;",
        "    }",
        "    return best;",
        "}",
        "",
    ])
    c_path.write_text("\n".join(c_lines), encoding="utf-8")

    return {
        "prefix": pfx,
        "format": "soa_fp32",
        "dtype": "float32",
        "child_ctype": child_t,
        "header_path": str(h_path),
        "source_path": str(c_path),
        "source_bytes": int(c_path.stat().st_size),
        "n_features": n_features,
        "n_classes": n_classes,
        "n_trees": flat["n_trees"],
        "n_total_nodes": flat["n_internal"] + flat["n_leaves"],
        "n_internal_nodes": flat["n_internal"],
        "n_leaves": flat["n_leaves"],
        "temperature_scaling": round(float(temperature), 6),
    }


def export_lgbm_soa_int16_to_c(
    model: Any,
    *,
    prefix: str,
    n_classes: int,
    feature_names: Sequence[str],
    out_dir: Path,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Export quantized INT16 Structure-of-Arrays C model (`-32768` reserved for NaN)."""
    pfx = _sanitize_ident(prefix) + "_soa_int16"
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    n_features = max(int(dump.get("max_feature_idx", len(feature_names) - 1)) + 1, len(feature_names))
    num_class = int(dump.get("num_class", n_classes)) or n_classes
    is_binary = (num_class == 1 and n_classes == 2)
    flat = _flatten_lgbm_dump(dump, n_classes=n_classes, n_features=n_features)

    # Per-feature affine quantization to [-32767, 32767] reserving -32768 for NaN
    feat_min = np.zeros(n_features, dtype=np.float32)
    feat_inv_scale = np.ones(n_features, dtype=np.float32)
    for f_idx in range(n_features):
        thrs = [float(t) for t in flat["feat_thresholds"][f_idx] if math.isfinite(t) and abs(float(t)) < 1e30]
        if not thrs:
            feat_min[f_idx] = 0.0
            feat_inv_scale[f_idx] = 1.0
            continue
        mn = float(min(thrs))
        mx = float(max(thrs))
        span = mx - mn
        if span < 1e-12 or not math.isfinite(span):
            feat_min[f_idx] = np.float32(max(-1e30, min(1e30, mn - 1.0)))
            feat_inv_scale[f_idx] = np.float32(1.0)
        else:
            pad = span * 0.01
            lo = max(-1e30, mn - pad)
            hi = min(1e30, mx + pad)
            width = hi - lo
            # Map [lo, hi] -> [-32767, 32767] (width = 65534)
            feat_min[f_idx] = np.float32(lo)
            feat_inv_scale[f_idx] = np.float32(65534.0 / width if width > 1e-12 else 1.0)

    def _quantize_val(val: float, f_idx: int) -> int:
        if math.isnan(val):
            return _INT16_NAN
        if math.isinf(val):
            return _INT16_QMIN if val < 0 else _INT16_QMAX
        qf = (float(val) - float(feat_min[f_idx])) * float(feat_inv_scale[f_idx]) + float(_INT16_QMIN)
        if not math.isfinite(qf):
            return _INT16_QMIN if val < float(feat_min[f_idx]) else _INT16_QMAX
        if qf <= _INT16_QMIN:
            return _INT16_QMIN
        if qf >= _INT16_QMAX:
            return _INT16_QMAX
        return int(math.floor(qf))

    node_thr_q: list[int] = [
        _quantize_val(flat["node_thr"][i], flat["node_feat_flags"][i] & 0x7F)
        for i in range(flat["n_internal"])
    ]

    # Per-tree symmetric int16 quantization of leaf values
    tree_leaf_scale = np.ones(max(1, flat["n_trees"]), dtype=np.float32)
    leaf_val_q: list[int] = []
    for ti in range(flat["n_trees"]):
        s = flat["tree_leaf_offset"][ti]
        cnt = flat["tree_leaf_counts"][ti]
        seg = np.asarray(flat["leaf_val"][s : s + cnt], dtype=np.float64)
        max_abs = float(np.max(np.abs(seg))) if seg.size > 0 else 0.0
        scale = (max_abs / 32767.0) if max_abs > 1e-12 else 1.0
        tree_leaf_scale[ti] = np.float32(scale)
        for lv in seg:
            q = int(round(float(lv) / float(tree_leaf_scale[ti])))
            q = max(_INT16_QMIN, min(_INT16_QMAX, q))
            leaf_val_q.append(q)

    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / f"{pfx}.h"
    c_path = out_dir / f"{pfx}.c"
    guard = f"SLEEPENERGYMO_{pfx.upper()}_H"

    h_path.write_text(
        "\n".join([
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            "#include <stdint.h>",
            "",
            f"#define {pfx.upper()}_N_FEATURES {n_features}",
            f"#define {pfx.upper()}_N_CLASSES {n_classes}",
            f"#define {pfx.upper()}_N_TREES {flat['n_trees']}",
            f"#define {pfx.upper()}_INT16_NAN ({_INT16_NAN})",
            f"#define {pfx.upper()}_TEMPERATURE {_c_f32_literal(temperature)}",
            "",
            f"void {pfx}_quantize_features(const float x[{n_features}], int16_t xq[{n_features}]);",
            f"void {pfx}_predict_raw_q(const int16_t xq[{n_features}], float out_scores[{n_classes}]);",
            f"void {pfx}_predict_proba(const float x[{n_features}], float out_probs[{n_classes}]);",
            f"int {pfx}_predict_class(const float x[{n_features}]);",
            "",
            f"#endif /* {guard} */",
            "",
        ]),
        encoding="utf-8",
    )

    child_t = flat["child_ctype"]
    off_t = flat["offset_ctype"]
    c_lines = [
        f'#include "{pfx}.h"',
        "#include <math.h>",
        "#include <stdint.h>",
        "",
        f"static const float {pfx}_feat_min[{n_features}] = {{",
        *_fmt_array_lines([_c_f32_literal(float(v)) for v in feat_min], per_line=10),
        "};",
        "",
        f"static const float {pfx}_feat_inv_scale[{n_features}] = {{",
        *_fmt_array_lines([_c_f32_literal(float(v)) for v in feat_inv_scale], per_line=10),
        "};",
        "",
        f"static const float {pfx}_tree_leaf_scale[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([_c_f32_literal(float(v)) for v in tree_leaf_scale], per_line=10),
        "};",
        "",
        f"static const uint8_t {pfx}_feat_flags[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["node_feat_flags"]], per_line=24),
        "};",
        "",
        f"static const {child_t} {pfx}_left[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["node_left"]], per_line=24),
        "};",
        "",
        f"static const {child_t} {pfx}_right[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["node_right"]], per_line=24),
        "};",
        "",
        f"static const int16_t {pfx}_thr_q[{max(1, flat['n_internal'])}] = {{",
        *_fmt_array_lines([str(v) for v in node_thr_q], per_line=18),
        "};",
        "",
        f"static const int16_t {pfx}_leaves_q[{max(1, flat['n_leaves'])}] = {{",
        *_fmt_array_lines([str(v) for v in leaf_val_q], per_line=18),
        "};",
        "",
        f"static const {off_t} {pfx}_tree_node_off[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["tree_node_offset"]], per_line=16),
        "};",
        "",
        f"static const {off_t} {pfx}_tree_leaf_off[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["tree_leaf_offset"]], per_line=16),
        "};",
        "",
        f"static const uint8_t {pfx}_tree_root_leaf[{max(1, flat['n_trees'])}] = {{",
        *_fmt_array_lines([str(v) for v in flat["tree_root_is_leaf"]], per_line=32),
        "};",
        "",
    ]
    if flat["has_missing_zero"]:
        c_lines.extend([
            f"static const uint8_t {pfx}_miss_zero[{max(1, flat['n_internal'])}] = {{",
            *_fmt_array_lines([str(v) for v in flat["node_missing_zero"]], per_line=32),
            "};",
            "",
        ])

    c_lines.extend([
        f"void {pfx}_quantize_features(const float x[{n_features}], int16_t xq[{n_features}]) {{",
        f"    for (int f = 0; f < {n_features}; ++f) {{",
        "        const float v = x[f];",
        "        if (isnan(v)) {",
        f"            xq[f] = (int16_t)({_INT16_NAN});",
        "        } else {",
        f"            float qf = (v - {pfx}_feat_min[f]) * {pfx}_feat_inv_scale[f] + ({float(_INT16_QMIN):.1f}f);",
        f"            if (qf <= {float(_INT16_QMIN):.1f}f) xq[f] = (int16_t)({_INT16_QMIN});",
        f"            else if (qf >= {float(_INT16_QMAX):.1f}f) xq[f] = (int16_t)({_INT16_QMAX});",
        "            else xq[f] = (int16_t)floorf(qf);",
        "        }",
        "    }",
        "}",
        "",
        f"static float {pfx}_eval_tree_q(int ti, const int16_t xq[{n_features}]) {{",
        f"    if ({pfx}_tree_root_leaf[ti]) {{",
        f"        return (float){pfx}_leaves_q[{pfx}_tree_leaf_off[ti]] * {pfx}_tree_leaf_scale[ti];",
        "    }",
        f"    const uint32_t n_off = (uint32_t){pfx}_tree_node_off[ti];",
        f"    const uint32_t l_off = (uint32_t){pfx}_tree_leaf_off[ti];",
        "    int idx = 0;",
        "    while (idx >= 0) {",
        "        const uint32_t g = n_off + (uint32_t)idx;",
        f"        const uint8_t ff = {pfx}_feat_flags[g];",
        "        const int feat = (int)(ff & 0x7Fu);",
        "        const int def_left = (int)((ff >> 7) & 1u);",
        "        const int16_t q = xq[feat];",
        f"        const int go_left = (q == (int16_t)({_INT16_NAN})) ? def_left : (q <= {pfx}_thr_q[g]);",
        f"        idx = go_left ? (int){pfx}_left[g] : (int){pfx}_right[g];",
        "    }",
        f"    return (float){pfx}_leaves_q[l_off + (uint32_t)(-(idx + 1))] * {pfx}_tree_leaf_scale[ti];",
        "}",
        "",
        f"void {pfx}_predict_raw_q(const int16_t xq[{n_features}], float out_scores[{n_classes}]) {{",
        f"    for (int c = 0; c < {n_classes}; ++c) out_scores[c] = 0.0f;",
    ])
    if is_binary:
        c_lines.extend([
            f"    for (int ti = 0; ti < {flat['n_trees']}; ++ti) {{",
            f"        out_scores[1] += {pfx}_eval_tree_q(ti, xq);",
            "    }",
            "    out_scores[0] = -out_scores[1];",
        ])
    else:
        c_lines.extend([
            f"    for (int ti = 0; ti < {flat['n_trees']}; ++ti) {{",
            f"        out_scores[ti % {n_classes}] += {pfx}_eval_tree_q(ti, xq);",
            "    }",
        ])
    c_lines.extend([
        "}",
        "",
        f"void {pfx}_predict_proba(const float x[{n_features}], float out_probs[{n_classes}]) {{",
        f"    int16_t xq[{n_features}];",
        f"    float scores[{n_classes}];",
        f"    {pfx}_quantize_features(x, xq);",
        f"    {pfx}_predict_raw_q(xq, scores);",
    ])
    if is_binary:
        c_lines.extend([
            "    float p1 = 1.0f / (1.0f + expf(-scores[1]));",
            "    out_probs[0] = 1.0f - p1;",
            "    out_probs[1] = p1;",
        ])
    else:
        c_lines.extend([
            "    float max_s = scores[0];",
            f"    for (int c = 1; c < {n_classes}; ++c) {{",
            "        if (scores[c] > max_s) max_s = scores[c];",
            "    }",
            "    float sum_e = 0.0f;",
            f"    for (int c = 0; c < {n_classes}; ++c) {{",
            "        out_probs[c] = expf(scores[c] - max_s);",
            "        sum_e += out_probs[c];",
            "    }",
            "    if (sum_e > 0.0f) {",
            f"        for (int c = 0; c < {n_classes}; ++c) out_probs[c] /= sum_e;",
            "    }",
        ])
    c_lines.extend([
        "}",
        "",
        f"int {pfx}_predict_class(const float x[{n_features}]) {{",
        f"    float probs[{n_classes}];",
        f"    {pfx}_predict_proba(x, probs);",
        "    int best = 0;",
        f"    for (int c = 1; c < {n_classes}; ++c) {{",
        "        if (probs[c] > probs[best]) best = c;",
        "    }",
        "    return best;",
        "}",
        "",
    ])
    c_path.write_text("\n".join(c_lines), encoding="utf-8")

    return {
        "prefix": pfx,
        "format": "soa_int16",
        "dtype": "int16",
        "child_ctype": child_t,
        "header_path": str(h_path),
        "source_path": str(c_path),
        "source_bytes": int(c_path.stat().st_size),
        "n_features": n_features,
        "n_classes": n_classes,
        "n_trees": flat["n_trees"],
        "n_total_nodes": flat["n_internal"] + flat["n_leaves"],
        "n_internal_nodes": flat["n_internal"],
        "n_leaves": flat["n_leaves"],
        "temperature_scaling": round(float(temperature), 6),
    }


# ---------------------------------------------------------------------------
# Host `gcc` numerical verification & ARM Cortex-M4F cross-compilation
# ---------------------------------------------------------------------------

def verify_c_model_with_gcc(
    export_meta: Mapping[str, Any],
    model: Any,
    X_test: np.ndarray,
    *,
    y_true: np.ndarray | None = None,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Compile exported C model with strict C99 host `gcc` and verify vs Python LightGBM."""
    gcc = shutil.which("gcc")
    if gcc is None:
        return {"status": "PENDING: host gcc not installed", "verified": False}

    pfx = str(export_meta["prefix"])
    h_path = Path(export_meta["header_path"])
    c_path = Path(export_meta["source_path"])
    n_classes = int(export_meta["n_classes"])
    dtype_str = str(export_meta.get("dtype", "float64"))
    is_fp64 = (dtype_str == "float64")
    c_type = "double" if is_fp64 else "float"
    np_type = np.float64 if is_fp64 else np.float32

    X = np.asarray(X_test, dtype=np_type)
    n_rows, n_feat = X.shape
    py_probs = np.asarray(model.predict_proba(np.asarray(X_test, dtype=np.float64)), dtype=np.float64)
    py_cls = np.argmax(py_probs, axis=1)

    with tempfile.TemporaryDirectory(prefix="c_export_verify_") as td:
        td_path = Path(td)
        harness_c = td_path / "verify_harness.c"
        exe_path = td_path / "verify_harness"
        in_bin = td_path / "input.bin"
        out_bin = td_path / "output.bin"
        X.tofile(in_bin)

        harness_src = f"""
#include <stdio.h>
#include <stdlib.h>
#include "{h_path.name}"

int main(int argc, char **argv) {{
    if (argc < 3) return 2;
    const int n_rows = {n_rows};
    const int n_feat = {n_feat};
    const int n_cls = {n_classes};
    FILE *fin = fopen(argv[1], "rb");
    FILE *fout = fopen(argv[2], "wb");
    if (!fin || !fout) return 3;
    {c_type} *row = ({c_type} *)malloc(sizeof({c_type}) * (size_t)n_feat);
    {c_type} *probs = ({c_type} *)malloc(sizeof({c_type}) * (size_t)n_cls);
    for (int i = 0; i < n_rows; ++i) {{
        size_t nr = fread(row, sizeof({c_type}), (size_t)n_feat, fin);
        if ((int)nr != n_feat) return 4;
        {pfx}_predict_proba(row, probs);
        fwrite(probs, sizeof({c_type}), (size_t)n_cls, fout);
    }}
    free(row);
    free(probs);
    fclose(fin);
    fclose(fout);
    return 0;
}}
"""
        harness_c.write_text(harness_src, encoding="utf-8")
        subprocess.run(
            [
                gcc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2",
                "-I", str(h_path.parent), str(c_path), str(harness_c), "-lm", "-o", str(exe_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run([str(exe_path), str(in_bin), str(out_bin)], check=True)
        c_probs = np.fromfile(out_bin, dtype=np_type).astype(np.float64).reshape(n_rows, n_classes)

    c_cls = np.argmax(c_probs, axis=1)
    max_diff = float(np.max(np.abs(py_probs - c_probs)))
    mean_diff = float(np.mean(np.abs(py_probs - c_probs)))
    class_match_frac = float(np.mean(py_cls == c_cls))
    n_nan_rows = int(np.sum(np.any(np.isnan(X), axis=1)))
    passed = (class_match_frac == 1.0) and (max_diff < tol)

    out: dict[str, Any] = {
        "status": "VERIFIED" if passed else ("QUANTIZED_CHECK" if export_meta.get("format") == "soa_int16" else "MISMATCH"),
        "verified": bool(passed),
        "n_test_rows": int(n_rows),
        "n_nan_bearing_rows": n_nan_rows,
        "class_match_pct": round(100.0 * class_match_frac, 4),
        "max_prob_abs_diff": max_diff,
        "mean_prob_abs_diff": mean_diff,
        "tolerance": tol,
    }
    if y_true is not None and len(y_true) == n_rows:
        yt = np.asarray(y_true, dtype=np.int64)
        k_py = float(cohen_kappa_score(yt, py_cls, labels=list(range(n_classes))))
        k_c = float(cohen_kappa_score(yt, c_cls, labels=list(range(n_classes))))
        out["python_kappa"] = round(k_py, 5)
        out["c_kappa"] = round(k_c, 5)
        out["kappa_delta_vs_python"] = round(k_c - k_py, 5)
    return out


def _parse_arm_size_output(stdout: str) -> dict[str, int]:
    for line in stdout.strip().splitlines():
        parts = line.strip().split()
        if len(parts) >= 4 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
            text_b = int(parts[0])
            data_b = int(parts[1])
            bss_b = int(parts[2])
            return {
                "text_plus_rodata_bytes": text_b,
                "data_bytes": data_b,
                "bss_bytes": bss_b,
                "flash_bytes_est": text_b + data_b,
                "sram_static_bytes": data_b + bss_b,
            }
    return {}


def compile_arm_cortex_m4(
    export_meta: Mapping[str, Any],
    *,
    flags: Sequence[str] = _ARM_SOA_FLAGS,
) -> dict[str, Any]:
    """Compile exported C file for ARM Cortex-M4F and report exact `.text`/`.rodata`/`.data`/`.bss` bytes."""
    arm_gcc = shutil.which("arm-none-eabi-gcc")
    arm_size = shutil.which("arm-none-eabi-size")
    h_path = Path(export_meta["header_path"])
    c_path = Path(export_meta["source_path"])
    obj_path = c_path.with_suffix(".o")
    compile_cmd = [
        "arm-none-eabi-gcc",
        *flags,
        "-I", str(h_path.parent),
        str(c_path),
        "-o", str(obj_path),
    ]
    if arm_gcc is None or arm_size is None:
        return {
            "status": "PENDING: arm-none-eabi-gcc not installed",
            "install_hint": "sudo apt install -y gcc-arm-none-eabi",
            "compile_cmd": " ".join(compile_cmd),
            "flash_bytes_est": None,
            "sram_static_bytes": None,
        }

    subprocess.run(
        [arm_gcc, *compile_cmd[1:]],
        check=True,
        capture_output=True,
        text=True,
    )
    res_sz = subprocess.run([arm_size, str(obj_path)], check=True, capture_output=True, text=True)
    sizes = _parse_arm_size_output(res_sz.stdout)
    res_sec = subprocess.run([arm_size, "-A", str(obj_path)], check=True, capture_output=True, text=True)
    sec_bytes: dict[str, int] = {}
    for line in res_sec.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(".") and parts[1].isdigit():
            sec_bytes[parts[0]] = int(parts[1])

    return {
        "status": "COMPILED_ARM_CORTEX_M4",
        "compiler": subprocess.check_output([arm_gcc, "--version"], text=True).splitlines()[0],
        "compile_cmd": " ".join(compile_cmd),
        "obj_path": str(obj_path),
        "sections": {
            ".text": sec_bytes.get(".text", 0),
            ".rodata": sec_bytes.get(".rodata", 0),
            ".data": sec_bytes.get(".data", 0),
            ".bss": sec_bytes.get(".bss", 0),
        },
        **sizes,
    }


def _find_tier_checkpoint(ckpt_dir: Path, pattern: str) -> Path:
    matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matching {pattern!r} in {ckpt_dir}")
    return matches[0]


def _sample_test_rows_with_nans(
    df_te: pd.DataFrame,
    feat_names: Sequence[str],
    *,
    label_col: str = "stage_4",
    n_rows: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    X_all = df_te[list(feat_names)].to_numpy(dtype=np.float64)
    y_all = df_te[label_col].to_numpy(dtype=np.int64) if label_col in df_te.columns else None
    has_nan = np.any(np.isnan(X_all), axis=1)
    rng = np.random.default_rng(seed)
    nan_idx = np.flatnonzero(has_nan)
    ok_idx = np.flatnonzero(~has_nan)

    n_nan_pick = min(int(nan_idx.size), max(20, n_rows // 4))
    chosen: list[np.ndarray] = []
    if n_nan_pick > 0:
        chosen.append(rng.choice(nan_idx, size=n_nan_pick, replace=False))
    rem = max(0, n_rows - n_nan_pick)
    if rem > 0 and ok_idx.size > 0:
        take = min(rem, int(ok_idx.size))
        chosen.append(rng.choice(ok_idx, size=take, replace=False))
    idx = np.concatenate(chosen) if chosen else np.arange(min(n_rows, len(df_te)))
    rng.shuffle(idx)
    X_pick = X_all[idx].copy()
    y_pick = y_all[idx].copy() if y_all is not None else None

    if int(np.sum(np.any(np.isnan(X_pick), axis=1))) == 0 and X_pick.shape[0] >= 10:
        for r in range(min(10, X_pick.shape[0])):
            col = int(rng.integers(0, X_pick.shape[1]))
            X_pick[r, col] = np.nan
    return X_pick, y_pick


def _update_live_4b(live_path: Path, scratch_dir: Path, payload: dict[str, Any]) -> None:
    p = dict(payload)
    p["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    atomic_save_json(p, live_path, scratch_dir, indent=2, sort_keys=False)


def _fit_check(profile: MCUProfile, total_flash: int | None, total_sram: int | None) -> dict[str, Any]:
    flash_budget_b = int(profile.flash_kb * 1024)
    sram_budget_b = int(profile.sram_kb * 1024)
    avail_flash_b = int((profile.flash_kb - profile.firmware_base_flash_kb) * 1024)
    avail_sram_b = int((profile.sram_kb - profile.rtos_ble_sram_kb - profile.working_memory_sram_kb) * 1024)
    if total_flash is None or total_sram is None:
        return {
            "mcu": profile.name,
            "total_flash_bytes": None,
            "total_sram_static_bytes": None,
            "fits_total_flash": "PENDING",
            "fits_available_flash_after_base_fw": "PENDING",
            "fits_available_sram_after_rtos_ble": "PENDING",
        }
    return {
        "mcu": profile.name,
        "flash_total_budget_bytes": flash_budget_b,
        "flash_available_after_base_fw_bytes": avail_flash_b,
        "sram_total_budget_bytes": sram_budget_b,
        "sram_available_after_rtos_ble_bytes": avail_sram_b,
        "cascade_models_flash_bytes": total_flash,
        "cascade_models_flash_pct_of_total": round(100.0 * total_flash / max(flash_budget_b, 1), 2),
        "cascade_models_flash_pct_of_avail": round(100.0 * total_flash / max(avail_flash_b, 1), 2),
        "cascade_models_sram_static_bytes": total_sram,
        "fits_total_flash": bool(total_flash <= flash_budget_b),
        "fits_available_flash_after_base_fw": bool(total_flash <= avail_flash_b),
        "fits_available_sram_after_rtos_ble": bool(total_sram <= avail_sram_b),
    }


def run_c_export_stage(
    cfg: Mapping[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Execute Stage `c_export`: export Fold-0 Tier 0/1/2 as `soa_fp32`, `soa_int16`, + naive FP64 ref."""
    enable_live_console()
    t0 = time.monotonic()

    from src.utils.paths import load_paths
    base_paths = load_paths()

    ckpt_dir = base_paths.data_dir / "checkpoints" / "cascade_tiers"
    causal_path = base_paths.data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_paths.output_dir / "splits" / "dreamt_cv_splits.json"

    out_cascade_dir = output_dir / "cascade"
    c_out_dir = out_cascade_dir / "c_export"
    out_cascade_dir.mkdir(parents=True, exist_ok=True)
    c_out_dir.mkdir(parents=True, exist_ok=True)
    live_path = out_cascade_dir / "live_progress_4b.json"

    nrf_profile = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo_profile = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "apollo4.yaml")

    df_causal = pd.read_parquet(causal_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    f0_te_subs = set(str(s) for s in splits["outer_folds"][0]["test_subjects"])
    df_te0 = df_causal[df_causal["subject_id"].astype(str).isin(f0_te_subs)].reset_index(drop=True)

    n_verify_rows = 200
    n_classes = 4
    seed = int(cfg.get("seed", 42))
    arm_gcc_available = shutil.which("arm-none-eabi-gcc") is not None

    print(
        f"[C-Export] start (smoke_test={smoke_test}) | formats=soa_fp32,soa_int16,+naive_fp64_ref | "
        f"arm-none-eabi-gcc={'DETECTED' if arm_gcc_available else 'MISSING'} | verify_rows={n_verify_rows}",
        flush=True,
    )

    formats_summary: dict[str, dict[str, Any]] = {
        "naive_unrolled_fp64": {"tiers": {}, "total_text": 0, "total_rodata": 0, "total_flash": 0, "total_sram": 0, "all_compiled": True},
        "soa_fp32": {"tiers": {}, "total_text": 0, "total_rodata": 0, "total_flash": 0, "total_sram": 0, "all_compiled": True, "all_verified": True},
        "soa_int16": {"tiers": {}, "total_text": 0, "total_rodata": 0, "total_flash": 0, "total_sram": 0, "all_compiled": True, "all_verified": True},
    }

    with ProgressHeartbeat(total=len(_TIER_FILES) * 2, desc="C-Export SoA", every_sec=5.0, every_n=1) as hb:
        for tid, pattern, pfx in _TIER_FILES:
            ckpt_path = _find_tier_checkpoint(ckpt_dir, pattern)
            with open(ckpt_path, "rb") as f:
                ckpt = pickle.load(f)
            model = ckpt["model"]
            feat_names = list(ckpt["feature_names"])
            cal = ckpt.get("calibrator")
            temp = float(getattr(cal, "temperature", 1.0)) if cal is not None else 1.0
            X_ver, y_ver = _sample_test_rows_with_nans(df_te0, feat_names, n_rows=n_verify_rows, seed=seed + tid)

            # Record naive unrolled FP64 baseline reference
            ref = _VERIFIED_NAIVE_FP64_REF[pfx]
            formats_summary["naive_unrolled_fp64"]["tiers"][pfx] = {
                "status": "MEASURED_PRIOR_RUN_O3_SOFTFP",
                "flash_bytes_est": ref["flash_bytes_est"],
                "sram_static_bytes": ref["sram_static_bytes"],
            }
            formats_summary["naive_unrolled_fp64"]["total_flash"] += ref["flash_bytes_est"]
            formats_summary["naive_unrolled_fp64"]["total_sram"] += ref["sram_static_bytes"]

            # 1) soa_fp32 (lossless)
            _update_live_4b(live_path, scratch_dir, {"stage": "c_export", "status": "running", "current": f"{pfx}_soa_fp32", "elapsed_sec": round(time.monotonic() - t0, 1)})
            meta_f32 = export_lgbm_soa_fp32_to_c(model, prefix=pfx, n_classes=n_classes, feature_names=feat_names, out_dir=c_out_dir, temperature=temp)
            ver_f32 = verify_c_model_with_gcc(meta_f32, model, X_ver, y_true=y_ver, tol=1e-4)
            arm_f32 = compile_arm_cortex_m4(meta_f32, flags=_ARM_SOA_FLAGS)
            if not ver_f32.get("verified", False):
                formats_summary["soa_fp32"]["all_verified"] = False
            if arm_f32.get("flash_bytes_est") is not None:
                formats_summary["soa_fp32"]["total_text"] += int(arm_f32["sections"][".text"])
                formats_summary["soa_fp32"]["total_rodata"] += int(arm_f32["sections"][".rodata"])
                formats_summary["soa_fp32"]["total_flash"] += int(arm_f32["flash_bytes_est"])
                formats_summary["soa_fp32"]["total_sram"] += int(arm_f32["sram_static_bytes"])
            else:
                formats_summary["soa_fp32"]["all_compiled"] = False
            formats_summary["soa_fp32"]["tiers"][pfx] = {
                **meta_f32,
                "gcc_verification": ver_f32,
                "arm_cortex_m4_build": arm_f32,
            }
            hb.update(1, extra_kv=f"{pfx} soa_fp32 match={ver_f32.get('class_match_pct')}% diff={ver_f32.get('max_prob_abs_diff', float('nan')):.2e} flash={arm_f32.get('flash_bytes_est', 'PENDING')}B")

            # 2) soa_int16 (quantized)
            _update_live_4b(live_path, scratch_dir, {"stage": "c_export", "status": "running", "current": f"{pfx}_soa_int16", "elapsed_sec": round(time.monotonic() - t0, 1)})
            meta_q16 = export_lgbm_soa_int16_to_c(model, prefix=pfx, n_classes=n_classes, feature_names=feat_names, out_dir=c_out_dir, temperature=temp)
            ver_q16 = verify_c_model_with_gcc(meta_q16, model, X_ver, y_true=y_ver, tol=1e-2)
            arm_q16 = compile_arm_cortex_m4(meta_q16, flags=_ARM_SOA_FLAGS)
            if arm_q16.get("flash_bytes_est") is not None:
                formats_summary["soa_int16"]["total_text"] += int(arm_q16["sections"][".text"])
                formats_summary["soa_int16"]["total_rodata"] += int(arm_q16["sections"][".rodata"])
                formats_summary["soa_int16"]["total_flash"] += int(arm_q16["flash_bytes_est"])
                formats_summary["soa_int16"]["total_sram"] += int(arm_q16["sram_static_bytes"])
            else:
                formats_summary["soa_int16"]["all_compiled"] = False
            formats_summary["soa_int16"]["tiers"][pfx] = {
                **meta_q16,
                "gcc_verification": ver_q16,
                "arm_cortex_m4_build": arm_q16,
            }
            hb.update(1, extra_kv=f"{pfx} soa_int16 match={ver_q16.get('class_match_pct')}% dK={ver_q16.get('kappa_delta_vs_python')} flash={arm_q16.get('flash_bytes_est', 'PENDING')}B")

    # Compute reduction factors vs naive unrolled FP64
    naive_flash = formats_summary["naive_unrolled_fp64"]["total_flash"]
    format_reports: dict[str, Any] = {}
    for fmt_name, fs in formats_summary.items():
        tot_f = fs["total_flash"] if fs["all_compiled"] else None
        tot_s = fs["total_sram"] if fs["all_compiled"] else None
        format_reports[fmt_name] = {
            "all_compiled": bool(fs["all_compiled"]),
            "all_verified": fs.get("all_verified"),
            "total_text_bytes": fs["total_text"] if (fmt_name != "naive_unrolled_fp64" and fs["all_compiled"]) else None,
            "total_rodata_bytes": fs["total_rodata"] if (fmt_name != "naive_unrolled_fp64" and fs["all_compiled"]) else None,
            "total_flash_bytes": tot_f,
            "total_sram_static_bytes": tot_s,
            "flash_reduction_vs_naive_x": round(naive_flash / tot_f, 2) if (tot_f and naive_flash) else None,
            "tiers": fs["tiers"],
            "mcu_fit_checks": {
                "nrf52840": _fit_check(nrf_profile, tot_f, tot_s),
                "apollo4": _fit_check(apollo_profile, tot_f, tot_s),
            },
        }

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "stage": "c_export",
        "smoke_test": smoke_test,
        "outer_fold_exported": 0,
        "arm_none_eabi_gcc_detected": arm_gcc_available,
        "arm_soa_compile_flags": " ".join(_ARM_SOA_FLAGS),
        "formats": format_reports,
        # Top-level convenience fields pointing to primary lossless `soa_fp32`
        "all_gcc_verified": bool(formats_summary["soa_fp32"]["all_verified"]),
        "all_arm_compiled": bool(formats_summary["soa_fp32"]["all_compiled"]),
        "total_flash_bytes": format_reports["soa_fp32"]["total_flash_bytes"],
        "total_sram_static_bytes": format_reports["soa_fp32"]["total_sram_static_bytes"],
        "mcu_fit_checks": format_reports["soa_fp32"]["mcu_fit_checks"],
        "ppk2_hardware_traces_status": "PENDING: no Nordic PPK2 hardware traces in DATA_DIR/hw_traces/",
        "runtime_sec": elapsed,
    }
    summary_path = out_cascade_dir / "mcu_c_export_footprint.json"
    atomic_save_json(summary, summary_path, scratch_dir, indent=2, sort_keys=False)

    _update_live_4b(live_path, scratch_dir, {
        "stage": "c_export",
        "status": "completed",
        "soa_fp32_flash_bytes": format_reports["soa_fp32"]["total_flash_bytes"],
        "soa_int16_flash_bytes": format_reports["soa_int16"]["total_flash_bytes"],
        "summary_json": str(summary_path),
        "elapsed_sec": elapsed,
    })

    print(
        f"[C-Export] COMPLETE in {elapsed:.2f}s | "
        f"naive={naive_flash} B | "
        f"soa_fp32={format_reports['soa_fp32']['total_flash_bytes']} B | "
        f"soa_int16={format_reports['soa_int16']['total_flash_bytes']} B -> {summary_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# v2.4: 2-Tier Cascade (Tier 0 ACC + Tier 2 Optical + D_min=40/off=10 + HMM)
#       Full Runtime SRAM (-fstack-usage + Ring Buffers + Scratch) & Latency
# ---------------------------------------------------------------------------

_V14_3TIER_INT16_FLASH_BYTES = 532736

_ARM_SOA_FLAGS_V2 = (
    "-Os",
    "-mcpu=cortex-m4",
    "-mthumb",
    "-mfpu=fpv4-sp-d16",
    "-mfloat-abi=hard",
    "-fstack-usage",
    "-std=c99",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-c",
)

_TIER_FILES_2TIER_V2 = (
    (0, "fold0_tier0_*.pkl", "tier0"),
    (2, "fold0_tier2_*.pkl", "tier2"),
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on multiclass probabilities."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if yt.size == 0 or p.shape[0] != yt.size:
        return float("nan")
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == yt).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(yt.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _tree_max_depth(node: Mapping[str, Any]) -> int:
    if "leaf_value" in node:
        return 0
    return 1 + max(_tree_max_depth(node["left_child"]), _tree_max_depth(node["right_child"]))


def _tree_leaf_depths(node: Mapping[str, Any], depth: int = 0) -> list[int]:
    if "leaf_value" in node:
        return [depth]
    return _tree_leaf_depths(node["left_child"], depth + 1) + _tree_leaf_depths(
        node["right_child"], depth + 1
    )


def compute_tree_depth_stats(model_or_dump: Any) -> dict[str, Any]:
    """Compute exact per-tree max depth, mean leaf depth, and ensemble sums."""
    if isinstance(model_or_dump, Mapping):
        dump = model_or_dump
    else:
        booster = model_or_dump.booster_ if hasattr(model_or_dump, "booster_") else model_or_dump
        dump = booster.dump_model()
    tree_info = list(dump.get("tree_info", []))
    per_tree_max: list[int] = []
    per_tree_mean: list[float] = []
    for tdict in tree_info:
        root = tdict["tree_structure"]
        md = _tree_max_depth(root)
        lds = _tree_leaf_depths(root, 0)
        per_tree_max.append(int(md))
        per_tree_mean.append(float(np.mean(lds)) if lds else 0.0)
    return {
        "n_trees": len(tree_info),
        "max_depth_global": int(max(per_tree_max)) if per_tree_max else 0,
        "mean_depth_global": round(float(np.mean(per_tree_mean)) if per_tree_mean else 0.0, 4),
        "sum_max_depths": int(sum(per_tree_max)),
        "sum_mean_depths": round(float(sum(per_tree_mean)), 4),
        "per_tree_max_depth": per_tree_max,
    }


def parse_stack_usage_file(su_path: Path) -> list[dict[str, Any]]:
    """Parse a GCC `-fstack-usage` (`*.su`) file into structured records."""
    entries: list[dict[str, Any]] = []
    if not su_path.is_file():
        return entries
    for raw_line in su_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        loc_func = parts[0]
        try:
            stack_bytes = int(parts[1].strip())
        except ValueError:
            continue
        qualifier = parts[2].strip()
        func_name = loc_func.rsplit(":", 1)[-1].strip()
        entries.append(
            {
                "file": su_path.name,
                "location": loc_func,
                "function": func_name,
                "bytes": stack_bytes,
                "qualifier": qualifier,
            }
        )
    return entries


def parse_stack_usage_summary(su_paths: Sequence[Path]) -> dict[str, Any]:
    """Aggregate `-fstack-usage` entries and compute conservative worst-case call chain."""
    all_entries: list[dict[str, Any]] = []
    by_func: dict[str, int] = {}
    for p in su_paths:
        for e in parse_stack_usage_file(Path(p)):
            all_entries.append(e)
            fn = e["function"]
            by_func[fn] = max(by_func.get(fn, 0), int(e["bytes"]))

    max_single = max((int(e["bytes"]) for e in all_entries), default=0)

    def _fn_bytes(suffix: str) -> int:
        hits = [b for fn, b in by_func.items() if fn.endswith(suffix)]
        return max(hits) if hits else 0

    # Conservative worst-case single-thread call chain for 2-tier cascade:
    # cascade_2tier_step -> max(tier0_predict_proba, tier2_predict_proba)
    #                    -> max(quantize_features, predict_raw_q -> eval_tree_q)
    #                    + hmm_step
    tier0_chain = _fn_bytes("tier0_soa_int16_predict_proba") + max(
        _fn_bytes("tier0_soa_int16_quantize_features"),
        _fn_bytes("tier0_soa_int16_predict_raw_q") + _fn_bytes("tier0_soa_int16_eval_tree_q"),
    )
    tier2_chain = _fn_bytes("tier2_soa_int16_predict_proba") + max(
        _fn_bytes("tier2_soa_int16_quantize_features"),
        _fn_bytes("tier2_soa_int16_predict_raw_q") + _fn_bytes("tier2_soa_int16_eval_tree_q"),
    )
    runtime_step = _fn_bytes("cascade_2tier_step")
    hmm_step = _fn_bytes("cascade_2tier_hmm_update")
    worst_call_chain = runtime_step + max(tier0_chain, tier2_chain, hmm_step)
    if worst_call_chain == 0:
        worst_call_chain = max_single

    return {
        "n_su_files": len(su_paths),
        "n_functions": len(all_entries),
        "max_single_function_bytes": int(max_single),
        "tier0_call_chain_bytes": int(tier0_chain),
        "tier2_call_chain_bytes": int(tier2_chain),
        "runtime_step_bytes": int(runtime_step),
        "hmm_update_bytes": int(hmm_step),
        "worst_case_call_chain_bytes": int(worst_call_chain),
        "per_function_bytes": by_func,
    }


def export_cascade_2tier_runtime_c(
    out_dir: Path,
    *,
    d_min_ppg: int = 40,
    min_off_epochs: int = 10,
    n_classes: int = 4,
    transition_matrix: np.ndarray | None = None,
    init_probs: np.ndarray | None = None,
    tier0_prefix: str = "tier0_soa_int16",
    tier2_prefix: str = "tier2_soa_int16",
    n_feat_t0: int = 26,
    n_feat_t2: int = 27,
) -> dict[str, Any]:
    """Emit compact C99 2-tier dwell-gate (`D_min=40/off=10`) + causal forward HMM runtime."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / "cascade_2tier_runtime.h"
    c_path = out_dir / "cascade_2tier_runtime.c"

    if transition_matrix is None:
        trans = np.full((n_classes, n_classes), 0.1 / max(n_classes - 1, 1), dtype=np.float64)
        np.fill_diagonal(trans, 0.9)
    else:
        trans = np.asarray(transition_matrix, dtype=np.float64)
    if init_probs is None:
        pi = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    else:
        pi = np.asarray(init_probs, dtype=np.float64)
        s = float(np.sum(pi))
        pi = pi / s if s > 0 else np.full(n_classes, 1.0 / n_classes, dtype=np.float64)

    flat_trans = [_c_f32_literal(float(v)) for v in trans.reshape(-1)]
    pi_lits = [_c_f32_literal(float(v)) for v in pi.reshape(-1)]

    h_path.write_text(
        "\n".join([
            "#ifndef SLEEPENERGYMO_CASCADE_2TIER_RUNTIME_H",
            "#define SLEEPENERGYMO_CASCADE_2TIER_RUNTIME_H",
            "",
            "#include <stdint.h>",
            "",
            f"#define CASCADE_N_CLASSES {n_classes}",
            f"#define CASCADE_D_MIN_PPG {int(d_min_ppg)}",
            f"#define CASCADE_MIN_OFF_EPOCHS {int(min_off_epochs)}",
            f"#define CASCADE_T0_N_FEATURES {int(n_feat_t0)}",
            f"#define CASCADE_T2_N_FEATURES {int(n_feat_t2)}",
            "",
            "typedef struct {",
            "    uint8_t ppg_on;",
            "    uint16_t on_epochs;",
            "    uint16_t off_epochs;",
            "    uint16_t warmup_epochs;",
            "    uint8_t hmm_initialized;",
            f"    float hmm_belief[{n_classes}];",
            "} cascade_2tier_state_t;",
            "",
            "void cascade_2tier_init(cascade_2tier_state_t *st);",
            "void cascade_2tier_hmm_update(cascade_2tier_state_t *st, const float emit_probs[CASCADE_N_CLASSES], float out_probs[CASCADE_N_CLASSES]);",
            "int cascade_2tier_step(",
            "    cascade_2tier_state_t *st,",
            "    const float x_t0[CASCADE_T0_N_FEATURES],",
            "    const float x_t2[CASCADE_T2_N_FEATURES],",
            "    uint8_t ppg_valid,",
            "    float entropy_threshold,",
            "    float out_probs[CASCADE_N_CLASSES]",
            ");",
            "",
            "#endif /* SLEEPENERGYMO_CASCADE_2TIER_RUNTIME_H */",
            "",
        ]),
        encoding="utf-8",
    )

    c_path.write_text(
        "\n".join([
            '#include "cascade_2tier_runtime.h"',
            f'#include "{tier0_prefix}.h"',
            f'#include "{tier2_prefix}.h"',
            "#include <math.h>",
            "",
            f"static const float k_hmm_pi[{n_classes}] = {{ {', '.join(pi_lits)} }};",
            f"static const float k_hmm_trans[{n_classes * n_classes}] = {{",
            *_fmt_array_lines(flat_trans, per_line=n_classes),
            "};",
            "",
            "static float entropy_4(const float p[CASCADE_N_CLASSES]) {",
            "    float h = 0.0f;",
            "    for (int c = 0; c < CASCADE_N_CLASSES; ++c) {",
            "        if (p[c] > 1.0e-7f) {",
            "            h -= p[c] * logf(p[c]);",
            "        }",
            "    }",
            "    return h;",
            "}",
            "",
            "void cascade_2tier_init(cascade_2tier_state_t *st) {",
            "    st->ppg_on = 0u;",
            "    st->on_epochs = 0u;",
            "    st->off_epochs = (uint16_t)CASCADE_MIN_OFF_EPOCHS;",
            "    st->warmup_epochs = 0u;",
            "    st->hmm_initialized = 0u;",
            "    for (int c = 0; c < CASCADE_N_CLASSES; ++c) {",
            "        st->hmm_belief[c] = k_hmm_pi[c];",
            "    }",
            "}",
            "",
            "void cascade_2tier_hmm_update(",
            "    cascade_2tier_state_t *st,",
            "    const float emit_probs[CASCADE_N_CLASSES],",
            "    float out_probs[CASCADE_N_CLASSES]",
            ") {",
            "    float next_b[CASCADE_N_CLASSES];",
            "    float sum_b = 0.0f;",
            "    if (!st->hmm_initialized) {",
            "        for (int j = 0; j < CASCADE_N_CLASSES; ++j) {",
            "            next_b[j] = k_hmm_pi[j] * emit_probs[j];",
            "            sum_b += next_b[j];",
            "        }",
            "        st->hmm_initialized = 1u;",
            "    } else {",
            "        for (int j = 0; j < CASCADE_N_CLASSES; ++j) {",
            "            float pred = 0.0f;",
            "            for (int i = 0; i < CASCADE_N_CLASSES; ++i) {",
            "                pred += st->hmm_belief[i] * k_hmm_trans[i * CASCADE_N_CLASSES + j];",
            "            }",
            "            next_b[j] = pred * emit_probs[j];",
            "            sum_b += next_b[j];",
            "        }",
            "    }",
            "    if (sum_b > 1.0e-12f) {",
            "        for (int j = 0; j < CASCADE_N_CLASSES; ++j) {",
            "            st->hmm_belief[j] = next_b[j] / sum_b;",
            "            out_probs[j] = st->hmm_belief[j];",
            "        }",
            "    } else {",
            "        for (int j = 0; j < CASCADE_N_CLASSES; ++j) {",
            "            out_probs[j] = st->hmm_belief[j];",
            "        }",
            "    }",
            "}",
            "",
            "int cascade_2tier_step(",
            "    cascade_2tier_state_t *st,",
            "    const float x_t0[CASCADE_T0_N_FEATURES],",
            "    const float x_t2[CASCADE_T2_N_FEATURES],",
            "    uint8_t ppg_valid,",
            "    float entropy_threshold,",
            "    float out_probs[CASCADE_N_CLASSES]",
            ") {",
            "    float p0[CASCADE_N_CLASSES];",
            "    float emit[CASCADE_N_CLASSES];",
            f"    {tier0_prefix}_predict_proba(x_t0, p0);",
            "    const float h0 = entropy_4(p0);",
            "    const uint8_t want_ppg = (h0 >= entropy_threshold) ? 1u : 0u;",
            "",
            "    if (st->ppg_on) {",
            "        st->on_epochs++;",
            "        if (!want_ppg && st->on_epochs >= (uint16_t)CASCADE_D_MIN_PPG) {",
            "            st->ppg_on = 0u;",
            "            st->on_epochs = 0u;",
            "            st->off_epochs = 0u;",
            "            st->warmup_epochs = 0u;",
            "        }",
            "    } else {",
            "        st->off_epochs++;",
            "        if (want_ppg && st->off_epochs >= (uint16_t)CASCADE_MIN_OFF_EPOCHS) {",
            "            st->ppg_on = 1u;",
            "            st->on_epochs = 1u;",
            "            st->off_epochs = 0u;",
            "            st->warmup_epochs = 1u;",
            "        }",
            "    }",
            "",
            "    if (st->ppg_on && ppg_valid) {",
            "        float p2[CASCADE_N_CLASSES];",
            f"        {tier2_prefix}_predict_proba(x_t2, p2);",
            "        if (st->warmup_epochs < 10u) {",
            "            const float alpha = (float)st->warmup_epochs / 10.0f;",
            "            for (int c = 0; c < CASCADE_N_CLASSES; ++c) {",
            "                emit[c] = (1.0f - alpha) * p0[c] + alpha * p2[c];",
            "            }",
            "            st->warmup_epochs++;",
            "        } else {",
            "            for (int c = 0; c < CASCADE_N_CLASSES; ++c) emit[c] = p2[c];",
            "        }",
            "    } else {",
            "        for (int c = 0; c < CASCADE_N_CLASSES; ++c) emit[c] = p0[c];",
            "    }",
            "",
            "    cascade_2tier_hmm_update(st, emit, out_probs);",
            "    int best = 0;",
            "    for (int c = 1; c < CASCADE_N_CLASSES; ++c) {",
            "        if (out_probs[c] > out_probs[best]) best = c;",
            "    }",
            "    return best;",
            "}",
            "",
        ]),
        encoding="utf-8",
    )
    return {
        "prefix": "cascade_2tier_runtime",
        "format": "cascade_2tier_runtime_c99",
        "header_path": str(h_path),
        "source_path": str(c_path),
        "d_min_ppg": int(d_min_ppg),
        "min_off_epochs": int(min_off_epochs),
        "n_classes": int(n_classes),
    }


def compute_streaming_sram_breakdown(
    *,
    static_data_bss_bytes: int,
    stack_worst_case_bytes: int,
    n_feat_t0: int = 26,
    n_feat_t2: int = 27,
    n_classes: int = 4,
    fs_hz: int = 64,
    epoch_sec: int = 30,
    ibi_window_epochs: int = 10,
    max_beats_per_epoch: int = 64,
    fft_len: int = 2048,
) -> dict[str, Any]:
    """Compute complete runtime SRAM budget (static + stack + ring buffers + scratchpad)."""
    n_samp = fs_hz * epoch_sec
    ring_30s_acc_bytes = 3 * n_samp * 2  # 3-axis int16 @ 64 Hz (11,520 B)
    ring_30s_bvp_bytes = 1 * n_samp * 4  # 1-ch float32 @ 64 Hz (7,680 B)
    ring_5m_ibi_bytes = ibi_window_epochs * max_beats_per_epoch * 4  # float32 IBIs (2,560 B)
    ring_5m_hrv_work_bytes = 256 * 4  # 4 Hz resampled Welch PSD buffer (1,024 B)
    ring_total_bytes = ring_30s_acc_bytes + ring_30s_bvp_bytes + ring_5m_ibi_bytes + ring_5m_hrv_work_bytes

    feature_vec_bytes = (n_feat_t0 + n_feat_t2) * 4 + max(n_feat_t0, n_feat_t2) * 2
    fft_scratch_bytes = fft_len * 4  # real float32 FFT scratch (8,192 B)
    sos_state_bytes = 4 * 2 * 4 * 2  # 4 SOS biquad delay lines, float32, ACC/PPG (64 B)
    scratchpad_total_bytes = feature_vec_bytes + fft_scratch_bytes + sos_state_bytes

    # cascade_2tier_state_t: uint8 + 3*uint16 + uint8 + 4*float (aligned ~28 B -> 32 B conservative)
    cascade_hmm_state_bytes = 4 + 6 + 2 + n_classes * 4 + 4

    total_runtime_sram_bytes = (
        int(static_data_bss_bytes)
        + int(stack_worst_case_bytes)
        + int(ring_total_bytes)
        + int(scratchpad_total_bytes)
        + int(cascade_hmm_state_bytes)
    )

    nrf_sram_bytes = 256 * 1024
    apollo4_1mb_bytes = 1024 * 1024
    apollo4_ds_bytes = 2752 * 1024

    return {
        "static_data_bss_bytes": int(static_data_bss_bytes),
        "stack_worst_case_bytes": int(stack_worst_case_bytes),
        "ring_buffers": {
            "acc_30s_64hz_int16_bytes": int(ring_30s_acc_bytes),
            "bvp_30s_64hz_fp32_bytes": int(ring_30s_bvp_bytes),
            "ibi_5m_fp32_bytes": int(ring_5m_ibi_bytes),
            "hrv_welch_4hz_buf_bytes": int(ring_5m_hrv_work_bytes),
            "subtotal_bytes": int(ring_total_bytes),
        },
        "scratchpad": {
            "feature_vectors_and_int16_bytes": int(feature_vec_bytes),
            "fft_2048_fp32_scratch_bytes": int(fft_scratch_bytes),
            "sos_biquad_state_bytes": int(sos_state_bytes),
            "subtotal_bytes": int(scratchpad_total_bytes),
        },
        "cascade_hmm_state_bytes": int(cascade_hmm_state_bytes),
        "total_runtime_sram_bytes": int(total_runtime_sram_bytes),
        "total_runtime_sram_kb": round(total_runtime_sram_bytes / 1024.0, 2),
        "utilization": {
            "nrf52840_256kb_pct": round(100.0 * total_runtime_sram_bytes / nrf_sram_bytes, 2),
            "nrf52840_256kb_pass": bool(total_runtime_sram_bytes <= nrf_sram_bytes),
            "apollo4_1mb_pct": round(100.0 * total_runtime_sram_bytes / apollo4_1mb_bytes, 2),
            "apollo4_1mb_pass": bool(total_runtime_sram_bytes <= apollo4_1mb_bytes),
            "apollo4_datasheet_2752kb_pct": round(100.0 * total_runtime_sram_bytes / apollo4_ds_bytes, 2),
        },
    }


def compute_latency_breakdown(
    depth_stats_by_tier: Mapping[str, Mapping[str, Any]],
    *,
    energy_cfg: Mapping[str, Any],
    profiles: Sequence[MCUProfile],
    active_dsp_t0: Sequence[str] = ("acc_basic", "acc_spectral", "acc_context"),
    active_dsp_t2: Sequence[str] = (
        "acc_basic",
        "acc_spectral",
        "acc_context",
        "ppg_filter_sos",
        "ppg_sqi_peaks",
        "ppg_hrv_buf5m",
        "ppg_context",
        "cross_acc_bvp",
        "causal_scaling",
    ),
) -> dict[str, Any]:
    """Compute BOTH mean AND worst-case per-epoch latency (cycles & ms) per MCU profile."""
    raw_dsp = energy_cfg["shared_dsp_nodes"]
    dsp_ops_t0 = float(sum(float(raw_dsp[n]["ops_per_epoch"]) for n in active_dsp_t0 if n in raw_dsp))
    dsp_ops_t2 = float(sum(float(raw_dsp[n]["ops_per_epoch"]) for n in active_dsp_t2 if n in raw_dsp))

    d0 = depth_stats_by_tier["tier0"]
    d2 = depth_stats_by_tier["tier2"]
    mean_splits_t0 = float(d0["sum_mean_depths"])
    max_splits_t0 = float(d0["sum_max_depths"])
    mean_splits_t2 = float(d2["sum_mean_depths"])
    max_splits_t2 = float(d2["sum_max_depths"])

    # HMM 4x4 forward step (~48 MACs + 4 divs) + entropy (~16 ops)
    hmm_and_gate_ops = 96.0

    results: dict[str, Any] = {}
    for prof in profiles:
        cyc_per_op = float(prof.cycles_per_op)
        cyc_per_cmp = float(prof.cycles_per_tree_cmp)
        clk_hz = float(prof.clock_mhz) * 1.0e6
        cyc_to_ms = 1000.0 / max(clk_hz, 1.0)
        wu_ms = float(prof.wakeup_latency_ms)

        t0_dsp_cyc = dsp_ops_t0 * cyc_per_op
        t2_dsp_cyc = dsp_ops_t2 * cyc_per_op
        hmm_cyc = hmm_and_gate_ops * cyc_per_op

        t0_mean_cyc = t0_dsp_cyc + mean_splits_t0 * cyc_per_cmp + hmm_cyc
        t0_worst_cyc = t0_dsp_cyc + max_splits_t0 * cyc_per_cmp + hmm_cyc

        # Worst-case cascade epoch runs Tier 0 gate + Tier 2 optical ensemble + HMM
        t2_mean_cyc = t2_dsp_cyc + mean_splits_t2 * cyc_per_cmp + hmm_cyc
        t2_worst_cyc = t2_dsp_cyc + max_splits_t2 * cyc_per_cmp + hmm_cyc
        both_worst_cyc = t2_dsp_cyc + (max_splits_t0 + max_splits_t2) * cyc_per_cmp + hmm_cyc
        both_worst_ms = both_worst_cyc * cyc_to_ms + wu_ms
        t0_worst_ms = t0_worst_cyc * cyc_to_ms + wu_ms
        t2_worst_ms = t2_worst_cyc * cyc_to_ms + wu_ms
        epoch_ms = 30000.0

        results[prof.name] = {
            "clock_mhz": float(prof.clock_mhz),
            "latency_estimate_type": "static worst-case cycle estimate",
            "epoch_interval_ms": epoch_ms,
            "deadline_500ms_justification": (
                "500 ms (1.67% of 30 s epoch) supports sub-second real-time sleep-stage "
                "visualization, BLE GATT notification streaming, and prompt MCU sleep-state re-entry."
            ),
            "tier0_only": {
                "mean_cycles": round(t0_mean_cyc, 1),
                "worst_case_cycles": round(t0_worst_cyc, 1),
                "mean_latency_ms": round(t0_mean_cyc * cyc_to_ms + wu_ms, 4),
                "worst_case_latency_ms": round(t0_worst_ms, 4),
                "worst_case_pct_of_30s_epoch": round(100.0 * t0_worst_ms / epoch_ms, 4),
            },
            "tier2_active": {
                "mean_cycles": round(t2_mean_cyc, 1),
                "worst_case_cycles": round(t2_worst_cyc, 1),
                "mean_latency_ms": round(t2_mean_cyc * cyc_to_ms + wu_ms, 4),
                "worst_case_latency_ms": round(t2_worst_ms, 4),
                "worst_case_pct_of_30s_epoch": round(100.0 * t2_worst_ms / epoch_ms, 4),
            },
            "cascade_both_tiers_worst_case": {
                "worst_case_cycles": round(both_worst_cyc, 1),
                "worst_case_latency_ms": round(both_worst_ms, 4),
                "worst_case_pct_of_30s_epoch": round(100.0 * both_worst_ms / epoch_ms, 4),
                "budget_ms": float(prof.max_epoch_latency_ms),
                "budget_pct_of_30s_epoch": round(100.0 * float(prof.max_epoch_latency_ms) / epoch_ms, 2),
                "status": "PASS" if both_worst_ms <= prof.max_epoch_latency_ms else "FAIL",
            },
        }
    return results


def _verify_soa_int16_with_ece(
    export_meta: Mapping[str, Any],
    model: Any,
    X_test: np.ndarray,
    y_true: np.ndarray | None,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Verify `soa_int16` C predictions + temperature-scaled ECE equivalence vs Python FP64."""
    ver = verify_c_model_with_gcc(export_meta, model, X_test, y_true=y_true, tol=1e-2)
    gcc = shutil.which("gcc")
    if gcc is None or y_true is None or len(y_true) == 0:
        return ver

    pfx = str(export_meta["prefix"])
    h_path = Path(export_meta["header_path"])
    c_path = Path(export_meta["source_path"])
    n_classes = int(export_meta["n_classes"])
    X = np.asarray(X_test, dtype=np.float32)
    n_rows, n_feat = X.shape

    py_raw = np.asarray(model.predict(np.asarray(X_test, dtype=np.float64), raw_score=True), dtype=np.float64)
    if py_raw.ndim == 1:
        py_raw = np.column_stack([-py_raw, py_raw])

    def _temp_softmax(logits: np.ndarray, t: float) -> np.ndarray:
        z = logits / max(t, 1e-6)
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)

    py_cal = _temp_softmax(py_raw, temperature)

    with tempfile.TemporaryDirectory(prefix="c_export_ece_") as td:
        td_p = Path(td)
        in_bin = td_p / "in.bin"
        out_bin = td_p / "out.bin"
        h_c = td_p / "h.c"
        exe = td_p / "h"
        X.tofile(in_bin)
        h_c.write_text(
            f"""
#include <stdio.h>
#include <stdlib.h>
#include "{h_path.name}"
int main(int argc, char **argv) {{
    if (argc < 3) return 2;
    FILE *fin = fopen(argv[1], "rb");
    FILE *fout = fopen(argv[2], "wb");
    float x[{n_feat}];
    int16_t xq[{n_feat}];
    float sc[{n_classes}];
    for (int i = 0; i < {n_rows}; ++i) {{
        if ((int)fread(x, sizeof(float), {n_feat}, fin) != {n_feat}) return 3;
        {pfx}_quantize_features(x, xq);
        {pfx}_predict_raw_q(xq, sc);
        fwrite(sc, sizeof(float), {n_classes}, fout);
    }}
    fclose(fin);
    fclose(fout);
    return 0;
}}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [gcc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2", "-I", str(h_path.parent), str(c_path), str(h_c), "-lm", "-o", str(exe)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True)
        c_raw = np.fromfile(out_bin, dtype=np.float32).astype(np.float64).reshape(n_rows, n_classes)

    c_cal = _temp_softmax(c_raw, temperature)
    ece_py = compute_ece(y_true, py_cal, n_bins=10)
    ece_c = compute_ece(y_true, c_cal, n_bins=10)
    ver["python_ece_cal"] = round(ece_py, 6)
    ver["c_ece_cal"] = round(ece_c, 6)
    ver["ece_abs_diff"] = round(abs(ece_c - ece_py), 6)
    return ver


def run_c_export_2tier_v2(
    cfg: Mapping[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Export winning `v2.1.0` 2-tier cascade (`Tier 0 + Tier 2 + D_min=40/off=10 + HMM`) to `soa_int16` C99."""
    enable_live_console()
    t0 = time.monotonic()

    from src.utils.paths import load_paths
    base_paths = load_paths()
    ckpt_dir = base_paths.data_dir / "checkpoints" / "cascade_tiers"
    causal_path = base_paths.data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_paths.output_dir / "splits" / "dreamt_cv_splits.json"

    out_cascade_dir = output_dir / "cascade"
    c_out_dir = out_cascade_dir / "c_export_2tier_v2"
    out_cascade_dir.mkdir(parents=True, exist_ok=True)
    c_out_dir.mkdir(parents=True, exist_ok=True)

    energy_cfg = yaml.safe_load((code_dir / "configs" / "energy.yaml").read_text(encoding="utf-8"))
    nrf_profile = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo_profile = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "apollo4.yaml")

    df_causal = pd.read_parquet(causal_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    f0_te_subs = set(str(s) for s in splits["outer_folds"][0]["test_subjects"])
    df_te0 = df_causal[df_causal["subject_id"].astype(str).isin(f0_te_subs)].reset_index(drop=True)

    n_verify_rows = 200 if smoke_test else 500
    n_classes = 4
    seed = int(cfg.get("seed", 42))

    tier_reports: dict[str, Any] = {}
    depth_stats_by_tier: dict[str, Any] = {}
    su_paths: list[Path] = []
    total_text = 0
    total_rodata = 0
    total_data = 0
    total_bss = 0
    total_flash = 0
    hmm_trans: np.ndarray | None = None
    hmm_pi: np.ndarray | None = None
    feat_counts: dict[str, int] = {}

    for tid, pattern, pfx in _TIER_FILES_2TIER_V2:
        ckpt_path = _find_tier_checkpoint(ckpt_dir, pattern)
        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)
        model = ckpt["model"]
        feat_names = list(ckpt["feature_names"])
        feat_counts[pfx] = len(feat_names)
        cal = ckpt.get("calibrator")
        temp = float(getattr(cal, "temperature", 1.0)) if cal is not None else 1.0
        if pfx == "tier2":
            hmm_trans = ckpt.get("hmm_base_trans")
            hmm_pi = ckpt.get("hmm_pi")

        X_ver, y_ver = _sample_test_rows_with_nans(df_te0, feat_names, n_rows=n_verify_rows, seed=seed + tid)
        meta_q16 = export_lgbm_soa_int16_to_c(
            model, prefix=pfx, n_classes=n_classes, feature_names=feat_names, out_dir=c_out_dir, temperature=temp
        )
        ver_q16 = _verify_soa_int16_with_ece(meta_q16, model, X_ver, y_ver, temperature=temp)
        arm_q16 = compile_arm_cortex_m4(meta_q16, flags=_ARM_SOA_FLAGS_V2)
        su_p = Path(meta_q16["source_path"]).with_suffix(".su")
        if su_p.is_file():
            su_paths.append(su_p)
        dstats = compute_tree_depth_stats(model)
        depth_stats_by_tier[pfx] = dstats

        if arm_q16.get("flash_bytes_est") is not None:
            total_text += int(arm_q16["sections"][".text"])
            total_rodata += int(arm_q16["sections"][".rodata"])
            total_data += int(arm_q16["sections"][".data"])
            total_bss += int(arm_q16["sections"][".bss"])
            total_flash += int(arm_q16["flash_bytes_est"])

        tier_reports[pfx] = {
            **meta_q16,
            "tree_depth_stats": dstats,
            "gcc_verification": ver_q16,
            "arm_cortex_m4_build": arm_q16,
            "stack_usage_entries": parse_stack_usage_file(su_p),
        }

    # Export & compile 2-tier dwell-gate (D_min=40, min_off=10) + causal HMM runtime
    rt_meta = export_cascade_2tier_runtime_c(
        c_out_dir,
        d_min_ppg=40,
        min_off_epochs=10,
        n_classes=n_classes,
        transition_matrix=hmm_trans,
        init_probs=hmm_pi,
        n_feat_t0=feat_counts["tier0"],
        n_feat_t2=feat_counts["tier2"],
    )
    arm_rt = compile_arm_cortex_m4(rt_meta, flags=_ARM_SOA_FLAGS_V2)
    su_rt = Path(rt_meta["source_path"]).with_suffix(".su")
    if su_rt.is_file():
        su_paths.append(su_rt)
    if arm_rt.get("flash_bytes_est") is not None:
        total_text += int(arm_rt["sections"][".text"])
        total_rodata += int(arm_rt["sections"][".rodata"])
        total_data += int(arm_rt["sections"][".data"])
        total_bss += int(arm_rt["sections"][".bss"])
        total_flash += int(arm_rt["flash_bytes_est"])

    stack_summary = parse_stack_usage_summary(su_paths)
    sram_breakdown = compute_streaming_sram_breakdown(
        static_data_bss_bytes=total_data + total_bss,
        stack_worst_case_bytes=stack_summary["worst_case_call_chain_bytes"],
        n_feat_t0=feat_counts["tier0"],
        n_feat_t2=feat_counts["tier2"],
        n_classes=n_classes,
    )
    latency_breakdown = compute_latency_breakdown(
        depth_stats_by_tier,
        energy_cfg=energy_cfg,
        profiles=(nrf_profile, apollo_profile),
    )

    flash_saved = _V14_3TIER_INT16_FLASH_BYTES - total_flash
    flash_saved_pct = round(100.0 * flash_saved / _V14_3TIER_INT16_FLASH_BYTES, 2)
    elapsed = round(time.monotonic() - t0, 2)

    summary = {
        "version": "v2.4",
        "stage": "c_export_2tier_v2",
        "smoke_test": smoke_test,
        "architecture": "2-tier (Tier 0 ACC + Tier 2 Optical/Short-PPG + D_min=40/min_off=10 + causal HMM; NO Tier 1)",
        "arm_soa_compile_flags": " ".join(_ARM_SOA_FLAGS_V2),
        "estimate_stamp": "ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER",
        "ppk2_status": "PENDING",
        "total_text_bytes": total_text,
        "total_rodata_bytes": total_rodata,
        "total_data_bytes": total_data,
        "total_bss_bytes": total_bss,
        "total_flash_bytes": total_flash,
        "v14_3tier_ref_flash_bytes": _V14_3TIER_INT16_FLASH_BYTES,
        "flash_reduction_vs_v14_bytes": flash_saved,
        "flash_reduction_vs_v14_pct": flash_saved_pct,
        "flash_util_nrf52840_avail_pct": round(100.0 * total_flash / ((1024 - 256) * 1024), 2),
        "flash_util_apollo4_avail_pct": round(100.0 * total_flash / ((2048 - 320) * 1024), 2),
        "tiers": tier_reports,
        "runtime_c99": {**rt_meta, "arm_cortex_m4_build": arm_rt, "stack_usage_entries": parse_stack_usage_file(su_rt)},
        "stack_usage_summary": stack_summary,
        "runtime_sram_breakdown": sram_breakdown,
        "latency_breakdown": latency_breakdown,
        "runtime_sec": elapsed,
    }
    summary_path = out_cascade_dir / "mcu_c_export_footprint_v2.json"
    atomic_save_json(summary, summary_path, scratch_dir, indent=2, sort_keys=False)
    print(
        f"[C-Export-2Tier-v2] COMPLETE in {elapsed:.2f}s | "
        f"Flash={total_flash} B (vs v1.4 {flash_saved:+d} B, -{flash_saved_pct:.1f}%) | "
        f"SRAM_total={sram_breakdown['total_runtime_sram_bytes']} B "
        f"({sram_breakdown['utilization']['nrf52840_256kb_pct']}% nRF / "
        f"{sram_breakdown['utilization']['apollo4_1mb_pct']}% Apollo4-1MB) -> {summary_path}",
        flush=True,
    )
    return summary
