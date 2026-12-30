"""Custom evolutionary operators, constraint-domination, metrics, and LRU cache for MOFS.

Supports:
- Modality Group-Block Mutation (`p_mod=0.10`): toggles an entire sensor group
  (ACC, PPG, EDA, TEMP, CROSS, TIME) or shared DSP node on/off in one move so
  search can cleanly cross the optical PPG activation cliff.
- Cost-aware seeded initial population (ACC-only, Non-Optical, ACC+PPG,
  PPG-only, Full Set, plus stratified sparse random masks).
- Repair operator enforcing `sum(x) >= 1` and feature-sensor consistency.
- Deb constraint-domination, NSGA-II fast non-dominated sorting, crowding distance.
- Exact 2D/3D Hypervolume, IGD, Spread, and Jaccard stability.
- Bounded LRU fitness cache keyed by bitmask SHA1 with hit/miss tracking.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.energy.dag import EnergyDAG
from src.features.registry import DSP_NODES, FEATURE_REGISTRY, FeatureSpec
from src.utils.io_atomic import atomic_save_json


def mask_sha1(mask: np.ndarray) -> str:
    """Return a stable SHA1 hex digest for a 1D boolean feature mask."""
    arr = np.asarray(mask, dtype=np.bool_)
    return hashlib.sha1(arr.tobytes()).hexdigest()


def build_feature_blocks(
    registry: Sequence[FeatureSpec] = FEATURE_REGISTRY,
) -> dict[str, np.ndarray]:
    """Build index arrays for sensor-group blocks and shared DSP node blocks.

    Keys:
        - ``sensor:<GROUP>`` for each non-empty sensor group (ACC, PPG, EDA, TEMP, CROSS, TIME)
        - ``dsp:<NODE>`` for each non-empty shared DSP node in ``DSP_NODES``
    """
    blocks: dict[str, np.ndarray] = {}
    groups: dict[str, list[int]] = {}
    dsp_map: dict[str, list[int]] = {n: [] for n in DSP_NODES}

    for i, spec in enumerate(registry):
        groups.setdefault(spec.sensor_group, []).append(i)
        for node in spec.shared_dsp_nodes:
            dsp_map.setdefault(node, []).append(i)

    for grp, idxs in sorted(groups.items()):
        if idxs:
            blocks[f"sensor:{grp}"] = np.asarray(idxs, dtype=np.int64)
    for node, idxs in sorted(dsp_map.items()):
        if idxs:
            blocks[f"dsp:{node}"] = np.asarray(idxs, dtype=np.int64)
    return blocks


def repair_mask(
    mask: np.ndarray,
    registry: Sequence[FeatureSpec] = FEATURE_REGISTRY,
    *,
    fallback_feature_name: str = "acc_activity_count",
) -> np.ndarray:
    """Repair a binary feature mask to enforce `sum(x) >= 1` and sensor consistency.

    Consistency rule:
    - Any ``CROSS`` feature requires at least one base ``ACC`` or ``PPG`` feature
      to be active; otherwise the ``CROSS`` feature is deactivated.
    - If deactivation (or an all-zero chromosome) leaves zero active features,
      the lowest-cost fallback feature (``acc_activity_count`` if present, else
      index 0) is enabled.
    """
    out = np.asarray(mask, dtype=np.bool_).copy()
    if out.ndim != 1 or out.size != len(registry):
        raise ValueError(f"Expected 1D mask of length {len(registry)}, got shape {out.shape}")

    acc_idx = [i for i, f in enumerate(registry) if f.sensor_group == "ACC"]
    ppg_idx = [i for i, f in enumerate(registry) if f.sensor_group == "PPG"]
    cross_idx = [i for i, f in enumerate(registry) if f.sensor_group == "CROSS"]

    if cross_idx and any(out[i] for i in cross_idx):
        has_acc = any(out[i] for i in acc_idx) if acc_idx else True
        has_ppg = any(out[i] for i in ppg_idx) if ppg_idx else True
        if not (has_acc or has_ppg):
            for i in cross_idx:
                out[i] = False

    if not np.any(out):
        fb = 0
        for i, f in enumerate(registry):
            if f.feature_name == fallback_feature_name:
                fb = i
                break
        out[fb] = True

    return out


def uniform_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    *,
    p_cross: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform uniform crossover on two boolean parent chromosomes."""
    a = np.asarray(p1, dtype=np.bool_)
    b = np.asarray(p2, dtype=np.bool_)
    if rng.random() >= p_cross:
        return a.copy(), b.copy()
    swap = rng.random(a.size) < 0.5
    c1 = np.where(swap, b, a)
    c2 = np.where(swap, a, b)
    return c1.astype(np.bool_), c2.astype(np.bool_)


def bitflip_mutation(
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    p_bit: float | None = None,
) -> np.ndarray:
    """Standard independent per-bit flip mutation with default rate ``1 / d``."""
    out = np.asarray(mask, dtype=np.bool_).copy()
    rate = (1.0 / max(out.size, 1)) if p_bit is None else float(p_bit)
    if rate <= 0.0:
        return out
    flips = rng.random(out.size) < rate
    out[flips] = ~out[flips]
    return out


def modality_block_mutation(
    mask: np.ndarray,
    blocks: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    p_mod: float = 0.10,
) -> tuple[np.ndarray, str | None]:
    """Toggle an entire sensor group or shared DSP node on/off in one atomic move.

    When ``p_mod <= 0.0`` (Ablation A8c), this operator is a strict no-op.
    Returns ``(mutated_mask, toggled_block_name_or_None)``.
    """
    out = np.asarray(mask, dtype=np.bool_).copy()
    if p_mod <= 0.0 or not blocks or rng.random() >= p_mod:
        return out, None

    block_names = sorted(blocks.keys())
    chosen = block_names[int(rng.integers(0, len(block_names)))]
    idxs = blocks[chosen]
    active_frac = float(np.mean(out[idxs]))
    # If mostly active (>= 50%), turn the whole block OFF; otherwise turn it ON.
    if active_frac >= 0.5:
        out[idxs] = False
    else:
        out[idxs] = True
    return out, chosen


def mutate_mask(
    mask: np.ndarray,
    blocks: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    p_mod: float = 0.10,
    p_bit: float | None = None,
    registry: Sequence[FeatureSpec] = FEATURE_REGISTRY,
) -> np.ndarray:
    """Apply modality group-block mutation, 1/d bit-flip mutation, and repair."""
    m, _ = modality_block_mutation(mask, blocks, rng, p_mod=p_mod)
    m = bitflip_mutation(m, rng, p_bit=p_bit)
    return repair_mask(m, registry)


def build_seeded_population(
    pop_size: int,
    dag: EnergyDAG,
    rng: np.random.Generator,
    *,
    include_random_tail: bool = True,
) -> list[np.ndarray]:
    """Build a cost-aware seeded initial population spanning optical and non-optical tiers.

    Includes canonical masks first:
      1. ACC-only
      2. Non-Optical (ACC+EDA+TEMP+TIME)
      3. ACC+PPG (+CROSS+TIME)
      4. PPG-only
      5. Full Set
    followed by stratified sparse random masks (half non-optical, half full-pool)
    so initial coverage crosses the optical activation cliff cleanly.
    """
    canon = dag.canonical_masks()
    seeds_order = ["acc_only", "non_optical", "acc_plus_ppg", "ppg_only", "full_set"]
    pop: list[np.ndarray] = []
    seen: set[str] = set()

    for name in seeds_order:
        if len(pop) >= pop_size:
            break
        m = repair_mask(canon[name], dag.registry)
        h = mask_sha1(m)
        if h not in seen:
            pop.append(m)
            seen.add(h)

    if not include_random_tail or len(pop) >= pop_size:
        return pop[:pop_size]

    non_opt_idx = np.flatnonzero(canon["non_optical"])
    n_feat = dag.n_features
    density_tiers = (0.08, 0.15, 0.25, 0.40, 0.60, 0.80)

    attempts = 0
    max_attempts = max(200, pop_size * 40)
    while len(pop) < pop_size and attempts < max_attempts:
        attempts += 1
        p = float(density_tiers[attempts % len(density_tiers)])
        if attempts % 2 == 0 and non_opt_idx.size > 0:
            # Stratified non-optical sparse random mask (below optical cliff)
            m = np.zeros(n_feat, dtype=np.bool_)
            picks = rng.random(non_opt_idx.size) < p
            m[non_opt_idx[picks]] = True
        else:
            # Uniform full-pool random mask at density tier p
            m = rng.random(n_feat) < p
        m = repair_mask(m, dag.registry)
        h = mask_sha1(m)
        if h not in seen:
            pop.append(m)
            seen.add(h)

    # If pop_size exceeds unique attempts (tiny d edge case), pad with random repaired masks
    while len(pop) < pop_size:
        m = repair_mask(rng.random(n_feat) < 0.3, dag.registry)
        pop.append(m)

    return pop[:pop_size]


def deb_dominates(
    f_a: np.ndarray,
    v_a: float,
    f_b: np.ndarray,
    v_b: float,
) -> bool:
    """Return True if solution A Deb-constraint-dominates solution B (minimization)."""
    feas_a = v_a <= 0.0
    feas_b = v_b <= 0.0
    if feas_a and not feas_b:
        return True
    if feas_b and not feas_a:
        return False
    if not feas_a and not feas_b:
        return v_a < v_b
    return bool(np.all(f_a <= f_b) and np.any(f_a < f_b))


def fast_non_dominated_sort(F: np.ndarray, V: np.ndarray) -> list[list[int]]:
    """NSGA-II fast non-dominated sorting with Deb constraint-domination."""
    n = F.shape[0]
    if n == 0:
        return []
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=np.int64)
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if deb_dominates(F[i], float(V[i]), F[j], float(V[j])):
                dom_sets[i].append(j)
                dom_count[j] += 1
            elif deb_dominates(F[j], float(V[j]), F[i], float(V[i])):
                dom_sets[j].append(i)
                dom_count[i] += 1

    for i in range(n):
        if dom_count[i] == 0:
            fronts[0].append(i)

    idx = 0
    while idx < len(fronts) and fronts[idx]:
        next_front: list[int] = []
        for i in fronts[idx]:
            for j in dom_sets[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        idx += 1

    return [fr for fr in fronts if fr]


def crowding_distance(F: np.ndarray, front: list[int]) -> np.ndarray:
    """Compute NSGA-II crowding distance for indices in a single front."""
    k = len(front)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)

    dist = np.zeros(k, dtype=np.float64)
    sub = F[np.asarray(front, dtype=np.int64)]
    n_obj = sub.shape[1]

    for m in range(n_obj):
        order = np.argsort(sub[:, m], kind="mergesort")
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        f_min = float(sub[order[0], m])
        f_max = float(sub[order[-1], m])
        span = f_max - f_min
        if span <= 1e-12:
            continue
        for pos in range(1, k - 1):
            if np.isfinite(dist[order[pos]]):
                dist[order[pos]] += (float(sub[order[pos + 1], m]) - float(sub[order[pos - 1], m])) / span
    return dist


def binary_tournament_select(
    ranks: np.ndarray,
    crowd: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Binary tournament using (lower rank, higher crowding distance)."""
    n = ranks.size
    a = int(rng.integers(0, n))
    b = int(rng.integers(0, n))
    if ranks[a] < ranks[b]:
        return a
    if ranks[b] < ranks[a]:
        return b
    if crowd[a] > crowd[b]:
        return a
    if crowd[b] > crowd[a]:
        return b
    return a if rng.random() < 0.5 else b


def non_dominated_indices(F: np.ndarray, V: np.ndarray | None = None) -> np.ndarray:
    """Return sorted indices of the feasible non-dominated Pareto front."""
    n = F.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if V is None:
        V = np.zeros(n, dtype=np.float64)
    feas = np.flatnonzero(V <= 0.0)
    cand = feas if feas.size > 0 else np.arange(n, dtype=np.int64)
    fronts = fast_non_dominated_sort(F[cand], V[cand])
    if not fronts:
        return np.zeros(0, dtype=np.int64)
    return np.sort(cand[np.asarray(fronts[0], dtype=np.int64)])


def _hv_2d(pts: np.ndarray, ref: tuple[float, float]) -> float:
    """Exact 2D dominated hypervolume (minimization)."""
    r0, r1 = float(ref[0]), float(ref[1])
    valid = pts[(pts[:, 0] < r0) & (pts[:, 1] < r1)]
    if valid.shape[0] == 0:
        return 0.0
    order = np.argsort(valid[:, 0], kind="mergesort")
    s = valid[order]
    area = 0.0
    best_y = r1
    for i in range(s.shape[0]):
        x0 = float(s[i, 0])
        y0 = float(s[i, 1])
        if y0 < best_y:
            area += (r0 - x0) * (best_y - y0)
            best_y = y0
    return float(max(0.0, area))


def hypervolume(F: np.ndarray, ref: Sequence[float] = (1.0, 1.0, 1.0)) -> float:
    """Compute exact 2D or 3D dominated hypervolume for minimization objectives."""
    pts = np.asarray(F, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0
    r = np.asarray(ref, dtype=np.float64)
    m = r.size
    if m == 2:
        return _hv_2d(pts[:, :2], (float(r[0]), float(r[1])))
    if m == 3:
        valid = pts[(pts[:, 0] < r[0]) & (pts[:, 1] < r[1]) & (pts[:, 2] < r[2])]
        if valid.shape[0] == 0:
            return 0.0
        # Sweep along f3 ascending; each slab [z_i, z_{i+1}] has 2D HV of points with f3 <= z_i
        z_vals = np.unique(np.sort(valid[:, 2]))
        vol = 0.0
        for i, z in enumerate(z_vals):
            z_next = float(z_vals[i + 1]) if i + 1 < z_vals.size else float(r[2])
            dz = max(0.0, z_next - float(z))
            if dz <= 0.0:
                continue
            slice_pts = valid[valid[:, 2] <= z][:, :2]
            vol += dz * _hv_2d(slice_pts, (float(r[0]), float(r[1])))
        return float(max(0.0, vol))
    raise ValueError(f"Exact hypervolume supports 2D or 3D only, got {m}D")


def compute_igd(front: np.ndarray, ref_front: np.ndarray) -> float:
    """Inverted Generational Distance from ``front`` to ``ref_front``."""
    A = np.asarray(front, dtype=np.float64)
    R = np.asarray(ref_front, dtype=np.float64)
    if A.size == 0 or R.size == 0:
        return float("nan")
    diffs = R[:, None, :] - A[None, :, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=2))
    return float(np.mean(np.min(dists, axis=1)))


def compute_spread(front: np.ndarray) -> float:
    """Schott spacing/spread metric across a Pareto front (0 = uniform)."""
    A = np.asarray(front, dtype=np.float64)
    if A.shape[0] < 2:
        return 0.0
    diffs = A[:, None, :] - A[None, :, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=2))
    np.fill_diagonal(dists, np.inf)
    nn = np.min(dists, axis=1)
    d_bar = float(np.mean(nn))
    if d_bar <= 1e-12:
        return 0.0
    return float(math.sqrt(np.mean((nn - d_bar) ** 2)) / d_bar)


def jaccard_stability(masks: Sequence[np.ndarray]) -> float:
    """Mean pairwise Jaccard similarity across a list of boolean feature masks."""
    n = len(masks)
    if n < 2:
        return 1.0 if n == 1 else float("nan")
    vals: list[float] = []
    for i in range(n):
        mi = np.asarray(masks[i], dtype=np.bool_)
        for j in range(i + 1, n):
            mj = np.asarray(masks[j], dtype=np.bool_)
            union = int(np.sum(mi | mj))
            inter = int(np.sum(mi & mj))
            vals.append(1.0 if union == 0 else inter / union)
    return float(np.mean(vals)) if vals else float("nan")


class LRUFitnessCache:
    """Bounded LRU cache keyed by bitmask SHA1 (scoped per namespace/fold)."""

    def __init__(self, max_size: int = 50000) -> None:
        self.max_size = max(1, int(max_size))
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = value
            return
        self._store[key] = value
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    @property
    def total_queries(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate_pct(self) -> float:
        tot = self.total_queries
        return 100.0 * self.hits / tot if tot > 0 else 0.0

    def reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "entries": dict(self._store),
        }

    def load_entries(self, entries: dict[str, dict[str, Any]]) -> None:
        for k, v in entries.items():
            self.put(k, v)

    def save_atomic(self, dest: Path | str, scratch_dir: Path | str) -> Path:
        return atomic_save_json(self.to_dict(), dest, scratch_dir, indent=None, sort_keys=False)

    @classmethod
    def load(cls, path: Path | str, max_size: int = 50000) -> "LRUFitnessCache":
        import json

        p = Path(path)
        cache = cls(max_size=max_size)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            cache.load_entries(data.get("entries", {}))
            cache.hits = int(data.get("hits", 0))
            cache.misses = int(data.get("misses", 0))
        return cache
