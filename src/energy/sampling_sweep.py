"""Causal PPG sampling-rate sweep (`64/32/25 Hz`), battery projections & per-stage optical value.

Stage `hw_sweep` (v2.4):
1. Strictly causal anti-aliased decimation (`scipy.signal.butter` SOS + `sosfilt`, ZERO future
   leakage) of DREAMT 64 Hz BVP to `{64, 32, 25} Hz`.
2. Re-extracts causal cardiac features on the identical subject-grouped epochs & outer folds.
3. Evaluates Tier 2 Optical + causal forward HMM accuracy across `{64, 32, 25} Hz`, paired with
   analytical LED/AFE power scaling and multi-night battery projections for:
   - 150 mAh smartwatch (`3.7 V = 1,998 J`)
   - 50 mAh smart ring (`3.7 V = 666 J`)
   at `+0 / +50 / +100 uW` system floors, combining rate reduction + `v2.1.0` `A11b_v2_dwell`.
4. Computes an explicit **Per-Stage & Per-Endpoint Value of Optical Sensing** table comparing
   `static_tier0` (`0.37 mJ`) vs. `A11b_v2_dwell` (`52.46 mJ`) vs. `static_tier2` (`80.29 mJ`)
   across Wake, Light, Deep N3, REM F1 and TST/WASO/REM%/N3% MAE.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, find_peaks, sosfilt
from scipy.stats import kurtosis, skew
from sklearn.metrics import cohen_kappa_score, f1_score

from src.audit.dreamt_audit import (
    _epoch_majority_stage,
    discover_dreamt_files,
    extract_subject_id,
    strip_leading_preparation_epochs,
)
from src.audit.label_maps import NATIVE_VALID_STAGES, normalize_stage_token
from src.features.extract_dreamt import (
    _compute_phase_offset_from_tokens,
    _filter_ibis_outlier,
    _sample_entropy,
    _welch_hrv_bands,
)
from src.utils.io_atomic import atomic_save_json
from src.utils.paths import cap_workers
from src.utils.progress import ProgressHeartbeat, enable_live_console

ESTIMATE_STAMP = "ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER"
DEFAULT_RATES_HZ: tuple[int, ...] = (64, 32, 25)
CARDIAC_FEATURES: tuple[str, ...] = (
    "ppg_sqi_snr_db",
    "ppg_sqi_pass",
    "ppg_hr_mean",
    "ppg_hr_std",
    "ppg_ibi_mean_ms",
    "ppg_ibi_std_ms",
    "ppg_rmssd_ms",
    "ppg_pnn50",
    "ppg_perfusion_index",
    "ppg_pulse_amp_mean",
    "ppg_pulse_amp_std",
    "ppg_skewness",
    "ppg_kurtosis",
    "ppg_vlf_5m",
    "ppg_lf_5m",
    "ppg_hf_5m",
    "ppg_lf_hf_5m",
    "ppg_sampen_5m",
)
_EPS = 1e-12


def causal_decimate_bvp(
    bvp: np.ndarray,
    *,
    fs_in: float = 64.0,
    fs_out: float = 32.0,
) -> tuple[np.ndarray, float]:
    """Strictly causal anti-aliased IIR decimation (`sosfilt`, zero future leakage).

    For `fs_out < fs_in`:
    1. Applies a 4th-order causal Butterworth lowpass SOS filter at `0.85 * (fs_out / 2)`.
    2. Selects samples at timestamps `k * (fs_in / fs_out)` using causal floor indexing
       (`idx = floor(t) <= t`), guaranteeing modifying input sample `x[m]` never affects
       any output sample whose timestamp is `< m`.
    """
    x = np.asarray(bvp, dtype=np.float64)
    if fs_out >= fs_in or abs(fs_out - fs_in) < 1e-9:
        return x.copy(), float(fs_in)
    if fs_out <= 0.0:
        raise ValueError(f"fs_out must be positive, got {fs_out}")

    nyq_out = 0.5 * float(fs_out)
    cutoff_hz = min(0.85 * nyq_out, 0.49 * float(fs_in))
    sos_aa = butter(4, cutoff_hz, btype="lowpass", fs=float(fs_in), output="sos")

    finite = np.isfinite(x)
    x_safe = x if np.all(finite) else np.where(finite, x, 0.0)
    y_filt = sosfilt(sos_aa, x_safe)

    ratio = float(fs_in) / float(fs_out)
    if abs(ratio - round(ratio)) < 1e-9:
        step = int(round(ratio))
        y_dec = y_filt[::step]
        eff_fs = float(fs_in) / float(step)
    else:
        n_out = int(math.floor((x.size - 1) / ratio)) + 1 if x.size > 0 else 0
        t_idx = np.arange(n_out, dtype=np.float64) * ratio
        idx = np.floor(t_idx).astype(np.int64)
        idx = np.clip(idx, 0, max(0, x.size - 1))
        y_dec = y_filt[idx]
        eff_fs = float(fs_out)
    return y_dec, eff_fs


def extract_cardiac_features_at_rate(
    bvp_raw_64: np.ndarray,
    valid_abs_epochs: np.ndarray,
    offset_samples: int,
    *,
    fs_in: float = 64.0,
    fs_out: float = 64.0,
    epoch_sec: int = 30,
) -> dict[str, np.ndarray]:
    """Extract causal cardiac features from 64 Hz BVP causally decimated to `fs_out`."""
    n_valid = int(valid_abs_epochs.size)
    out = {c: np.full(n_valid, np.nan, dtype=np.float64) for c in CARDIAC_FEATURES}
    if n_valid == 0 or bvp_raw_64.size == 0:
        return out

    bvp_dec, eff_fs = causal_decimate_bvp(bvp_raw_64, fs_in=fs_in, fs_out=fs_out)
    samples_per_ep_in = int(round(fs_in * epoch_sec))
    ratio = fs_in / eff_fs
    samples_per_ep_out = max(16, int(round(eff_fs * epoch_sec)))

    # Causal bandpass filter at effective output sampling rate (0.5 - 3.5 Hz)
    hi_cut = min(3.5, 0.45 * eff_fs)
    sos_ppg = butter(3, [0.5, hi_cut], btype="bandpass", fs=eff_fs, output="sos")
    dec_finite = np.isfinite(bvp_dec)
    bvp_filt = sosfilt(sos_ppg, bvp_dec if np.all(dec_finite) else np.where(dec_finite, bvp_dec, 0.0))

    hann = np.hanning(samples_per_ep_out)
    freqs = np.fft.rfftfreq(samples_per_ep_out, d=1.0 / eff_fs)
    ppg_sig_mask = (freqs >= 0.5) & (freqs <= hi_cut)
    ppg_noise_mask = freqs > min(5.0, 0.40 * eff_fs)
    min_peak_dist = max(1, int(round(0.3 * eff_fs)))

    epoch_ibis: list[np.ndarray] = [np.empty(0, dtype=np.float64) for _ in range(n_valid)]
    raw_finite = np.isfinite(bvp_raw_64)

    for i in range(n_valid):
        abs_ep = int(valid_abs_epochs[i])
        in_start = offset_samples + abs_ep * samples_per_ep_in
        in_end = in_start + samples_per_ep_in
        if in_end <= bvp_raw_64.size and not np.all(raw_finite[in_start:in_end]):
            continue

        s0 = int(math.floor(in_start / ratio))
        s1 = s0 + samples_per_ep_out
        if s0 < 0 or s1 > bvp_dec.size:
            continue
        raw_ep = bvp_dec[s0:s1]
        flt_ep = bvp_filt[s0:s1]
        if not (np.all(np.isfinite(raw_ep)) and np.all(np.isfinite(flt_ep))):
            continue

        psd = np.abs(np.fft.rfft((raw_ep - np.mean(raw_ep)) * hann)) ** 2
        p_sig = float(np.sum(psd[ppg_sig_mask]))
        p_noise = float(np.sum(psd[ppg_noise_mask])) if np.any(ppg_noise_mask) else 0.0
        snr_db = 10.0 * math.log10((p_sig + _EPS) / (p_noise + _EPS))
        out["ppg_sqi_snr_db"][i] = snr_db

        flt_std = float(np.std(flt_ep))
        if flt_std <= _EPS:
            out["ppg_sqi_pass"][i] = 0.0
            continue

        peaks, _ = find_peaks(flt_ep, distance=min_peak_dist, prominence=0.2 * flt_std)
        sqi_ok = (snr_db >= 0.0) and (peaks.size >= 3)
        out["ppg_sqi_pass"][i] = 1.0 if sqi_ok else 0.0
        if not sqi_ok:
            continue

        raw_ibis = np.diff(peaks) * (1000.0 / eff_fs)
        valid_ibis = _filter_ibis_outlier(raw_ibis)
        epoch_ibis[i] = valid_ibis

        if valid_ibis.size >= 1:
            hrs = 60000.0 / valid_ibis
            out["ppg_hr_mean"][i] = float(np.mean(hrs))
            out["ppg_hr_std"][i] = float(np.std(hrs))
            out["ppg_ibi_mean_ms"][i] = float(np.mean(valid_ibis))
            out["ppg_ibi_std_ms"][i] = float(np.std(valid_ibis))
        if valid_ibis.size >= 2:
            diffs = np.diff(valid_ibis)
            out["ppg_rmssd_ms"][i] = float(np.sqrt(np.mean(diffs * diffs)))
            out["ppg_pnn50"][i] = float(np.mean(np.abs(diffs) > 50.0))

        dc = float(np.mean(np.abs(raw_ep)))
        ac = float(np.ptp(flt_ep))
        if dc > _EPS:
            out["ppg_perfusion_index"][i] = ac / dc
        amps: list[float] = []
        for k in range(peaks.size):
            p = int(peaks[k])
            lo = max(0, p - min_peak_dist)
            amps.append(float(flt_ep[p]) - float(np.min(flt_ep[lo : p + 1])))
        if amps:
            amps_arr = np.asarray(amps, dtype=np.float64)
            out["ppg_pulse_amp_mean"][i] = float(np.mean(amps_arr))
            out["ppg_pulse_amp_std"][i] = float(np.std(amps_arr))
        out["ppg_skewness"][i] = float(skew(flt_ep))
        out["ppg_kurtosis"][i] = float(kurtosis(flt_ep))

    # 5-min causal sliding IBI buffer for Welch HRV + SampEn
    win_5m = 10
    for i in range(n_valid):
        lo = max(0, i - win_5m + 1)
        buf_parts = [epoch_ibis[j] for j in range(lo, i + 1) if epoch_ibis[j].size > 0]
        if not buf_parts:
            continue
        ibi_buf = np.concatenate(buf_parts)
        vlf, lf, hf, lf_hf = _welch_hrv_bands(ibi_buf)
        out["ppg_vlf_5m"][i] = vlf
        out["ppg_lf_5m"][i] = lf
        out["ppg_hf_5m"][i] = hf
        out["ppg_lf_hf_5m"][i] = lf_hf
        out["ppg_sampen_5m"][i] = _sample_entropy(ibi_buf, m=2, r_scale=0.2)
    return out


def _extract_subject_multi_rate(
    csv_path: Path,
    subject_id: str,
    rates_hz: Sequence[int],
    *,
    offset_override: int | None = None,
    epoch_sec: int = 30,
    fs_in: int = 64,
) -> tuple[str, dict[int, pd.DataFrame]]:
    df = pd.read_csv(csv_path, usecols=["BVP", "Sleep_Stage"])
    n_rows = int(len(df))
    samples_per_epoch = fs_in * epoch_sec
    raw_stage = df["Sleep_Stage"].to_numpy(dtype=object)
    norm_tokens = np.fromiter((normalize_stage_token(tok) for tok in raw_stage), dtype=object, count=n_rows)
    offset = int(offset_override) if offset_override is not None else _compute_phase_offset_from_tokens(norm_tokens, samples_per_epoch)
    n_total_epochs = (n_rows - offset) // samples_per_epoch
    aligned_end = offset + n_total_epochs * samples_per_epoch
    ep_mat = norm_tokens[offset:aligned_end].reshape(n_total_epochs, samples_per_epoch)
    ep_stages = [_epoch_majority_stage(ep_mat[i])[0] for i in range(n_total_epochs)]
    start_idx, _ = strip_leading_preparation_epochs(ep_stages)
    valid_abs = np.asarray(
        [ep for ep in range(start_idx, n_total_epochs) if ep_stages[ep] in NATIVE_VALID_STAGES],
        dtype=np.int64,
    )
    bvp_raw = pd.to_numeric(df["BVP"], errors="coerce").to_numpy(dtype=np.float64)

    by_rate: dict[int, pd.DataFrame] = {}
    for rate in rates_hz:
        feats = extract_cardiac_features_at_rate(
            bvp_raw,
            valid_abs,
            offset,
            fs_in=float(fs_in),
            fs_out=float(rate),
            epoch_sec=epoch_sec,
        )
        rdf = pd.DataFrame(feats)
        rdf.insert(0, "subject_id", subject_id)
        rdf.insert(1, "epoch_idx", np.arange(len(valid_abs), dtype=np.int64))
        by_rate[int(rate)] = rdf
    return subject_id, by_rate


def _causal_hmm_forward(probs: np.ndarray, pi: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Strictly causal forward-only HMM filter (0 s lookahead)."""
    n, k = probs.shape
    out = np.zeros_like(probs, dtype=np.float64)
    if n == 0:
        return out
    belief = pi * np.maximum(probs[0], 1e-12)
    s = float(np.sum(belief))
    belief = belief / s if s > 0 else np.full(k, 1.0 / k)
    out[0] = belief
    for t in range(1, n):
        pred = belief @ trans
        belief = pred * np.maximum(probs[t], 1e-12)
        s = float(np.sum(belief))
        belief = belief / s if s > 0 else out[t - 1]
        out[t] = belief
    return out


def _fit_hmm_params(df_tr: pd.DataFrame, y_tr: np.ndarray, n_classes: int = 4, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    counts = np.full((n_classes, n_classes), alpha, dtype=np.float64)
    init = np.full(n_classes, alpha, dtype=np.float64)
    for _, grp in df_tr.groupby("subject_id", sort=False):
        ys = grp["stage_4"].to_numpy(dtype=np.int64)
        if ys.size == 0:
            continue
        init[ys[0]] += 1.0
        for a, b in zip(ys[:-1], ys[1:]):
            counts[a, b] += 1.0
    pi = init / np.sum(init)
    trans = counts / np.sum(counts, axis=1, keepdims=True)
    return pi, trans


def _compute_sleep_endpoint_maes(df_eval: pd.DataFrame, pred_col: str = "pred_4") -> dict[str, float]:
    """Compute subject-level TST, WASO, REM%, and N3% MAEs (0=W, 1=L, 2=N3, 3=R)."""
    tst_err, waso_err, rem_err, n3_err = [], [], [], []
    for _, g in df_eval.groupby("subject_id", sort=False):
        yt = g["stage_4"].to_numpy(dtype=np.int64)
        yp = g[pred_col].to_numpy(dtype=np.int64)
        n = max(1, yt.size)
        tst_t = 0.5 * float(np.sum(yt > 0))
        tst_p = 0.5 * float(np.sum(yp > 0))
        tst_err.append(abs(tst_p - tst_t))

        # WASO: wake epochs after first sleep epoch
        st = np.flatnonzero(yt > 0)
        sp = np.flatnonzero(yp > 0)
        waso_t = 0.5 * float(np.sum(yt[st[0]:] == 0)) if st.size > 0 else 0.0
        waso_p = 0.5 * float(np.sum(yp[sp[0]:] == 0)) if sp.size > 0 else 0.0
        waso_err.append(abs(waso_p - waso_t))

        n3_t = 100.0 * float(np.sum(yt == 2)) / n
        n3_p = 100.0 * float(np.sum(yp == 2)) / n
        rem_t = 100.0 * float(np.sum(yt == 3)) / n
        rem_p = 100.0 * float(np.sum(yp == 3)) / n
        n3_err.append(abs(n3_p - n3_t))
        rem_err.append(abs(rem_p - rem_t))

    return {
        "tst_mae_min": round(float(np.mean(tst_err)) if tst_err else float("nan"), 3),
        "waso_mae_min": round(float(np.mean(waso_err)) if waso_err else float("nan"), 3),
        "rem_pct_mae": round(float(np.mean(rem_err)) if rem_err else float("nan"), 3),
        "n3_pct_mae": round(float(np.mean(n3_err)) if n3_err else float("nan"), 3),
    }


def _compute_stage_metrics(df_eval: pd.DataFrame, pred_col: str = "pred_4") -> dict[str, Any]:
    yt = df_eval["stage_4"].to_numpy(dtype=np.int64)
    yp = df_eval[pred_col].to_numpy(dtype=np.int64)
    f1s = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
    subj_k = []
    for _, g in df_eval.groupby("subject_id", sort=False):
        gt = g["stage_4"].to_numpy(dtype=np.int64)
        gp = g[pred_col].to_numpy(dtype=np.int64)
        if np.unique(gt).size >= 2:
            subj_k.append(float(cohen_kappa_score(gt, gp, labels=[0, 1, 2, 3])))
    return {
        "pooled_kappa_4": round(float(cohen_kappa_score(yt, yp, labels=[0, 1, 2, 3])), 5),
        "subj_kappa_4_mean": round(float(np.mean(subj_k)) if subj_k else float("nan"), 5),
        "subj_kappa_4_std": round(float(np.std(subj_k)) if subj_k else float("nan"), 5),
        "macro_f1": round(float(np.mean(f1s)), 5),
        "f1_wake": round(float(f1s[0]), 5),
        "f1_light": round(float(f1s[1]), 5),
        "f1_deep_n3": round(float(f1s[2]), 5),
        "f1_rem": round(float(f1s[3]), 5),
        **_compute_sleep_endpoint_maes(df_eval, pred_col=pred_col),
    }


def compute_battery_projections(
    rates_hz: Sequence[int] = DEFAULT_RATES_HZ,
    *,
    duty_a11b_v2: float = 0.646688,
    base_ppg_afe_mj: float = 32.4,
    base_ppg_led_mj: float = 45.0,
    base_non_ppg_mj: float = 2.89,
    epoch_sec: float = 30.0,
    night_hours: float = 8.0,
    capacities_mah: Sequence[float] = (150.0, 50.0),
    nominal_v: float = 3.7,
    system_floors_uw: Sequence[float] = (0.0, 50.0, 100.0),
) -> list[dict[str, Any]]:
    """Analytical multi-night battery projections combining PPG rate reduction + `v2.1` duty cycle."""
    epochs_per_night = (night_hours * 3600.0) / epoch_sec
    rows: list[dict[str, Any]] = []
    for fs in rates_hz:
        scale = float(fs) / 64.0
        # ASSUMPTION: LED drive scales linearly with PRF; AFE retains 25% static bias floor.
        afe_mj = base_ppg_afe_mj * (0.25 + 0.75 * scale)
        led_mj = base_ppg_led_mj * scale
        ppg_ep_mj = afe_mj + led_mj

        for mode, duty in (("static_tier2", 1.0), ("A11b_v2_dwell", float(duty_a11b_v2))):
            ep_mj = base_non_ppg_mj + duty * ppg_ep_mj
            sleep_j_per_night = (ep_mj * epochs_per_night) / 1000.0
            for cap_mah in capacities_mah:
                bat_j = cap_mah * nominal_v * 3.6
                for floor_uw in system_floors_uw:
                    # 8 h/night sleep window floor energy
                    floor_sleep_j = (floor_uw * 1.0e-6) * (night_hours * 3600.0)
                    # 24 h/day floor energy (realistic always-on wearable)
                    floor_24h_j = (floor_uw * 1.0e-6) * (24.0 * 3600.0)
                    nights_sleep_only = bat_j / max(sleep_j_per_night + floor_sleep_j, 1e-9)
                    nights_24h_floor = bat_j / max(sleep_j_per_night + floor_24h_j, 1e-9)
                    rows.append({
                        "ppg_rate_hz": int(fs),
                        "mode": mode,
                        "duty_cycle_pct": round(100.0 * duty, 2),
                        "ppg_afe_mj_per_ep": round(afe_mj, 3),
                        "ppg_led_mj_per_ep": round(led_mj, 3),
                        "total_mj_per_ep": round(ep_mj, 3),
                        "sleep_j_per_night": round(sleep_j_per_night, 3),
                        "battery_mah": int(cap_mah),
                        "battery_j": round(bat_j, 1),
                        "system_floor_uw": int(floor_uw),
                        "nights_8h_sleep_window": round(nights_sleep_only, 2),
                        "nights_24h_with_floor": round(nights_24h_floor, 2),
                        "estimate_stamp": ESTIMATE_STAMP,
                    })
    return rows


def compute_per_stage_optical_value(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Compare `static_tier0` (0.37 mJ) vs `A11b_v2_dwell` (52.46 mJ) vs `static_tier2` (80.29 mJ)."""
    oof_candidates = [
        (output_dir / "cascade" / "oof_predictions_a11b.parquet"),
        (data_dir / "cascade_v2" / "oof_preds_cascade_v2.parquet"),
    ]
    out: dict[str, Any] = {
        "status": "OK",
        "estimate_stamp": ESTIMATE_STAMP,
        "energy_refs_mj_per_ep": {
            "static_tier0": 0.37,
            "A11b_v2_dwell": 52.46,
            "static_tier2": 80.29,
        },
        "models": {},
    }

    p_v2 = data_dir / "cascade_v2" / "oof_preds_cascade_v2.parquet"
    if p_v2.is_file():
        df_v2 = pd.read_parquet(p_v2)
        if {"subject_id", "y_true", "pred_a11b_v2_dwell_hmm"}.issubset(df_v2.columns):
            tmp = df_v2.rename(columns={"y_true": "stage_4", "pred_a11b_v2_dwell_hmm": "pred_4"})
            out["models"]["A11b_v2_dwell"] = _compute_stage_metrics(tmp, pred_col="pred_4")
            if "pred_a10c_hmm" in df_v2.columns:
                tmp_a10 = df_v2.rename(columns={"y_true": "stage_4", "pred_a10c_hmm": "pred_4"})
                out["models"]["A10c_time_of_night_b6"] = _compute_stage_metrics(tmp_a10, pred_col="pred_4")

    # Populate static_tier0 and static_tier2 directly from saved v1.0.0 OOF if available
    p_stats = output_dir / "stats" / "stats_suite_summary.json"
    if p_stats.is_file():
        st_rep = json.loads(p_stats.read_text(encoding="utf-8"))
        ms = st_rep.get("method_summaries", {})
        for key in ("static_tier0", "static_tier2"):
            if key in ms and key not in out["models"]:
                out["models"][key] = ms[key]

    # Fallback: read v1.0.0 A11b OOF if v2 parquet absent
    p_v1 = output_dir / "cascade" / "oof_predictions_a11b.parquet"
    if "A11b_v2_dwell" not in out["models"] and p_v1.is_file():
        df_v1 = pd.read_parquet(p_v1)
        if {"subject_id", "y_true", "pred_hmm"}.issubset(df_v1.columns):
            tmp_v1 = df_v1.rename(columns={"y_true": "stage_4", "pred_hmm": "pred_4"})
            out["models"]["A11b_v1"] = _compute_stage_metrics(tmp_v1, pred_col="pred_4")

    # Also include locked v2.1 summary reference values if present
    v2_sum_p = output_dir / "cascade_v2" / "v2_cascade_summary.json"
    if v2_sum_p.is_file():
        v2_sum = json.loads(v2_sum_p.read_text(encoding="utf-8"))
        out["v2_1_locked_ref"] = {
            "static_tier0_k4": v2_sum.get("v1_0_0_baseline_dreamt", {}).get("static_tier0_k4"),
            "static_tier2_k4": v2_sum.get("v1_0_0_baseline_dreamt", {}).get("static_tier2_k4"),
            "a11b_v2_dwell": v2_sum.get("a11b_v2_dwell_60pct"),
        }

    # Compute exact deltas vs static_tier0 when both exist
    if "static_tier0" in out["models"] and "static_tier2" in out["models"]:
        t0 = out["models"]["static_tier0"]
        t2 = out["models"]["static_tier2"]
        out["delta_tier2_minus_tier0"] = {
            k: round(float(t2[k]) - float(t0[k]), 5)
            for k in ("pooled_kappa_4", "macro_f1", "f1_wake", "f1_light", "f1_deep_n3", "f1_rem", "tst_mae_min", "waso_mae_min", "rem_pct_mae", "n3_pct_mae")
            if k in t0 and k in t2
        }
    return out


def run_hw_sweep_stage(
    cfg: Mapping[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    dreamt_dir: Path,
    max_workers: int = 16,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    folds_limit: int | None = None,
    rates_hz: Sequence[int] = DEFAULT_RATES_HZ,
) -> dict[str, Any]:
    """Run Stage `hw_sweep`: 2-tier C99 export + causal PPG rate sweep + battery & optical value."""
    enable_live_console()
    t0 = time.monotonic()
    n_workers = cap_workers(min(int(max_workers), 16))
    seed = int(cfg.get("seed", 42))

    from src.energy.c_export import run_c_export_2tier_v2
    from src.utils.paths import load_paths
    base_paths = load_paths()

    out_hw = output_dir / "hw_sweep"
    out_hw.mkdir(parents=True, exist_ok=True)

    # 1) Complete 2-Tier Cortex-M4F export & full runtime SRAM/latency audit
    c_export_v2 = run_c_export_2tier_v2(
        cfg,
        code_dir=code_dir,
        output_dir=output_dir,
        data_dir=data_dir,
        scratch_dir=scratch_dir,
        smoke_test=smoke_test,
    )

    # 2) Causal PPG sampling-rate sweep ({64, 32, 25} Hz)
    causal_path = base_paths.data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_paths.output_dir / "splits" / "dreamt_cv_splits.json"
    inv_csv = base_paths.output_dir / "audit" / "dreamt_subject_inventory.csv"

    df_base = pd.read_parquet(causal_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    inv_offsets: dict[str, int] = {}
    if inv_csv.is_file():
        inv_df = pd.read_csv(inv_csv)
        for _, r in inv_df.iterrows():
            inv_offsets[str(r["subject_id"])] = int(r["psg_epoch_offset_samples"])

    _, files = discover_dreamt_files(dreamt_dir)
    sub_map = {extract_subject_id(p): p for p in files}
    all_subs = sorted(s for s in df_base["subject_id"].astype(str).unique() if s in sub_map)
    if limit_subjects is not None:
        selected_subs = all_subs[: max(1, int(limit_subjects))]
    elif smoke_test:
        selected_subs = all_subs[:4]
    else:
        selected_subs = all_subs

    df_sub = df_base[df_base["subject_id"].astype(str).isin(set(selected_subs))].copy().reset_index(drop=True)
    # Tier 2 optical feature set from Fold 0 checkpoint
    import pickle
    t2_ckpt = sorted((base_paths.data_dir / "checkpoints" / "cascade_tiers").glob("fold0_tier2_*.pkl"))[0]
    with open(t2_ckpt, "rb") as f:
        t2_features = list(pickle.load(f)["feature_names"])

    print(
        f"[HW-Sweep] extracting causal cardiac features for {len(selected_subs)} subj x {list(rates_hz)} Hz "
        f"(workers={n_workers}, smoke_test={smoke_test})",
        flush=True,
    )
    jobs = [
        (sub_map[s], s, inv_offsets.get(s))
        for s in selected_subs
    ]
    results = Parallel(n_jobs=min(n_workers, max(1, len(jobs))), prefer="processes")(
        delayed(_extract_subject_multi_rate)(cp, sid, rates_hz, offset_override=off)
        for cp, sid, off in jobs
    )

    rate_dfs: dict[int, pd.DataFrame] = {}
    for rate in rates_hz:
        r_parts = [by_r[int(rate)] for _, by_r in results]
        r_cat = pd.concat(r_parts, ignore_index=True)
        merged = df_sub.merge(r_cat, on=["subject_id", "epoch_idx"], how="left", suffixes=("", "_new"))
        for col in CARDIAC_FEATURES:
            nc = f"{col}_new"
            if nc in merged.columns:
                merged[col] = merged[nc]
                merged.drop(columns=[nc], inplace=True)
        rate_dfs[int(rate)] = merged

    n_folds = int(folds_limit) if folds_limit is not None else (1 if smoke_test else len(splits["outer_folds"]))
    rate_metrics: dict[str, Any] = {}
    with ProgressHeartbeat(total=len(rates_hz) * n_folds, desc="PPG Rate Sweep", every_sec=5.0, every_n=1) as hb:
        for rate in rates_hz:
            df_r = rate_dfs[int(rate)]
            oof_parts: list[pd.DataFrame] = []
            for fold_idx in range(n_folds):
                fold = splits["outer_folds"][fold_idx]
                tr_subs = set(str(s) for s in fold["train_subjects"])
                te_subs = set(str(s) for s in fold["test_subjects"])
                df_tr = df_r[df_r["subject_id"].astype(str).isin(tr_subs)]
                df_te = df_r[df_r["subject_id"].astype(str).isin(te_subs)]
                if len(df_tr) == 0 or len(df_te) == 0:
                    # Smoke test with 4 subjects may not span both splits of fold 0; use 50/50 subject split
                    u_subs = sorted(df_r["subject_id"].astype(str).unique())
                    mid = max(1, len(u_subs) // 2)
                    df_tr = df_r[df_r["subject_id"].astype(str).isin(set(u_subs[:mid]))]
                    df_te = df_r[df_r["subject_id"].astype(str).isin(set(u_subs[mid:]))]

                X_tr = df_tr[t2_features].to_numpy(dtype=np.float64)
                y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
                X_te = df_te[t2_features].to_numpy(dtype=np.float64)
                y_te = df_te["stage_4"].to_numpy(dtype=np.int64)

                clf = lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=4,
                    n_estimators=100 if smoke_test else 300,
                    num_leaves=31,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed + fold_idx,
                    n_jobs=min(n_workers, 8),
                    verbose=-1,
                )
                clf.fit(X_tr, y_tr)
                probs = clf.predict_proba(X_te)
                pi, trans = _fit_hmm_params(df_tr, y_tr, n_classes=4)
                preds_hmm = np.zeros(len(df_te), dtype=np.int64)
                pos = 0
                for _, grp in df_te.groupby("subject_id", sort=False):
                    m = len(grp)
                    p_seq = probs[pos : pos + m]
                    post = _causal_hmm_forward(p_seq, pi, trans)
                    preds_hmm[pos : pos + m] = np.argmax(post, axis=1)
                    pos += m

                part = pd.DataFrame({
                    "subject_id": df_te["subject_id"].to_numpy(),
                    "stage_4": y_te,
                    "pred_4": preds_hmm,
                })
                oof_parts.append(part)
                hb.update(1, extra_kv=f"{rate}Hz fold{fold_idx}")

            oof_all = pd.concat(oof_parts, ignore_index=True)
            sqi_pass_rate = float(np.nanmean(df_r["ppg_sqi_pass"].to_numpy(dtype=np.float64)))
            rate_metrics[f"{rate}_hz"] = {
                "ppg_rate_hz": int(rate),
                "n_subjects_evaluated": int(oof_all["subject_id"].nunique()),
                "n_epochs_evaluated": int(len(oof_all)),
                "ppg_sqi_pass_pct": round(100.0 * sqi_pass_rate, 2),
                **_compute_stage_metrics(oof_all, pred_col="pred_4"),
            }

    # 3) Multi-night battery projections
    battery_rows = compute_battery_projections(rates_hz=rates_hz)
    pd.DataFrame(battery_rows).to_csv(out_hw / "battery_projections.csv", index=False)

    # 4) Per-stage & per-endpoint optical sensing value
    optical_value = compute_per_stage_optical_value(base_paths.data_dir, base_paths.output_dir)

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "version": "v2.4",
        "stage": "hw_sweep",
        "smoke_test": smoke_test,
        "estimate_stamp": ESTIMATE_STAMP,
        "ppk2_status": "PENDING",
        "rates_hz": list(rates_hz),
        "n_subjects": len(selected_subs),
        "n_folds_evaluated": n_folds,
        "decimation_method": "causal 4th-order Butterworth SOS lowpass (0.85 * fs_out/2) + sosfilt + floor index",
        "c_export_2tier_v2": {
            "total_flash_bytes": c_export_v2["total_flash_bytes"],
            "flash_reduction_vs_v14_bytes": c_export_v2["flash_reduction_vs_v14_bytes"],
            "flash_reduction_vs_v14_pct": c_export_v2["flash_reduction_vs_v14_pct"],
            "total_runtime_sram_bytes": c_export_v2["runtime_sram_breakdown"]["total_runtime_sram_bytes"],
            "nrf52840_sram_pct": c_export_v2["runtime_sram_breakdown"]["utilization"]["nrf52840_256kb_pct"],
            "apollo4_1mb_sram_pct": c_export_v2["runtime_sram_breakdown"]["utilization"]["apollo4_1mb_pct"],
            "latency_breakdown": c_export_v2["latency_breakdown"],
        },
        "sampling_rate_sweep": rate_metrics,
        "battery_projections_csv": str(out_hw / "battery_projections.csv"),
        "battery_projections_preview": [
            r for r in battery_rows if r["mode"] == "A11b_v2_dwell" and r["system_floor_uw"] in (0, 50, 100)
        ],
        "per_stage_optical_value": optical_value,
        "runtime_sec": elapsed,
    }
    summary_path = out_hw / "hw_sweep_summary.json"
    atomic_save_json(summary, summary_path, scratch_dir, indent=2, sort_keys=False)
    print(f"[HW-Sweep] COMPLETE in {elapsed:.2f}s -> {summary_path}", flush=True)
    return summary
