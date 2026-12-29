"""Strictly causal multi-scale feature extraction for DREAMT v2.2.0.

Key guarantees:
1. Phase-aligned slicing using Phase 1's `psg_epoch_offset_samples` /
   `first_non_p_sample` from `dreamt_subject_inventory.csv` (matching
   `src/audit/dreamt_audit.py` exactly). Never slices naively from sample 0.
2. Continuous causal `scipy.signal.sosfilt` from recording start so IIR
   transients settle during leading 'P' epochs before `first_non_p_sample`.
   Drops 'P' and interior 'Missing' epochs cleanly after epoch slicing.
3. Strictly causal rolling context over past valid epochs [t-W+1 ... t] only,
   and causal expanding trailing median/IQR scaling.
4. No silent imputation: invalid PPG epochs or outlier IBIs stay NaN.
5. `--non-causal-ablation` uses `sosfiltfilt` and whole-night z-scoring ONLY
   for a separate cache (`dreamt_noncausal_features.parquet`) for Ablation A12.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

from src.audit.dreamt_audit import (
    _epoch_majority_stage,
    discover_dreamt_files,
    extract_subject_id,
    strip_leading_preparation_epochs,
)
from src.audit.label_maps import (
    NATIVE_VALID_STAGES,
    PRIMARY_4CLASS_MAP,
    SECONDARY_3CLASS_MAP,
    SECONDARY_5CLASS_MAP,
    normalize_stage_token,
)
from src.features.registry import DSP_NODES, all_feature_names
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers

LOGGER = logging.getLogger(__name__)

_EPS = 1e-12
_RAD_TO_DEG = 180.0 / math.pi


def _sample_entropy(x: np.ndarray, m: int = 2, r_scale: float = 0.2) -> float:
    """Compute Sample Entropy (m, r=r_scale*std) on 1D finite array.

    Returns NaN if series is too short (<15) or nearly constant.
    """
    n = x.size
    if n < 15:
        return float("nan")
    if n > 300:
        x = x[-300:]
        n = x.size
    sigma = float(np.std(x))
    if not math.isfinite(sigma) or sigma < 1e-9:
        return float("nan")
    r = r_scale * sigma

    def _count_matches(dim: int) -> int:
        k = n - dim
        if k <= 1:
            return 0
        # Build (k, dim) embedding
        emb = np.lib.stride_tricks.sliding_window_view(x, dim)[:k]
        # Pairwise Chebyshev distance in upper triangle (i < j)
        diff = np.abs(emb[:, None, :] - emb[None, :, :])
        cheb = np.max(diff, axis=2)
        iu = np.triu_indices(k, k=1)
        return int(np.sum(cheb[iu] <= r))

    b = _count_matches(m)
    a = _count_matches(m + 1)
    if b == 0 or a == 0:
        return float("nan")
    return float(-math.log(a / b))


def _filter_ibis_outlier(ibis_ms: np.ndarray) -> np.ndarray:
    """Keep IBIs in [300, 2000] ms and within 35% of epoch median."""
    if ibis_ms.size == 0:
        return ibis_ms
    valid = ibis_ms[(ibis_ms >= 300.0) & (ibis_ms <= 2000.0)]
    if valid.size >= 3:
        med = float(np.median(valid))
        if med > 0:
            valid = valid[np.abs(valid - med) <= 0.35 * med]
    return valid


def _welch_hrv_bands(ibis_ms: np.ndarray, interp_fs: float = 4.0) -> tuple[float, float, float, float]:
    """Compute (VLF, LF, HF, LF/HF) from an ordered sliding IBI buffer in ms."""
    if ibis_ms.size < 20:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    t_cum = np.cumsum(ibis_ms) / 1000.0
    t_cum = t_cum - t_cum[0]
    dur = float(t_cum[-1])
    if dur < 30.0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    t_grid = np.arange(0.0, dur, 1.0 / interp_fs)
    if t_grid.size < 64:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    ibi_interp = np.interp(t_grid, t_cum, ibis_ms)
    ibi_interp = ibi_interp - np.mean(ibi_interp)

    nperseg = min(ibi_interp.size, 256)
    freqs, psd = welch(ibi_interp, fs=interp_fs, nperseg=nperseg)

    def _band_power(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return float("nan")
        return float(np.trapezoid(psd[mask], freqs[mask]))

    vlf = _band_power(0.003, 0.04)
    lf = _band_power(0.04, 0.15)
    hf = _band_power(0.15, 0.40)
    lf_hf = (lf / hf) if (math.isfinite(lf) and math.isfinite(hf) and hf > _EPS) else float("nan")
    return (vlf, lf, hf, lf_hf)


def _linear_slope(y: np.ndarray) -> float:
    """Fast OLS slope against evenly spaced index 0..n-1 ignoring NaNs."""
    mask = np.isfinite(y)
    if np.sum(mask) < 2:
        return float("nan")
    x = np.arange(y.size, dtype=np.float64)[mask]
    yv = y[mask]
    xm = x - np.mean(x)
    denom = float(np.sum(xm * xm))
    if denom <= _EPS:
        return float("nan")
    return float(np.sum(xm * (yv - np.mean(yv))) / denom)


def _causal_expanding_robust_z(arr: np.ndarray, *, non_causal: bool = False) -> np.ndarray:
    """Causal expanding trailing median/IQR scaling (or whole-night z if non_causal)."""
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if non_causal:
        finite = arr[np.isfinite(arr)]
        if finite.size >= 2:
            mu = float(np.mean(finite))
            sd = float(np.std(finite))
            if sd > _EPS:
                out = (arr - mu) / sd
        return out

    seen: list[float] = []
    for t in range(n):
        v = float(arr[t])
        if math.isfinite(v):
            seen.append(v)
        if len(seen) >= 3 and math.isfinite(v):
            sv = np.asarray(seen, dtype=np.float64)
            med = float(np.median(sv))
            q75, q25 = np.percentile(sv, [75.0, 25.0])
            iqr = float(q75 - q25)
            if iqr > _EPS:
                out[t] = (v - med) / iqr
    return out


def _causal_rolling_mean_std(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling mean and std over past [t-window+1 ... t] valid values."""
    s = pd.Series(arr, dtype="float64")
    r = s.rolling(window=window, min_periods=1)
    return r.mean().to_numpy(dtype=np.float64), r.std(ddof=0).to_numpy(dtype=np.float64)


def _causal_rolling_median(arr: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(arr, dtype="float64")
    return s.rolling(window=window, min_periods=1).median().to_numpy(dtype=np.float64)


def _causal_rolling_slope(arr: np.ndarray, window: int) -> np.ndarray:
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - window + 1)
        out[t] = _linear_slope(arr[lo : t + 1])
    return out


def _compute_phase_offset_from_tokens(
    norm_tokens: np.ndarray,
    samples_per_epoch: int,
) -> int:
    """Exact Phase 1 phase-offset computation matching `src/audit/dreamt_audit.py`."""
    n_rows = norm_tokens.size
    change_indices = np.flatnonzero(norm_tokens[1:] != norm_tokens[:-1]) + 1
    if change_indices.size > 0:
        trans_mods, trans_mod_counts = np.unique(
            change_indices % samples_per_epoch, return_counts=True
        )
        mode_transition_mod = int(trans_mods[int(np.argmax(trans_mod_counts))])
    else:
        mode_transition_mod = 0

    non_p_indices = np.flatnonzero(norm_tokens != "P")
    first_non_p_sample = int(non_p_indices[0]) if non_p_indices.size > 0 else n_rows

    if first_non_p_sample > 0:
        return first_non_p_sample % samples_per_epoch
    if change_indices.size > 0:
        return mode_transition_mod
    return 0


def extract_features_from_dataframe(
    df: pd.DataFrame,
    *,
    subject_id: str,
    fs_hz: int = 64,
    epoch_sec: int = 30,
    psg_epoch_offset_samples: int | None = None,
    non_causal_ablation: bool = False,
    expected_valid_epochs: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Extract strictly causal (or ablation non-causal) features from a single subject DataFrame.

    Returns (features_df, node_timings_sec).
    """
    node_time: dict[str, float] = {k: 0.0 for k in DSP_NODES}
    samples_per_epoch = fs_hz * epoch_sec
    n_rows = int(len(df))
    if n_rows < samples_per_epoch:
        raise ValueError(f"{subject_id}: n_rows={n_rows} < samples_per_epoch={samples_per_epoch}")

    # Normalize stage tokens across raw stream.
    raw_stage_series = df["Sleep_Stage"].to_numpy(dtype=object)
    norm_tokens = np.fromiter(
        (normalize_stage_token(tok) for tok in raw_stage_series),
        dtype=object,
        count=n_rows,
    )

    if psg_epoch_offset_samples is None:
        offset = _compute_phase_offset_from_tokens(norm_tokens, samples_per_epoch)
    else:
        offset = int(psg_epoch_offset_samples)

    n_total_epochs = (n_rows - offset) // samples_per_epoch
    if n_total_epochs <= 0:
        raise ValueError(f"{subject_id}: n_total_epochs={n_total_epochs} with offset={offset}")

    aligned_start = offset
    aligned_end = aligned_start + n_total_epochs * samples_per_epoch

    # Extract raw continuous signal arrays (float64, no silent imputation).
    bvp_raw = pd.to_numeric(df["BVP"], errors="coerce").to_numpy(dtype=np.float64)
    eda_raw = pd.to_numeric(df["EDA"], errors="coerce").to_numpy(dtype=np.float64)
    temp_raw = pd.to_numeric(df["TEMP"], errors="coerce").to_numpy(dtype=np.float64)
    acc_x_raw = pd.to_numeric(df["ACC_X"], errors="coerce").to_numpy(dtype=np.float64)
    acc_y_raw = pd.to_numeric(df["ACC_Y"], errors="coerce").to_numpy(dtype=np.float64)
    acc_z_raw = pd.to_numeric(df["ACC_Z"], errors="coerce").to_numpy(dtype=np.float64)

    # Continuous filtering from sample 0 (so IIR transients settle during leading P epochs).
    t0 = time.perf_counter()
    sos_ppg = butter(3, [0.5, 3.5], btype="bandpass", fs=fs_hz, output="sos")
    bvp_finite = np.isfinite(bvp_raw)
    if np.all(bvp_finite):
        bvp_filt = sosfiltfilt(sos_ppg, bvp_raw) if non_causal_ablation else sosfilt(sos_ppg, bvp_raw)
    else:
        # Filter on zero-filled copy solely to keep finite epochs well-behaved;
        # epochs containing any non-finite raw sample are explicitly masked to NaN below.
        tmp = np.where(bvp_finite, bvp_raw, 0.0)
        bvp_filt = sosfiltfilt(sos_ppg, tmp) if non_causal_ablation else sosfilt(sos_ppg, tmp)
    node_time["ppg_filter_sos"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    sos_eda = butter(3, 1.0, btype="lowpass", fs=fs_hz, output="sos")
    sos_eda_tonic = butter(2, 0.05, btype="lowpass", fs=fs_hz, output="sos")
    eda_finite = np.isfinite(eda_raw)
    tmp_eda = eda_raw if np.all(eda_finite) else np.where(eda_finite, eda_raw, 0.0)
    if non_causal_ablation:
        eda_filt = sosfiltfilt(sos_eda, tmp_eda)
        eda_tonic = sosfiltfilt(sos_eda_tonic, eda_filt)
    else:
        eda_filt = sosfilt(sos_eda, tmp_eda)
        eda_tonic = sosfilt(sos_eda_tonic, eda_filt)
    eda_phasic = eda_filt - eda_tonic
    node_time["eda_filter_sos"] += time.perf_counter() - t0

    # Phase-aligned epoch slicing.
    epoch_token_matrix = norm_tokens[aligned_start:aligned_end].reshape(
        n_total_epochs, samples_per_epoch
    )
    epoch_stages: list[str] = []
    epoch_mixed: list[bool] = []
    for ep_idx in range(n_total_epochs):
        st, is_mixed = _epoch_majority_stage(epoch_token_matrix[ep_idx])
        epoch_stages.append(st)
        epoch_mixed.append(is_mixed)

    start_idx, _ = strip_leading_preparation_epochs(epoch_stages)

    # Keep only valid nocturnal stages W, N1, N2, N3, R after stripping leading P/Missing.
    valid_abs_idx: list[int] = []
    valid_stages: list[str] = []
    valid_mixed: list[bool] = []
    for abs_ep in range(start_idx, n_total_epochs):
        st = epoch_stages[abs_ep]
        if st in NATIVE_VALID_STAGES:
            valid_abs_idx.append(abs_ep)
            valid_stages.append(st)
            valid_mixed.append(epoch_mixed[abs_ep])

    n_valid = len(valid_abs_idx)
    if expected_valid_epochs is not None and n_valid != expected_valid_epochs:
        raise AssertionError(
            f"{subject_id}: extracted n_valid_epochs={n_valid} != "
            f"inventory expected={expected_valid_epochs} (offset={offset})"
        )

    valid_ep_arr = np.asarray(valid_abs_idx, dtype=np.int64)

    def _slice_valid(arr: np.ndarray) -> np.ndarray:
        return arr[aligned_start:aligned_end].reshape(n_total_epochs, samples_per_epoch)[valid_ep_arr]

    bvp_raw_ep = _slice_valid(bvp_raw)
    bvp_filt_ep = _slice_valid(bvp_filt)
    eda_raw_ep = _slice_valid(eda_raw)
    eda_tonic_ep = _slice_valid(eda_tonic)
    eda_phasic_ep = _slice_valid(eda_phasic)
    temp_ep = _slice_valid(temp_raw)
    ax_ep = _slice_valid(acc_x_raw)
    ay_ep = _slice_valid(acc_y_raw)
    az_ep = _slice_valid(acc_z_raw)

    # Allocate feature dict with NaNs by default (no silent imputation).
    feat_cols = all_feature_names(include_time=True)
    data: dict[str, np.ndarray] = {c: np.full(n_valid, np.nan, dtype=np.float64) for c in feat_cols}

    # --- Precompute Hann window & rfft freq axis for spectral features ---
    hann = np.hanning(samples_per_epoch)
    freqs = np.fft.rfftfreq(samples_per_epoch, d=1.0 / fs_hz)
    ppg_sig_mask = (freqs >= 0.5) & (freqs <= 3.5)
    ppg_noise_mask = freqs > 5.0
    acc_band_mask = (freqs >= 0.1) & (freqs <= 10.0)
    min_peak_dist = int(round(0.3 * fs_hz))
    x_idx = np.arange(samples_per_epoch, dtype=np.float64)
    x_idx_c = x_idx - np.mean(x_idx)
    x_idx_denom = float(np.sum(x_idx_c * x_idx_c))

    # --- 1) ACC basic + spectral ---
    acc_mag_ep = np.full((n_valid, samples_per_epoch), np.nan, dtype=np.float64)
    prev_pitch: float | None = None
    prev_roll: float | None = None

    t0 = time.perf_counter()
    for i in range(n_valid):
        ax, ay, az = ax_ep[i], ay_ep[i], az_ep[i]
        if not (np.all(np.isfinite(ax)) and np.all(np.isfinite(ay)) and np.all(np.isfinite(az))):
            continue
        mag = np.sqrt(ax * ax + ay * ay + az * az) / 64.0  # convert 1/64 g -> g
        acc_mag_ep[i] = mag
        mag_mean = float(np.mean(mag))
        mag_std = float(np.std(mag))
        data["acc_mag_mean"][i] = mag_mean
        data["acc_mag_std"][i] = mag_std
        data["acc_mag_max"][i] = float(np.max(mag))
        data["acc_mag_mad"][i] = float(np.median(np.abs(mag - np.median(mag))))

        enmo = np.maximum(0.0, mag - 1.0)
        data["acc_enmo_mean"][i] = float(np.mean(enmo))
        mag_hp = mag - mag_mean
        # 30s activity count proxy: integrated |mag - 1g| above 0.02g noise floor
        data["acc_activity_count"][i] = float(np.sum(np.abs(mag_hp) > 0.02))
        zc = np.sum((mag_hp[1:] * mag_hp[:-1]) < 0.0)
        data["acc_zero_crossings"][i] = float(zc)
        data["acc_stillness_ratio"][i] = float(np.mean(np.abs(mag_hp) < 0.02))

        mx, my, mz = float(np.mean(ax)), float(np.mean(ay)), float(np.mean(az))
        pitch = math.atan2(-mx, math.sqrt(my * my + mz * mz) + _EPS) * _RAD_TO_DEG
        roll = math.atan2(my, mz + _EPS) * _RAD_TO_DEG
        data["acc_pitch_mean"][i] = pitch
        data["acc_roll_mean"][i] = roll
        if prev_pitch is not None and prev_roll is not None:
            ang_delta = math.sqrt((pitch - prev_pitch) ** 2 + (roll - prev_roll) ** 2)
            data["acc_posture_change_deg15"][i] = 1.0 if ang_delta > 15.0 else 0.0
        else:
            data["acc_posture_change_deg15"][i] = 0.0
        prev_pitch, prev_roll = pitch, roll
        data["acc_motion_sqi_flag"][i] = 1.0 if mag_std <= 0.15 else 0.0
    node_time["acc_basic"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    for i in range(n_valid):
        mag = acc_mag_ep[i]
        if not np.all(np.isfinite(mag)):
            continue
        mag_c = (mag - np.mean(mag)) * hann
        psd = np.abs(np.fft.rfft(mag_c)) ** 2
        psd_b = psd[acc_band_mask]
        f_b = freqs[acc_band_mask]
        p_sum = float(np.sum(psd_b))
        if p_sum > _EPS:
            data["acc_dom_freq_hz"][i] = float(f_b[int(np.argmax(psd_b))])
            p_norm = psd_b / p_sum
            p_norm = p_norm[p_norm > 0]
            data["acc_spectral_entropy"][i] = float(
                -np.sum(p_norm * np.log2(p_norm)) / math.log2(max(2, psd_b.size))
            )
    node_time["acc_spectral"] += time.perf_counter() - t0

    # --- 2) PPG causal SQI, peaks, base 30s stats + per-epoch valid IBI buffer ---
    epoch_ibis: list[np.ndarray] = [np.empty(0, dtype=np.float64) for _ in range(n_valid)]

    t0 = time.perf_counter()
    for i in range(n_valid):
        raw_ep = bvp_raw_ep[i]
        flt_ep = bvp_filt_ep[i]
        if not np.all(np.isfinite(raw_ep)):
            continue
        # Spectral SNR SQI: 0.5-3.5 Hz vs >5 Hz
        psd = np.abs(np.fft.rfft((raw_ep - np.mean(raw_ep)) * hann)) ** 2
        p_sig = float(np.sum(psd[ppg_sig_mask]))
        p_noise = float(np.sum(psd[ppg_noise_mask]))
        snr_db = 10.0 * math.log10((p_sig + _EPS) / (p_noise + _EPS))
        data["ppg_sqi_snr_db"][i] = snr_db

        flt_std = float(np.std(flt_ep))
        if flt_std <= _EPS:
            data["ppg_sqi_pass"][i] = 0.0
            continue

        peaks, _ = find_peaks(
            flt_ep,
            distance=min_peak_dist,
            prominence=0.2 * flt_std,
        )
        sqi_ok = (snr_db >= 0.0) and (peaks.size >= 3)
        data["ppg_sqi_pass"][i] = 1.0 if sqi_ok else 0.0
        if not sqi_ok:
            continue

        # Raw IBI -> strict outlier rejection ([300, 2000] ms and <=35% median jump)
        raw_ibis = np.diff(peaks) * (1000.0 / fs_hz)
        valid_ibis = _filter_ibis_outlier(raw_ibis)
        epoch_ibis[i] = valid_ibis

        if valid_ibis.size >= 1:
            hrs = 60000.0 / valid_ibis
            data["ppg_hr_mean"][i] = float(np.mean(hrs))
            data["ppg_hr_std"][i] = float(np.std(hrs))
            data["ppg_ibi_mean_ms"][i] = float(np.mean(valid_ibis))
            data["ppg_ibi_std_ms"][i] = float(np.std(valid_ibis))
        if valid_ibis.size >= 2:
            diffs = np.diff(valid_ibis)
            data["ppg_rmssd_ms"][i] = float(np.sqrt(np.mean(diffs * diffs)))
            data["ppg_pnn50"][i] = float(np.mean(np.abs(diffs) > 50.0))

        # Perfusion index & pulse amplitude stats
        dc = float(np.mean(np.abs(raw_ep)))
        ac = float(np.ptp(flt_ep))
        if dc > _EPS:
            data["ppg_perfusion_index"][i] = ac / dc
        # Trough-to-peak pulse amplitudes between consecutive peaks
        amps: list[float] = []
        for k in range(peaks.size):
            p = int(peaks[k])
            lo = max(0, p - min_peak_dist)
            trough = float(np.min(flt_ep[lo : p + 1]))
            amps.append(float(flt_ep[p]) - trough)
        if amps:
            amps_arr = np.asarray(amps, dtype=np.float64)
            data["ppg_pulse_amp_mean"][i] = float(np.mean(amps_arr))
            data["ppg_pulse_amp_std"][i] = float(np.std(amps_arr))

        data["ppg_skewness"][i] = float(skew(flt_ep))
        data["ppg_kurtosis"][i] = float(kurtosis(flt_ep))
    node_time["ppg_sqi_peaks"] += time.perf_counter() - t0

    # --- 3) PPG 5-min causal sliding IBI buffer for Welch HRV + SampEn ---
    t0 = time.perf_counter()
    win_5m = 10  # 10 * 30s = 5 min
    for i in range(n_valid):
        lo = max(0, i - win_5m + 1)
        buf_parts = [epoch_ibis[j] for j in range(lo, i + 1) if epoch_ibis[j].size > 0]
        if not buf_parts:
            continue
        ibi_buf = np.concatenate(buf_parts)
        vlf, lf, hf, lf_hf = _welch_hrv_bands(ibi_buf)
        data["ppg_vlf_5m"][i] = vlf
        data["ppg_lf_5m"][i] = lf
        data["ppg_hf_5m"][i] = hf
        data["ppg_lf_hf_5m"][i] = lf_hf
        data["ppg_sampen_5m"][i] = _sample_entropy(ibi_buf, m=2, r_scale=0.2)
    node_time["ppg_hrv_buf5m"] += time.perf_counter() - t0

    # --- 4) EDA base 30s ---
    t0 = time.perf_counter()
    eda_min_dist = int(round(1.0 * fs_hz))
    for i in range(n_valid):
        if not np.all(np.isfinite(eda_raw_ep[i])):
            continue
        ton = eda_tonic_ep[i]
        ph = eda_phasic_ep[i]
        data["eda_scl_mean"][i] = float(np.mean(ton))
        ph_std = float(np.std(ph))
        data["eda_scr_std"][i] = ph_std
        if ph_std > 1e-4:
            scr_peaks, _ = find_peaks(ph, distance=eda_min_dist, prominence=0.01)
            data["eda_scr_peak_count"][i] = float(scr_peaks.size)
        else:
            data["eda_scr_peak_count"][i] = 0.0
        yv = ton
        data["eda_slope"][i] = float(np.sum(x_idx_c * (yv - np.mean(yv))) / x_idx_denom)
    node_time["eda_filter_sos"] += time.perf_counter() - t0

    # --- 5) TEMP base 30s ---
    t0 = time.perf_counter()
    for i in range(n_valid):
        tp = temp_ep[i]
        if not np.all(np.isfinite(tp)):
            continue
        data["temp_mean"][i] = float(np.mean(tp))
        data["temp_std"][i] = float(np.std(tp))
        data["temp_slope"][i] = float(np.sum(x_idx_c * (tp - np.mean(tp))) / x_idx_denom)
    node_time["temp_basic"] += time.perf_counter() - t0

    # --- 6) CROSS: causal ACC-BVP correlation ---
    t0 = time.perf_counter()
    for i in range(n_valid):
        mag = acc_mag_ep[i]
        flt = bvp_filt_ep[i]
        if not (np.all(np.isfinite(mag)) and np.all(np.isfinite(flt)) and np.all(np.isfinite(bvp_raw_ep[i]))):
            continue
        ms = float(np.std(mag))
        bs = float(np.std(flt))
        if ms > _EPS and bs > _EPS:
            data["cross_acc_bvp_corr"][i] = float(np.corrcoef(mag, flt)[0, 1])
    node_time["cross_acc_bvp"] += time.perf_counter() - t0

    # --- 7) Strictly causal multi-scale rolling context ---
    t0 = time.perf_counter()
    for mins, w in ((2, 4), (5, 10), (10, 20), (30, 60)):
        m, s = _causal_rolling_mean_std(data["acc_enmo_mean"], w)
        data[f"acc_enmo_mean_roll{mins}m"] = m
        data[f"acc_enmo_std_roll{mins}m"] = s
        am, asd = _causal_rolling_mean_std(data["acc_activity_count"], w)
        data[f"acc_act_mean_roll{mins}m"] = am
        data[f"acc_act_std_roll{mins}m"] = asd
    # Causal LIDS (10-min, 30-min)
    data["acc_lids_10m"] = 100.0 / (1.0 + np.maximum(0.0, data["acc_act_mean_roll10m"]))
    data["acc_lids_30m"] = 100.0 / (1.0 + np.maximum(0.0, data["acc_act_mean_roll30m"]))
    node_time["acc_context"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    m5, s5 = _causal_rolling_mean_std(data["ppg_hr_mean"], 10)
    m15, s15 = _causal_rolling_mean_std(data["ppg_hr_mean"], 30)
    data["ppg_hr_mean_roll5m"] = m5
    data["ppg_hr_std_roll5m"] = s5
    data["ppg_hr_mean_roll15m"] = m15
    data["ppg_hr_std_roll15m"] = s15
    med30 = _causal_rolling_median(data["ppg_hr_mean"], 60)
    data["ppg_hr_delta_med30m"] = data["ppg_hr_mean"] - med30
    node_time["ppg_context"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    scr5, _ = _causal_rolling_mean_std(data["eda_scr_peak_count"], 10)
    scr15, _ = _causal_rolling_mean_std(data["eda_scr_peak_count"], 30)
    scl5, _ = _causal_rolling_mean_std(data["eda_scl_mean"], 10)
    scl15, _ = _causal_rolling_mean_std(data["eda_scl_mean"], 30)
    data["eda_scr_rate_roll5m"] = scr5
    data["eda_scr_rate_roll15m"] = scr15
    data["eda_scl_drift_5m"] = data["eda_scl_mean"] - scl5
    data["eda_scl_drift_15m"] = data["eda_scl_mean"] - scl15
    node_time["eda_context"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    data["temp_slope_5m"] = _causal_rolling_slope(data["temp_mean"], 10)
    data["temp_slope_15m"] = _causal_rolling_slope(data["temp_mean"], 30)
    data["temp_slope_30m"] = _causal_rolling_slope(data["temp_mean"], 60)
    # Causal delta from first-10-min baseline (expanding up to 20 epochs, then frozen)
    base_end = min(20, n_valid)
    tp_mean = data["temp_mean"]
    temp_base = np.full(n_valid, np.nan, dtype=np.float64)
    running_vals: list[float] = []
    frozen_base = float("nan")
    for i in range(n_valid):
        if i < base_end:
            if math.isfinite(tp_mean[i]):
                running_vals.append(float(tp_mean[i]))
            if running_vals:
                temp_base[i] = float(np.mean(running_vals))
            if i == base_end - 1 and running_vals:
                frozen_base = temp_base[i]
        else:
            temp_base[i] = frozen_base
    data["temp_delta_base10m"] = tp_mean - temp_base
    node_time["temp_context"] += time.perf_counter() - t0

    # --- 8) Causal expanding trailing median/IQR scaling (or whole-night z in ablation) ---
    t0 = time.perf_counter()
    data["acc_enmo_exp_z"] = _causal_expanding_robust_z(
        data["acc_enmo_mean"], non_causal=non_causal_ablation
    )
    data["ppg_hr_exp_z"] = _causal_expanding_robust_z(
        data["ppg_hr_mean"], non_causal=non_causal_ablation
    )
    data["eda_scl_exp_z"] = _causal_expanding_robust_z(
        data["eda_scl_mean"], non_causal=non_causal_ablation
    )
    data["temp_mean_exp_z"] = _causal_expanding_robust_z(
        data["temp_mean"], non_causal=non_causal_ablation
    )
    node_time["causal_scaling"] += time.perf_counter() - t0

    # --- 9) Time & causal schedule block features (B=6 causal 60-min blocks) ---
    t_min = np.arange(n_valid, dtype=np.float64) * (epoch_sec / 60.0)
    data["time_since_start_min"] = t_min
    data["night_block_id"] = np.minimum(5.0, np.floor(t_min / 60.0))

    # Assemble DataFrame with metadata columns first
    meta = {
        "subject_id": [subject_id] * n_valid,
        "epoch_idx": np.arange(n_valid, dtype=np.int32),
        "abs_epoch_idx": np.asarray(valid_abs_idx, dtype=np.int32),
        "stage_raw": valid_stages,
        "stage_4": np.asarray([PRIMARY_4CLASS_MAP[s] for s in valid_stages], dtype=np.int8),
        "stage_3": np.asarray([SECONDARY_3CLASS_MAP[s] for s in valid_stages], dtype=np.int8),
        "stage_5": np.asarray([SECONDARY_5CLASS_MAP[s] for s in valid_stages], dtype=np.int8),
        "is_mixed_epoch": np.asarray(valid_mixed, dtype=bool),
    }
    out_df = pd.DataFrame({**meta, **data})
    return out_df, node_time


def _extract_subject_worker(
    csv_path: str,
    *,
    fs_hz: int,
    epoch_sec: int,
    psg_epoch_offset_samples: int | None,
    expected_valid_epochs: int | None,
    non_causal_ablation: bool,
) -> tuple[pd.DataFrame, dict[str, float]]:
    path = Path(csv_path)
    sid = extract_subject_id(path)
    usecols = ["BVP", "ACC_X", "ACC_Y", "ACC_Z", "EDA", "TEMP", "Sleep_Stage"]
    df = pd.read_csv(path, usecols=usecols)
    return extract_features_from_dataframe(
        df,
        subject_id=sid,
        fs_hz=fs_hz,
        epoch_sec=epoch_sec,
        psg_epoch_offset_samples=psg_epoch_offset_samples,
        non_causal_ablation=non_causal_ablation,
        expected_valid_epochs=expected_valid_epochs,
    )


def run_extract_dreamt(
    *,
    dreamt_dir: Path | str,
    output_dir: Path | str,
    data_dir: Path | str,
    scratch_dir: Path | str,
    cfg: dict[str, Any],
    inventory_csv: Path | str | None = None,
    max_workers: int | None = None,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    non_causal_ablation: bool = False,
) -> dict[str, Any]:
    """Run parallel phase-aligned DREAMT feature extraction and save Parquet atomically."""
    t_start = time.perf_counter()
    fs_hz = int(cfg.get("fs_hz", 64))
    epoch_sec = int(cfg.get("epoch_sec", 30))
    workers = cap_workers(max_workers if max_workers is not None else cfg.get("max_workers", 16))

    _, csv_files = discover_dreamt_files(dreamt_dir)
    if limit_subjects is not None:
        if limit_subjects <= 0:
            raise ValueError(f"limit_subjects must be > 0, got {limit_subjects}")
        csv_files = csv_files[:limit_subjects]

    # Load Phase 1 inventory for exact phase offset & epoch count assertions.
    inv_path = Path(inventory_csv) if inventory_csv is not None else None
    inv_map: dict[str, tuple[int, int]] = {}
    if inv_path is not None and inv_path.is_file():
        inv_df = pd.read_csv(inv_path)
        for _, row in inv_df.iterrows():
            sid = str(row["subject_id"]).strip().upper()
            inv_map[sid] = (
                int(row["psg_epoch_offset_samples"]),
                int(row["n_valid_epochs"]),
            )
    elif inv_path is not None:
        LOGGER.warning("Inventory CSV not found at %s; computing offsets directly.", inv_path)

    mode_label = "noncausal" if non_causal_ablation else "causal"
    LOGGER.info(
        "Extracting %s features for %d DREAMT subjects (workers=%d, smoke_test=%s, inv_loaded=%d)",
        mode_label,
        len(csv_files),
        workers,
        smoke_test,
        len(inv_map),
    )

    tasks = []
    for p in csv_files:
        sid = extract_subject_id(p)
        offset, exp_valid = inv_map.get(sid, (None, None))
        tasks.append((str(p), offset, exp_valid))

    if len(tasks) <= 2 or workers == 1:
        results = [
            _extract_subject_worker(
                p,
                fs_hz=fs_hz,
                epoch_sec=epoch_sec,
                psg_epoch_offset_samples=off,
                expected_valid_epochs=exp_v,
                non_causal_ablation=non_causal_ablation,
            )
            for p, off, exp_v in tasks
        ]
    else:
        results = Parallel(n_jobs=min(workers, len(tasks)))(
            delayed(_extract_subject_worker)(
                p,
                fs_hz=fs_hz,
                epoch_sec=epoch_sec,
                psg_epoch_offset_samples=off,
                expected_valid_epochs=exp_v,
                non_causal_ablation=non_causal_ablation,
            )
            for p, off, exp_v in tasks
        )

    dfs = [r[0] for r in results]
    full_df = pd.concat(dfs, ignore_index=True)

    # Aggregate DSP node timings
    total_node_sec: dict[str, float] = {k: 0.0 for k in DSP_NODES}
    for _, nt in results:
        for k, v in nt.items():
            total_node_sec[k] = total_node_sec.get(k, 0.0) + float(v)

    n_epochs = int(len(full_df))
    n_subjects = int(full_df["subject_id"].nunique())

    # Exact cohort alignment assertion on full 100-subject run with inventory
    if not smoke_test and limit_subjects is None and len(inv_map) == int(cfg.get("expected_subjects", 100)):
        expected_total = sum(v[1] for v in inv_map.values())
        if n_epochs != expected_total:
            raise AssertionError(
                f"Total extracted valid epochs {n_epochs} != inventory total {expected_total}"
            )

    # Save Parquet atomically via SCRATCH_DIR -> DATA_DIR
    feat_filename = (
        "dreamt_noncausal_features.parquet"
        if non_causal_ablation
        else "dreamt_causal_features.parquet"
    )
    parquet_path = Path(data_dir) / "features" / feat_filename
    atomic_save_parquet(full_df, parquet_path, scratch_dir, index=False)

    # Timing & summary JSONs -> OUTPUT_DIR/features/
    runtime_sec = round(time.perf_counter() - t_start, 3)
    ms_per_epoch = {
        k: round(1000.0 * v / max(1, n_epochs), 5) for k, v in total_node_sec.items()
    }
    timing_name = (
        "extraction_noncausal_timing.json"
        if non_causal_ablation
        else "extraction_timing.json"
    )
    timing_payload = {
        "mode": mode_label,
        "smoke_test": smoke_test,
        "n_subjects": n_subjects,
        "n_valid_epochs": n_epochs,
        "wall_runtime_sec": runtime_sec,
        "workers": min(workers, len(tasks)),
        "node_total_cpu_sec": {k: round(v, 4) for k, v in total_node_sec.items()},
        "node_ms_per_epoch": ms_per_epoch,
    }
    timing_path = Path(output_dir) / "features" / timing_name
    atomic_save_json(timing_payload, timing_path, scratch_dir)

    feat_cols = all_feature_names(include_time=True)
    stage_counts = {
        k: int(v) for k, v in full_df["stage_raw"].value_counts().sort_index().items()
    }
    key_nan_pct = {
        col: round(100.0 * float(full_df[col].isna().mean()), 3)
        for col in (
            "ppg_sqi_pass",
            "ppg_hr_mean",
            "ppg_rmssd_ms",
            "ppg_vlf_5m",
            "ppg_lf_hf_5m",
            "ppg_sampen_5m",
            "acc_enmo_mean",
            "eda_scl_mean",
            "temp_mean",
            "cross_acc_bvp_corr",
        )
        if col in full_df.columns
    }
    summary = {
        "mode": mode_label,
        "smoke_test": smoke_test,
        "n_subjects": n_subjects,
        "n_valid_epochs": n_epochs,
        "n_features": len(feat_cols),
        "n_mixed_epochs": int(full_df["is_mixed_epoch"].sum()),
        "native_stage_totals": stage_counts,
        "ppg_sqi_pass_pct": round(100.0 * float(full_df["ppg_sqi_pass"].mean()), 3),
        "key_nan_pct": key_nan_pct,
        "runtime_sec": runtime_sec,
        "parquet_path": str(parquet_path),
        "timing_json": str(timing_path),
    }
    summary_name = (
        "extraction_noncausal_summary.json"
        if non_causal_ablation
        else "extraction_summary.json"
    )
    summary_path = Path(output_dir) / "features" / summary_name
    atomic_save_json(summary, summary_path, scratch_dir)
    summary["summary_json"] = str(summary_path)
    return summary
