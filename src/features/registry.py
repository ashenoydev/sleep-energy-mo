"""Feature registry for SleepEnergyMO strictly causal multi-scale extraction.

Declares metadata for every feature across ACC, PPG, EDA, TEMP, CROSS, and TIME:
- feature_name
- sensor_group
- shared_dsp_nodes
- window_epochs
- ram_bytes_est (ASSUMPTION: Cortex-M4/M33 float32 state estimates)
- mcu_cycles_est (ASSUMPTION: unbenchmarked software cycle estimates)
- cost_source ("ASSUMPTION" or datasheet citation)
- is_time_feature (bool, for WITH vs. WITHOUT time feature ablation)

Collinear duplicates intentionally excluded from Stage-1:
- ppg_sd1: exact duplicate of ppg_rmssd_ms (|r| = 1.000, SD1 = RMSSD / sqrt(2)).
- ppg_sd2: excluded if |r| > 0.95 with ppg_ibi_std_ms.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SensorGroup = Literal["ACC", "PPG", "EDA", "TEMP", "CROSS", "TIME"]

DROPPED_COLLINEAR_FEATURES: dict[str, str] = {
    "ppg_sd1": "Exact collinear duplicate of ppg_rmssd_ms (|r|=1.000; SD1 = RMSSD / sqrt(2)).",
    "ppg_sd2": "Excluded to avoid high collinearity with ppg_ibi_std_ms (|r| > 0.95).",
}

# Shared DSP node tags used for extraction timing and later energy modeling.
DSP_NODES: tuple[str, ...] = (
    "acc_basic",
    "acc_spectral",
    "acc_context",
    "ppg_filter_sos",
    "ppg_sqi_peaks",
    "ppg_hrv_buf5m",
    "ppg_context",
    "eda_filter_sos",
    "eda_context",
    "temp_basic",
    "temp_context",
    "cross_acc_bvp",
    "causal_scaling",
)


@dataclass(frozen=True)
class FeatureSpec:
    feature_name: str
    sensor_group: SensorGroup
    shared_dsp_nodes: tuple[str, ...]
    window_epochs: int
    ram_bytes_est: int
    mcu_cycles_est: int
    cost_source: str = "ASSUMPTION"
    is_time_feature: bool = False


def _f(
    name: str,
    group: SensorGroup,
    nodes: tuple[str, ...],
    window_epochs: int,
    ram_bytes: int,
    cycles: int,
    *,
    is_time: bool = False,
) -> FeatureSpec:
    return FeatureSpec(
        feature_name=name,
        sensor_group=group,
        shared_dsp_nodes=nodes,
        window_epochs=window_epochs,
        ram_bytes_est=ram_bytes,
        mcu_cycles_est=cycles,
        cost_source="ASSUMPTION",
        is_time_feature=is_time,
    )


FEATURE_REGISTRY: tuple[FeatureSpec, ...] = (
    # --- ACC base 30s (1/64 g) ---
    _f("acc_mag_mean", "ACC", ("acc_basic",), 1, 16, 4000),
    _f("acc_mag_std", "ACC", ("acc_basic",), 1, 16, 5000),
    _f("acc_mag_max", "ACC", ("acc_basic",), 1, 8, 2500),
    _f("acc_mag_mad", "ACC", ("acc_basic",), 1, 24, 18000),
    _f("acc_enmo_mean", "ACC", ("acc_basic",), 1, 16, 4500),
    _f("acc_activity_count", "ACC", ("acc_basic",), 1, 16, 6000),
    _f("acc_zero_crossings", "ACC", ("acc_basic",), 1, 12, 3500),
    _f("acc_stillness_ratio", "ACC", ("acc_basic",), 1, 12, 3000),
    _f("acc_pitch_mean", "ACC", ("acc_basic",), 1, 16, 6500),
    _f("acc_roll_mean", "ACC", ("acc_basic",), 1, 16, 6500),
    _f("acc_posture_change_deg15", "ACC", ("acc_basic",), 2, 16, 1500),
    _f("acc_dom_freq_hz", "ACC", ("acc_basic", "acc_spectral"), 1, 4096, 45000),
    _f("acc_spectral_entropy", "ACC", ("acc_basic", "acc_spectral"), 1, 4096, 52000),
    _f("acc_motion_sqi_flag", "ACC", ("acc_basic",), 1, 8, 1200),
    # --- ACC multi-scale causal rolling context ---
    _f("acc_enmo_mean_roll2m", "ACC", ("acc_basic", "acc_context"), 4, 32, 300),
    _f("acc_enmo_std_roll2m", "ACC", ("acc_basic", "acc_context"), 4, 32, 600),
    _f("acc_enmo_mean_roll5m", "ACC", ("acc_basic", "acc_context"), 10, 64, 500),
    _f("acc_enmo_std_roll5m", "ACC", ("acc_basic", "acc_context"), 10, 64, 900),
    _f("acc_enmo_mean_roll10m", "ACC", ("acc_basic", "acc_context"), 20, 96, 700),
    _f("acc_enmo_std_roll10m", "ACC", ("acc_basic", "acc_context"), 20, 96, 1300),
    _f("acc_enmo_mean_roll30m", "ACC", ("acc_basic", "acc_context"), 60, 256, 1200),
    _f("acc_enmo_std_roll30m", "ACC", ("acc_basic", "acc_context"), 60, 256, 2200),
    _f("acc_act_mean_roll2m", "ACC", ("acc_basic", "acc_context"), 4, 32, 300),
    _f("acc_act_std_roll2m", "ACC", ("acc_basic", "acc_context"), 4, 32, 600),
    _f("acc_act_mean_roll5m", "ACC", ("acc_basic", "acc_context"), 10, 64, 500),
    _f("acc_act_std_roll5m", "ACC", ("acc_basic", "acc_context"), 10, 64, 900),
    _f("acc_act_mean_roll10m", "ACC", ("acc_basic", "acc_context"), 20, 96, 700),
    _f("acc_act_std_roll10m", "ACC", ("acc_basic", "acc_context"), 20, 96, 1300),
    _f("acc_act_mean_roll30m", "ACC", ("acc_basic", "acc_context"), 60, 256, 1200),
    _f("acc_act_std_roll30m", "ACC", ("acc_basic", "acc_context"), 60, 256, 2200),
    _f("acc_lids_10m", "ACC", ("acc_basic", "acc_context"), 20, 96, 1000),
    _f("acc_lids_30m", "ACC", ("acc_basic", "acc_context"), 60, 256, 1800),
    _f("acc_enmo_exp_z", "ACC", ("acc_basic", "causal_scaling"), 1, 512, 2000),
    # --- PPG base 30s ---
    _f("ppg_sqi_snr_db", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 4096, 65000),
    _f("ppg_sqi_pass", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 16, 1000),
    _f("ppg_hr_mean", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 128, 12000),
    _f("ppg_hr_std", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 128, 12500),
    _f("ppg_ibi_mean_ms", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 128, 4000),
    _f("ppg_ibi_std_ms", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 128, 5000),
    _f("ppg_rmssd_ms", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 128, 6000),
    _f("ppg_pnn50", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 128, 4500),
    _f("ppg_perfusion_index", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 32, 3500),
    _f("ppg_pulse_amp_mean", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 64, 3000),
    _f("ppg_pulse_amp_std", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 64, 3500),
    _f("ppg_skewness", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 32, 8500),
    _f("ppg_kurtosis", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks"), 1, 32, 9500),
    # --- PPG multi-scale causal rolling context (5-min sliding IBI buffer) ---
    _f("ppg_vlf_5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_hrv_buf5m"), 10, 4096, 85000),
    _f("ppg_lf_5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_hrv_buf5m"), 10, 4096, 85000),
    _f("ppg_hf_5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_hrv_buf5m"), 10, 4096, 85000),
    _f("ppg_lf_hf_5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_hrv_buf5m"), 10, 64, 800),
    _f("ppg_sampen_5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_hrv_buf5m"), 10, 4096, 120000),
    _f("ppg_hr_mean_roll5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_context"), 10, 64, 500),
    _f("ppg_hr_std_roll5m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_context"), 10, 64, 900),
    _f("ppg_hr_mean_roll15m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_context"), 30, 128, 800),
    _f("ppg_hr_std_roll15m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_context"), 30, 128, 1500),
    _f("ppg_hr_delta_med30m", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "ppg_context"), 60, 256, 3500),
    _f("ppg_hr_exp_z", "PPG", ("ppg_filter_sos", "ppg_sqi_peaks", "causal_scaling"), 1, 512, 2000),
    # --- EDA base 30s ---
    _f("eda_scl_mean", "EDA", ("eda_filter_sos",), 1, 128, 12000),
    _f("eda_scr_std", "EDA", ("eda_filter_sos",), 1, 128, 14000),
    _f("eda_scr_peak_count", "EDA", ("eda_filter_sos",), 1, 128, 16000),
    _f("eda_slope", "EDA", ("eda_filter_sos",), 1, 32, 4500),
    # --- EDA multi-scale causal rolling context ---
    _f("eda_scr_rate_roll5m", "EDA", ("eda_filter_sos", "eda_context"), 10, 64, 500),
    _f("eda_scr_rate_roll15m", "EDA", ("eda_filter_sos", "eda_context"), 30, 128, 800),
    _f("eda_scl_drift_5m", "EDA", ("eda_filter_sos", "eda_context"), 10, 64, 500),
    _f("eda_scl_drift_15m", "EDA", ("eda_filter_sos", "eda_context"), 30, 128, 800),
    _f("eda_scl_exp_z", "EDA", ("eda_filter_sos", "causal_scaling"), 1, 512, 2000),
    # --- TEMP base 30s ---
    _f("temp_mean", "TEMP", ("temp_basic",), 1, 16, 2000),
    _f("temp_std", "TEMP", ("temp_basic",), 1, 16, 2500),
    _f("temp_slope", "TEMP", ("temp_basic",), 1, 32, 3500),
    # --- TEMP multi-scale causal rolling context ---
    _f("temp_slope_5m", "TEMP", ("temp_basic", "temp_context"), 10, 64, 1500),
    _f("temp_slope_15m", "TEMP", ("temp_basic", "temp_context"), 30, 128, 2500),
    _f("temp_slope_30m", "TEMP", ("temp_basic", "temp_context"), 60, 256, 4000),
    _f("temp_delta_base10m", "TEMP", ("temp_basic", "temp_context"), 20, 96, 600),
    _f("temp_mean_exp_z", "TEMP", ("temp_basic", "causal_scaling"), 1, 512, 2000),
    # --- CROSS ---
    _f("cross_acc_bvp_corr", "CROSS", ("acc_basic", "ppg_filter_sos", "cross_acc_bvp"), 1, 64, 12000),
    # --- TIME / SCHEDULE ---
    _f("time_since_start_min", "TIME", (), 1, 8, 50, is_time=True),
    _f("night_block_id", "TIME", (), 1, 8, 50, is_time=True),
)

METADATA_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "epoch_idx",
    "abs_epoch_idx",
    "stage_raw",
    "stage_4",
    "stage_3",
    "stage_5",
    "is_mixed_epoch",
)


def all_feature_names(*, include_time: bool = True) -> list[str]:
    """Return ordered list of registered feature names."""
    return [
        f.feature_name
        for f in FEATURE_REGISTRY
        if include_time or not f.is_time_feature
    ]


def features_by_groups(
    groups: tuple[SensorGroup, ...] | set[SensorGroup] | list[SensorGroup],
    *,
    include_time: bool = True,
) -> list[str]:
    """Return feature names matching specified sensor groups."""
    allowed = set(groups)
    return [
        f.feature_name
        for f in FEATURE_REGISTRY
        if f.sensor_group in allowed and (include_time or not f.is_time_feature)
    ]


def get_feature_spec_map() -> dict[str, FeatureSpec]:
    """Map feature_name -> FeatureSpec."""
    return {f.feature_name: f for f in FEATURE_REGISTRY}
