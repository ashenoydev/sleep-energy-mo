# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 3A (`energy` — Shared-Cost Energy DAG, MCU Constraints, Sensitivity & Theory)** — COMPLETE (2026-12-29, pending commit)
- Prior: **Phase 2 (`features`, 100 subj / 80,189 ep / 77 causal)** | **Phase 1 (`verify_data`, `6b0000a3...`)** | **Phase 0 (`phase0`)**

## Verified Environment & Phase 1–2 Anchor
- **Venv**: `CODE_DIR/.venv/bin/activate` (`Python 3.14.4`, `CUDA: True`, `RTX 4070 SUPER`, VRAM frac `0.85`, `MAX_WORKERS=16`)
- **Phase 1–2 Anchor**: `100` subj, `80,189` valid epochs (`W=20,144, N1=8,836, N2=40,092, N3=2,704, R=8,413`, `232` mixed), `77` causal features (`dreamt_causal_features.parquet`, `39.76 MB`, `65.425 s`), `5×3` `StratifiedGroupKFold` (`dreamt_cv_splits.json` SHA256 `6b0000a3...`)

## Verified Phase 2 Baselines (5×3 Nested CV, 80,189 Epochs)
| Scheme | Model | Pool κ / MF1 | Subj κ±SD / MF1 | TST MAE | `f2` | Brier / ECE |
|---|---|---:|---:|---:|---:|---:|
| **4-class** | `A4_lgbm_balanced` | `0.3363 / 0.4755` | `0.3111±0.148 / 0.3998` | `47.62 m` | `1.0071` | `0.5011 / 0.0458` |
| **4-class** | `A4_lgbm_natural_cal` | `0.3181 / 0.3990` | `0.3013±0.150 / 0.3619` | **`46.34 m`** | **`0.9643`** | **`0.4589 / 0.0462`** |
| **4-class** | `A3_nonoptical` | `0.2717 / 0.3493` | `0.2479±0.159 / 0.3231` | `50.87 m` | `1.0620` | `0.4972 / 0.0801` |
| **3-class** | `A4_lgbm_balanced` | `0.3668 / 0.5660` | `0.3442±0.153 / 0.5204` | `47.67 m` | `1.0548` | `0.4511 / 0.0340` |
| **3-class** | `A4_lgbm_natural_cal` | `0.3547 / 0.5220` | `0.3373±0.162 / 0.4912` | **`47.14 m`** | **`1.0141`** | **`0.4063 / 0.0367`** |
| **3-class** | `A3_nonoptical` | `0.3002 / 0.4523` | `0.2706±0.166 / 0.4333` | `50.76 m` | `1.1295` | `0.4454 / 0.0638` |
| **5-class** | `A4_lgbm_natural_cal` | `0.2982 / 0.3268` | `0.2794±0.136 / 0.2929` | **`45.50 m`** | **`0.9528`** | `0.5605 / 0.0449` |

- **Causal HMM_fwd (0s, inner-tuned `prior_power`)**: 4c cal κ `0.3187`, MF1 `0.4426`, TST `45.07 m`, `f2=0.9711`; 3c cal κ `0.3533`, MF1 `0.5582`, TST `45.98 m`, `f2=1.0022`.
- **Sanity (real / shuf / `+10ep` / `+120ep` κ)**: 4c `0.3199/-0.0000/0.3202/0.0962` | 3c `0.3569/-0.0000/0.3496/0.1136`.

## Verified Phase 3A Energy DAG (`energy`, `0.285 s`, `77` feat, `13` DSP nodes)
> Stamp: **`ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`** | All datasheet constants = **`ASSUMPTION`** | Board power = **`PENDING`**.
> Battery baseline: `150 mAh / 3.7 V = 555 mWh = 1,998 J` (`960` epochs / 8-hr night, default PPG LED = `1.5 mW`, nRF52840 primary).

| Mask | `k` | `mJ/ep` | `J/night` | Nights | `f3` | 5-Comp Shares (`opt / low / dsp / marg / clf / idle`) | MCU (`nRF/Ap4`) |
|---|---:|---:|---:|---:|---:|---|---|
| `acc_only` | 33 | `0.3909` | `0.3752` | `5324.7` | `0.00477` | `0.0 / 27.6 / 8.3 / 2.5 / 0.14 / 61.4%` | `PASS / PASS` |
| `non_optical` | 52 | `4.3747` | `4.1997` | `475.8` | `0.05341` | `0.0 / 93.2 / 1.0 / 0.31 / 0.01 / 5.5%` | `PASS / PASS` |
| `full_set` | 77 | `81.9017` | `78.6256` | `25.4` | `1.00000` | `94.5 / 5.0 / 0.17 / 0.05 / <0.01 / 0.29%` | `PASS / PASS` |

- **Optical cliff (`full_set − non_optical`)**: **`+77.5271 mJ/ep`** (`+0.94659` in `f3`; `18.72×` vs `non_optical`, `199.3×` `ACC+PPG/ACC` at `1.5 mW`).
- **LED sweep (`[0.1, 0.5, 1.5, 3.0, 5.0] mW`)**: `ACC+PPG/ACC` cliff = `91.9× / 122.6× / 199.3× / 314.5× / 468.0×`.
- **Additive vs. DAG (`192` masks, proxy utility)**: Kendall-τ = `0.76853` (`1 − τ = 0.23147` disagreement, `p=1.98e-56`), **`28/45` (`62.22%`)** additive-optimal masks dominated under DAG.
- **MC ±50% Sensitivity (`500` draws)**: `mean_tau=1.0000`, `p5_tau=1.0000`, **exact rank survival = `100.0%`**.

## Deviations & Tests
- Phase 2: `n_mixed_epochs=232` (1 interior `Missing` excluded); HMM `prior_power` inner-tuned.
- Unit tests: `pytest tests/test_causality.py` → `3 passed`; `pytest tests/test_energy_dag.py` → `7 passed in 0.15s`.

## Key Artifacts
- **Phase 3A Code/Docs**: `src/utils/progress.py`, `src/energy/{dag,mcu_constraints,sensitivity}.py`, `configs/{energy.yaml,mcu_profiles/{nrf52840,apollo4}.yaml}`, `docs/{energy_model,theory_propositions}.md`, `tests/test_energy_dag.py`
- **Phase 3A Outputs (`OUTPUT_DIR/energy/`)**: `energy_summary.json`, `energy_anatomy_canonical.csv`, `led_power_sweep.csv`, `mc_sensitivity_pareto_survival.csv`
- **Phase 2 Caches (`DATA_DIR/features/`)**: `dreamt_causal_features.parquet` (`39.76 MB`), `dreamt_noncausal_features.parquet` (`39.64 MB`)
- **Phase 2 Summaries (`OUTPUT_DIR/`)**: `features/extraction_{timing,summary}.json`, `baselines/{baseline_summary,sanity_checks,oof_predictions}_*.*`
