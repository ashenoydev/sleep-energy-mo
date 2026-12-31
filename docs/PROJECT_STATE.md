# SleepEnergyMO — Project State (Single Source of Truth)

## Current Release & Governance
- **Frozen Baseline**: **`v1.0.0`** (Part 1: DREAMT v2.2.0 Core; preserves legacy git tags `phase0`–`phase6`, snapshot `OUTPUT_DIR/releases/v1.0.0/`).
- **Active Workstream**: Ready for `v1.x` RFC refinements or `v2.0.0` MESA external validation (see `docs/ROADMAP.md`, `docs/rfcs/`).
- **Env / Cohort**: `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), DREAMT v2.2.0 `100` subj / `80,189` ep / `77` causal feat (`mixed_epochs 12,816->233`; offset discontinuity `S027, S048, S077`; split SHA256 `6b0000a3...`).

## `v1.0.0` Frozen Metrics (DREAMT `N=100`, `80,189` Identical Epochs)
*Energy stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; PPK2=`PENDING`).*
- **`Full-77` (LightGBM+HMM, `0s`, `81.90 mJ/ep`)**: PE κ₄=`0.3181` (TST=`46.34m`, ECE=`0.0462`) | HMM pooled κ₄=`0.3187`, subj=`0.2985±0.1565`, MF1=`0.4426`, TST=`45.07m`.
- **MOFS & Energy DAG**: Additive vs. DAG τ=`0.76853` (`28/45` dom.); ±50% MC flip `0.58%` (`nsga2`) / `2.01%` (`moead`); `random`=`8,239` 1-seed vs `25,920` 3-seed evals.
  - Stability (`raw / mod / DSP` Jaccard | per-seed HV): `nsga2` `0.225/0.876/0.696 | 0.3127`; `moead` `0.270/1.000/0.830 | 0.3138`; `random` `—/0.683/0.599 | 0.3059`.
- **Causal 3-Tier Cascade (`15/15` `temp_scaling`, `E_warmup=38.70 mJ`, `soa_int16=532,736 B` Fl / `0 B` static SRAM, nRF52840 `67.7%` PASS, Apollo4 `25.4%` PASS, `dK=0.0`)**:
  - `static_tier0` (`0.37 mJ/ep`): HMM κ₄=`0.2787` | `static_tier1` (`2.05 mJ/ep`): HMM κ₄=`0.2758` | **`static_tier2`** (`80.29 mJ/ep`): HMM κ₄=`0.3376`, subj=`0.3136±0.1558`, MF1=`0.4492`, TST=`45.63m`.
  - **`A10c B=6`** (`51.69 mJ/ep`, `36.9%` sav, `63.3%` T2, `1.81` wu/nt, `3.39%` buf): HMM κ₄=`0.3189`, subj=`0.2834±0.1500`*, MF1=`0.4402`, TST=`46.25m`.
  - **`A11b`** (`55.37 mJ/ep`, `32.4%` sav, `67.4%` T2, `12.36` wu/nt, `21.43%` buf): HMM κ₄=`0.3157`, subj=`0.2922±0.1433`, MF1=`0.4299`, TST=`44.44m`.
  - CVaR-10%: 20% PPG drop `T2=-0.0412`, `A10c=-0.0257`, `A11b=-0.0233` | 20% motion+drift `T2=-0.0423`, `A10c=-0.0338`, `A11b=-0.0575`.
- **Deep Learning Baselines**:
  - Local (`RTX 4070 SUPER`, `177.2 MB`, `141.4s`): `Causal1DTCN` (`0s`, `82.01 mJ/ep`) κ₄=`0.2715`/subj `0.2537`, MF1=`0.3905`, TST=`55.73m`, ECE=`0.0449` | `CNNBiGRU` (night, `82.00 mJ/ep`, nRF SRAM FAIL `140.1%`) κ₄=`0.3106`/subj `0.2911`, MF1=`0.4217`, TST=`55.08m`, ECE=`0.0378`.
  - DGX (`NVIDIA A100-SXM4-40GB`, `29,871 MB`, `52m10s`, `bf16`): `SleepPPGNet_BVP` (`0s`, `94.29 mJ/ep`, `1,682 ms` >500ms) κ₄=`0.2704`/subj `0.2433`, MF1=`0.3277`, ECE=`0.0314` | `SleepPPGNet_BVP_ACC` (`0s`, `94.70 mJ/ep`, `1,712 ms` >500ms) κ₄=`0.3100`/subj `0.2722`, MF1=`0.3427`, TST=`45.14m`, ECE=`0.0256` | `STFT_UNet_BVP_ACC` (night, `82.34 mJ/ep`, nRF FAIL `118.7/1484%`, Apollo4 FAIL `375%`) κ₄=`0.3241`/subj `0.3117`, MF1=`0.3458`, ECE=`0.0161`.

## `v1.0.0` Statistical Suite (`OUTPUT_DIR/stats/`, `n_boot=5,000`, `5.38s`)
- **Primary NI (`δ=-0.02` subj κ₄) & TST TOST (`±5.0m`)**:
  - `A11b` vs `Full-77`: med=`-0.00342` CI`[-0.02158,+0.01545]`, `p_NI=0.0236` (FAIL) | TST `-2.0m`, `p_TOST=0.0296` (PASS).
  - `A11b` vs `static_tier2`: med=`-0.01856` CI`[-0.03143,-0.00613]`, `p_NI=0.5192` (FAIL) | TST `-0.75m`, `p_TOST=0.0035` (PASS).
  - `A10c` vs `Full-77`: med=`-0.02340`, `p_NI=0.3127` (FAIL) | TST `-0.5m`, `p_TOST=0.0076` (PASS).
  - `A10c` vs `static_tier2`: med=`-0.02346`, `p_NI=0.8520` (FAIL) | TST `+0.25m`, `p_TOST=6.45e-7` (PASS).
- **H2H `A11b` vs `A10c` (subj `N=100`)**: κ₄ med=`+0.01707` (mean `+0.00879`, CI`[-0.00249,+0.01953]`, `p=0.1458`, `r_rb=+0.168`).
- **Paired `N=100` Holm-Wilcoxon vs DGX DL**: `static_tier2` vs `SleepPPGNet_BVP_ACC` med=`+0.0317`, `p_holm=0.0105`, `r_rb=+0.347` (**sig win**); vs `STFT_UNet` `p_holm=0.9863`. `A11b` ties both (`0.4334`/`0.2363`). `A10c` ties SleepPPGNet (`0.6993`), borderline vs STFT (`-0.0348`, `p_holm=0.0591`).
- **Friedman Omnibus**: κ₄ χ²=`93.20` (`p=1.24e-15`, CD=`1.5098`), MF1 `p=9.51e-32`, TST `p=1.43e-5`, SE `p=1.49e-5`.
- **Sensitivity `N=97` vs `N=100`**: Δκ₄ `+0.00025` (Full-77) to `+0.00454` (`STFT_UNet`).
- **OSA AHI vs `A11b` PPG Duty**: Spearman `r=-0.2260`, `p=0.0238` (Kruskal `p=0.3585`).
- **Deliverables**: `8/8` PNG/PDF figs (visually audited + assertions), `8/8` `.tex` tables (`nan=0, none=0, empty=0`), `journal` track ready.

## `v2.0.0` MESA Readiness
- **Status**: `PENDING` — MESA actigraphy ready; PSG downloading under `MESA_DIR`. CLI stages `mesa_audit`, `mesa_extract`, `mesa_eval` are scaffolded in `main.py`.

## Open TODOs
- Export `a11d` column in `per_subject_cascade_summary.csv` for paired `N=100` Prop-2 test (`v1.x` RFC candidate).
- Verify primary citations/DOIs for Table 5 & `docs/related_work.md` (`DREAMT`, `SleepPPG-Net`, `STFT-UNet`, `Static MOFS`).
- Benchtop Nordic PPK2 power traces (`scripts/import_ppk2.py`) — `PENDING` (`v2.x`).
- *Note: `A10c` subj κ₄=`0.2834` from `per_subject_cascade_summary.csv` vs. `0.2979` in `cascade_summary.json`.*
