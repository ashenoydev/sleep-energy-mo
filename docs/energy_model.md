# SleepEnergyMO — Hierarchical Shared-Cost Energy Model

> **Status Stamp**: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`  
> **Hardware Board Power**: `PENDING`  
> **Constants Provenance**: All datasheet constants not yet verified against local PDF page numbers remain explicitly tagged `ASSUMPTION` in `configs/energy.yaml` and `configs/mcu_profiles/*.yaml`.

## 1. Per-Epoch Shared-Cost Energy Equation

For a binary feature selection mask $x \in \{0,1\}^{77}$ over the 77 strictly causal features in `src/features/registry.py`, let:

- $z_s(x) = \mathbf{1}\!\left[\exists j : x_j = 1 \land s \in \mathcal{S}(j)\right]$ indicate whether sensor front-end $s \in \{\text{ACC}, \text{PPG}, \text{EDA}, \text{TEMP}\}$ is active.
  - `ACC`, `PPG`, `EDA`, `TEMP` features activate their respective front-end.
  - `CROSS` (`cross_acc_bvp_corr`) activates both `ACC` and `PPG`.
  - `TIME` (`time_since_start_min`, `night_block_id`) activates no sensor front-end.
- $z_p(x) = \mathbf{1}\!\left[\exists j : x_j = 1 \land p \in \mathcal{P}(j)\right]$ indicate whether shared DSP node $p$ (from the 13 `DSP_NODES` in `src/features/registry.py`) is executed once for the epoch.

The per-30-second-epoch energy (in mJ) is:

$$E(x) = \sum_{s \in \{\text{ACC, PPG, EDA, TEMP}\}} z_s(x) V_s I_s T_{\text{on}, s} + z_{\text{PPG}}(x) P_{\text{LED}} T_{\text{on, PPG}} + \sum_{p=1}^{13} z_p(x) N_p \varepsilon_{\text{op}} + \sum_{j=1}^{77} x_j N_j \varepsilon_{\text{op}} + \mathbf{1}[\|x\|_1 > 0]\, N_{\text{trees}} D_{\text{mean}} \varepsilon_{\text{cmp}} + E_{\text{idle}}$$

with $E(0) = E_{\text{idle}}$ exactly (zero double-counting of any sensor or shared DSP node).

## 2. Explicit 5-Component Energy Anatomy

Every mask/model evaluation exposes:

1. `optical_ppg_led_afe_mj` — PPG AFE (`V*I*T_on`) + explicit LED drive power (`P_LED * T_on`), swept over `[0.1, 0.5, 1.5, 3.0, 5.0] mW`
2. `low_power_sensors_mj` — `ACC + EDA + TEMP` front-end active energy
3. `shared_dsp_mj` — sum over active unique DSP nodes `z_p(x) * N_p * eps_op`
4. `marginal_features_mj` — sum over active features `x_j * N_j * eps_op`
5. `classifier_inference_mj` — `1[||x||_1 > 0] * N_trees * D_mean * eps_cmp`

plus `idle_mj` (`MCU sleep + passive rail leakage`). The exact identity holds:

$$\text{total\_mj\_per\_epoch} = \sum_{k=1}^{5} \text{component}_k + \text{idle\_mj}$$

## 3. Normalized Energy & Projected 150 mAh Battery Life

- **Normalized Relative Energy**: $f_3(x) = E(x) / E(\mathbf{1})$
- **8-Hour Night Energy** ($960$ epochs/night): $E_{\text{night}}(x) = 960 \times E(x) / 1000\text{ (J/night)}$
- **Projected Battery Life** (`ASSUMPTION`: 150 mAh / 3.7 V = 555 mWh = 1,998 J LiPo cell):

$$\text{Nights}(x) = \frac{1{,}998\text{ J}}{E_{\text{night}}(x)}$$

All outputs carry the stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`.

## 4. Sensor & MCU Profiles (`ASSUMPTION`)

| Sensor | Representative Part | Supply / Rate | Active AFE | Notes |
|---|---|---|---|---|
| `ACC` | ADXL362-class | 2.0 V, 64 Hz | 1.8 uA (~0.108 mJ/ep) | `ASSUMPTION` |
| `TEMP` | TMP117-class | 1.8 V, 1 Hz | 3.5 uA (~0.189 mJ/ep) | `ASSUMPTION` |
| `EDA` | AD5940-class | 2.8 V, 4 Hz | 45 uA (~3.78 mJ/ep) | `ASSUMPTION` |
| `PPG` | MAX86141/MAX30101-class | 1.8 V, 64 Hz | 0.60 mA (~32.4 mJ/ep) + LED | LED swept `[0.1..5.0] mW` (`3..150 mJ/ep`) |

| MCU Profile | Core / Clock | Flash / SRAM | VDD / Active Power | `eps_op` / `eps_cmp` |
|---|---|---|---|---|
| `nrf52840` | Cortex-M4F / 64 MHz | 1024 KB / 256 KB | 3.0 V / 9.9 mW | 232 pJ / 928 pJ (`ASSUMPTION`) |
| `apollo4` | Cortex-M4F SPOT / 96 MHz | 2048 KB / 2752 KB | 1.8 V / 1.62 mW | 25.3 pJ / 101.25 pJ (`ASSUMPTION`) |

## 5. Additive Baseline vs. Shared-Cost DAG

`AdditiveEnergyModel` amortizes each sensor front-end and shared DSP node equally across its dependent features so $E_{\text{add}}(0) = E_{\text{idle}}$ and $E_{\text{add}}(\mathbf{1}) = E_{\text{DAG}}(\mathbf{1})$. Ignoring shared-cost submodularity distorts cost rankings (measured via Kendall-$\tau$ disagreement) and causes additive-Pareto-optimal masks to be strictly dominated under the true shared-cost DAG.
