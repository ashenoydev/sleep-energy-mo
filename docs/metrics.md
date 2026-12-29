# Evaluation Metrics

Status: **Implemented (Phase 2)** — see [metrics.py](file:///data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/src/eval/metrics.py).

## 1. Sleep Staging Classification (Pooled & Per-Subject)
Evaluated on subject-grouped CV folds across three label schemes defined in [label_maps.py](file:///data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/src/audit/label_maps.py):
- **Primary 4-class**: `Wake (0)`, `Light = N1+N2 (1)`, `Deep = N3 (2)`, `REM (3)`
- **Secondary 3-class**: `Wake (0)`, `NREM = N1+N2+N3 (1)`, `REM (2)`
- **Secondary 5-class**: `Wake (0)`, `N1 (1)`, `N2 (2)`, `N3 (3)`, `REM (4)`

Metrics: Cohen's $\kappa$, Macro-F1, Weighted-F1, Balanced Accuracy, and per-class Precision / Recall / F1.

## 2. Calibration Metrics
- **Multiclass Brier Score**: $\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{K}(p_{ic} - y_{ic})^2$
- **Expected Calibration Error (ECE, 10 bins)**: $\sum_{b=1}^{10}\frac{|B_b|}{N}\left|\text{acc}(B_b) - \text{conf}(B_b)\right|$

## 3. Direct PSG-Derived Night Endpoints
All endpoints are computed directly from ordered valid nocturnal epochs (first post-`P` valid epoch is referenced as $t = 1$, i.e. 0-indexed epoch `0`). **No cohort-prior proxy is ever used for N3%.**
- $\text{TIB} = N_{\text{valid}} \cdot \frac{\Delta t}{60}$ min ($\Delta t = 30\text{ s}$)
- $\text{TST} = N_{\text{sleep}} \cdot \frac{\Delta t}{60}$ min
- $\text{SE} = 100 \cdot \frac{\text{TST}}{\text{TIB}}\%$
- $\text{SOL} = \text{count}(y_{t} = W \text{ for } t < t_{\text{first\_sleep}}) \cdot \frac{\Delta t}{60}$ min
- $\text{WASO} = \text{count}(y_{t} = W \text{ for } t_{\text{first\_sleep}} \le t \le t_{\text{last\_sleep}}) \cdot \frac{\Delta t}{60}$ min
- $\text{REM\%} = 100 \cdot \frac{N_{\text{REM}}}{N_{\text{sleep}}}\%$
- $\text{N3\%} = 100 \cdot \frac{N_{\text{N3}}}{N_{\text{sleep}}}\%$ (4-class and 5-class only; `NaN` for 3-class)

## 4. Composite Normalized Error ($f_2$)
$$f_2 = \frac{1}{|E|}\sum_{k \in E} \frac{\text{MAE}_k}{\text{MAE}^{\text{ref}}_k}$$
where $E = \{\text{TST}, \text{SE}, \text{SOL}, \text{WASO}, \text{REM\%}\}$ (plus $\text{N3\%}$ in 4/5-class), and $\text{MAE}^{\text{ref}}_k$ is the **training-fold mean-predictor MAE**:
$$\text{MAE}^{\text{ref}}_k = \frac{1}{|S_{\text{train}}|}\sum_{s \in S_{\text{train}}} \left|e_{s,k} - \bar{e}_{\text{train},k}\right|$$
This ensures $f_2 < 1$ strictly outperforms a leak-free constant mean predictor.

## 5. Decision Delay Accounting
- Per-Epoch: `0` epochs (`0.0 s`)
- Causal HMM Forward-Filter / Online Viterbi: `0` epochs (`0.0 s`)
- Non-Causal 5-Epoch Centered Smoothing: `2` epochs (`60.0 s`, half-span of 5-epoch window)
- Non-Causal Whole-Night Ablation: full night length
