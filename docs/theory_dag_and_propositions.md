# Formal Mixed-Integer Shared-Cost Energy DAG & Propositions

This document consolidates the formal mathematical model for `SleepEnergyMO` (`v2.2.0`, [`RFC-v2.2`](rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md)), extending the initial sketches in [`theory_propositions.md`](theory_propositions.md) with:
1. A mixed-integer formulation of the shared-cost 13-node Energy DAG including cold-start warm-up and dwell-amortized buffer-fill state cost $E_{\text{state}}(s_{t-1}, s_t)$ anchored to `v2.1.0`'s inverted-U $D_{\min}=40$ sweet spot.
2. **Proposition 1**: Independent additive feature-cost summation breaks Pareto dominance order under shared DSP/sensor nodes (tied empirically to `28/45 = 62.2%` dominance reversal and Kendall-$\tau = 0.76853$).
3. **Proposition 2**: Calibration-error bound on entropy-gated sensor-escalation regret (tied empirically to the subject-clustered $N=100$ DREAMT cascade).

---

## 1. Mixed-Integer Shared-Cost Energy DAG Formulation

Let:
- $\mathcal{F} = \{1, \dots, d\}$ ($d = 77$) be the ground set of registered causal features.
- $\mathcal{V}$ ($|\mathcal{V}| = 13$) be the set of shared DSP computation nodes (e.g., `acc_basic`, `ppg_filter_sos`, `ppg_sqi_peaks`, `ppg_hrv_buf5m`, etc.).
- $\mathcal{M} = \{\text{ACC}, \text{PPG}, \text{EDA}, \text{TEMP}\}$ be the set of physical sensor front-ends (with $\text{PPG}$ combining both AFE and LED drive cost: $E_{\text{PPG}} = V_{\text{PPG}} I_{\text{PPG}} T_{\text{on}} + P_{\text{LED}} T_{\text{on}}$).
- $\mathcal{N}_{\text{DSP}}(j) \subseteq \mathcal{V}$ be the shared DSP nodes required by feature $j \in \mathcal{F}$.
- $\mathcal{M}(v) \subseteq \mathcal{M}$ and $\mathcal{M}(j) \subseteq \mathcal{M}$ be the sensor front-ends required by DSP node $v \in \mathcal{V}$ and feature $j \in \mathcal{F}$, respectively.

Introduce binary decision variables:
- $x_j \in \{0, 1\}$: whether feature $j \in \mathcal{F}$ is selected.
- $y_v \in \{0, 1\}$: whether shared DSP node $v \in \mathcal{V}$ is executed.
- $z_m \in \{0, 1\}$: whether sensor front-end $m \in \mathcal{M}$ is powered on during epoch $t$.

### 1.1 Per-Epoch Mixed-Integer Energy Objective

For a causal transition from previous hardware state $s_{t-1}$ to current hardware state $s_t$ (where $s_t \in \{\text{OFF}, \text{ON}\}$ indicates optical PPG activation in a dynamic cascade, or $s_{t-1} = s_t$ in static feature selection):

$$E(x, y, z) = \sum_{m \in \mathcal{M}} z_m E_m + \sum_{v \in \mathcal{V}} y_v E_v + \sum_{j \in \mathcal{F}} x_j E_j + E_{\text{inference}}(x) + E_{\text{state}}(s_{t-1}, s_t)$$

subject to the DAG dependency and feasibility constraints:

$$\begin{aligned}
x_j &\le y_v && \forall j \in \mathcal{F},\; \forall v \in \mathcal{N}_{\text{DSP}}(j), \\
y_v &\le z_m && \forall v \in \mathcal{V},\; \forall m \in \mathcal{M}(v), \\
x_j &\le z_m && \forall j \in \mathcal{F},\; \forall m \in \mathcal{M}(j), \\
\sum_{j \in \mathcal{F}} x_j &\ge 1, \\
x_j, y_v, z_m &\in \{0, 1\}.
\end{aligned}$$

Here:
- $E_m \ge 0$ is the sensor front-end energy per 30 s epoch (with $E_{\text{PPG}}$ dominating due to optical LED drive).
- $E_v = N_v \varepsilon_{\text{op}} \ge 0$ is the shared DSP node compute energy executed **once** per epoch whenever any dependent feature is active.
- $E_j = N_j \varepsilon_{\text{op}} \ge 0$ is the marginal per-feature extraction energy.
- $E_{\text{inference}}(x) = \mathbf{1}\!\left[\sum_j x_j > 0\right] N_{\text{trees}} D_{\text{mean}} \varepsilon_{\text{cmp}} + E_{\text{idle}}$ captures the classifier invocation plus MCU idle floor.
- Under cost minimization with $E_m, E_v \ge 0$, an optimal activation $(y^*, z^*)$ for any fixed mask $x$ satisfies the tight indicators
  $$y_v^*(x) = \mathbf{1}\!\left[\exists j \in \mathcal{F} : x_j = 1 \wedge v \in \mathcal{N}_{\text{DSP}}(j)\right], \qquad z_m^*(x) = \mathbf{1}\!\left[\exists j \in \mathcal{F} : x_j = 1 \wedge m \in \mathcal{M}(j)\right].$$

> **Note (`ASSUMPTION` / `PENDING`)**: Analytic IC and LED constants are marked `ASSUMPTION` until Nordic PPK2 benchtop traces are imported (`v2.4`, `PENDING`).

### 1.2 State-Transition Cost $E_{\text{state}}(s_{t-1}, s_t)$ and the `v2.1.0` Inverted-U Dwell Sweet Spot

In a causal 2-tier cascade (`ACC → PPG`), powering the optical rail on after an idle period incurs both a **cold-start hardware warm-up penalty** $E_{\text{warmup}} = 38.70\text{ mJ}$ (stabilizing LED drive and analog front-end) and a **buffer-fill transient** of duration $L_{\text{buf}}$ epochs during which long-horizon HRV/PPG buffers are incomplete:

$$E_{\text{state}}(s_{t-1}, s_t) = \mathbf{1}[s_{t-1} = \text{OFF},\; s_t = \text{ON}] \cdot E_{\text{warmup}} + \mathbf{1}[s_t = \text{ON},\; \text{age}(s_t) < L_{\text{buf}}] \cdot \Delta E_{\text{blend}}.$$

When a minimum-on dwell constraint $D_{\min}$ (epochs) is enforced upon entering the optical state, the amortized cold-start energy per active optical epoch over a burst of length $D \ge D_{\min}$ is:

$$\bar{E}_{\text{amort}}(D_{\min}) = \frac{E_{\text{warmup}}}{D_{\min}} + \text{duty}_{\text{eff}}(D_{\min}) \cdot E_{\text{PPG,steady}}.$$

This creates an **inverted-U accuracy–energy tradeoff** under a fixed ~52–54 mJ/ep budget:
- **Too short** ($D_{\min} = 20$): excessive wake-ups (`10.74` wu/nt) spend energy on cold-start warm-up and keep `20.00%` of optical epochs in incomplete buffer-fill (`blend_t0_short_ppg`), lowering pooled $\kappa_4$ to `0.32044` at `53.34 mJ/ep`.
- **Sweet spot** (**$D_{\min} = 40$**): reduces wake-ups to `8.64` wu/nt and buffer-fill to `16.55%`, achieving peak **$\kappa_4 = 0.32389$** (`subj = 0.30161`, `MF1 = 0.43228`) at **`52.46 mJ/ep`**.
- **Too long** ($D_{\min} = 60$): cuts wake-ups further (`7.39` wu/nt, `14.09%` buf), but forces the cascade to stay pinned ON during unambiguous epochs at the expense of escalating later ambiguous epochs under the same energy budget, dropping $\kappa_4$ to `0.31609` at `52.75 mJ/ep`.

---

## 2. Proposition 1 (Dominance-Order Reversal Under Additive Cost Summation)

### Assumptions
- **(P1.1) Non-negative costs**: $E_m \ge 0$, $E_v \ge 0$, $E_j \ge 0$ for all $m \in \mathcal{M}$, $v \in \mathcal{V}$, $j \in \mathcal{F}$.
- **(P1.2) Non-trivial sharing**: There exists at least one shared resource $r \in \mathcal{M} \cup \mathcal{V}$ with strictly positive cost $E_r > 0$ and dependency degree $d_r := |D_r| \ge 2$, where $D_r \subseteq \mathcal{F}$ is the set of features requiring resource $r$.
- **(P1.3) Amortized additive surrogate**: Let $E_{\text{add}}(x)$ be the standard degree-amortized additive energy model (`AdditiveEnergyModel` in `src/energy/dag.py`):
  $$E_{\text{add}}(x) = \sum_{j \in \mathcal{F}} x_j \tilde{c}_j + E_{\text{inference}}(x), \qquad \tilde{c}_j := E_j + \sum_{r : j \in D_r} \frac{E_r}{d_r},$$
  which matches the endpoints $E_{\text{add}}(\mathbf{0}) = E_{\text{DAG}}(\mathbf{0})$ and $E_{\text{add}}(\mathbf{1}) = E_{\text{DAG}}(\mathbf{1})$.

### Statement
1. **Strict Submodularity of $E_{\text{DAG}}$**: Ignoring state transitions ($E_{\text{state}} = 0$), the incremental DAG energy $g(A) := E_{\text{DAG}}(A) - E_{\text{DAG}}(\emptyset)$ is normalized, monotone non-decreasing, and submodular on $2^{\mathcal{F}}$, and **strictly submodular** for any $A \subsetneq B \subseteq \mathcal{F}$ and $j \notin B$ that share an active resource $r$ with $E_r > 0$, $A \cap D_r = \emptyset$, and $B \cap D_r \neq \emptyset$.
2. **Additive Surrogate Breaks Pareto Dominance Order**: Whenever **(P1.1)–(P1.2)** hold, there exist pairs of feature subsets $(A, B)$ such that $E_{\text{DAG}}(A) < E_{\text{DAG}}(B)$ yet $E_{\text{add}}(A) > E_{\text{add}}(B)$. Consequently, for two subsets with identical or nearly identical predictive errors $(f_1(A) \le f_1(B),\; f_2(A) \le f_2(B))$, replacing $E_{\text{DAG}}$ with $E_{\text{add}}$ **reverses the true Pareto dominance relation**: $A \prec_{\text{DAG}} B$ while $A \not\prec_{\text{add}} B$ (or $B \prec_{\text{add}} A$).
3. **Worst-Case Distortion Bound**: For any subset $A$ containing $k_r = |A \cap D_r| \in \{1, \dots, d_r - 1\}$ features of a shared resource $r$, the additive model under-charges resource $r$ by exactly:
   $$\Delta_r(A) := E_{\text{DAG}}^{(r)}(A) - E_{\text{add}}^{(r)}(A) = E_r \left(1 - \frac{k_r}{d_r}\right) > 0,$$
   maximized at $k_r = 1$ (single-feature activation) where $E_{\text{add}}$ underestimates the true marginal activation cliff by a factor of $d_r$.

### Proof
1. **Submodularity**: Write $g(A) = \sum_{r \in \mathcal{M} \cup \mathcal{V}} E_r h_r(A) + \sum_{j \in A} E_j$, where $h_r(A) = \mathbf{1}[A \cap D_r \neq \emptyset]$. For any $A \subseteq B \subseteq \mathcal{F}$ and $j \notin B$,
   $$h_r(A \cup \{j\}) - h_r(A) = \mathbf{1}[j \in D_r \wedge A \cap D_r = \emptyset] \ge \mathbf{1}[j \in D_r \wedge B \cap D_r = \emptyset] = h_r(B \cup \{j\}) - h_r(B),$$
   since $B \cap D_r = \emptyset \implies A \cap D_r = \emptyset$. The linear sum $\sum_{j \in A} E_j$ is modular. Because $E_r \ge 0$, $g$ is submodular, with strict inequality whenever some $r$ satisfies $E_r > 0$, $j \in D_r$, $A \cap D_r = \emptyset$, and $B \cap D_r \neq \emptyset$.
2. **Dominance Reversal**: Pick a shared resource $r$ with $E_r > 0$ and $d_r \ge 2$ (in DREAMT, `PPG` has $E_{\text{PPG}}$ dominating the budget and high degree $d_{\text{PPG}} \gg 1$). Construct:
   - $A = D_r$ (uses all $d_r$ features of resource $r$, paying $E_r$ once under DAG and $\sum_{j \in D_r} E_r / d_r = E_r$ under additive, so $\Delta_r(A) = 0$).
   - $B = \{j^*\} \cup C$ where $j^* \in D_r$ activates $r$ alone ($k_r = 1$) and $C \subseteq \mathcal{F} \setminus D_r$ is a small set of low-cost features whose total additive cost satisfies $\sum_{j \in C} \tilde{c}_j < E_r (1 - 1/d_r) - \sum_{j \in D_r \setminus \{j^*\}} \tilde{c}_j$ (or, symmetrically, compare a full non-optical/dense-shared block $A$ vs. a sparse cross-sensor mask $B$ that triggers $r$ with $k_r = 1$).
   More directly, take **any** pair $(A, B)$ with $A$ activating $s$ features of $r$ ($s = d_r$) and $B$ activating $1$ feature of $r$ plus a set $C$ of features on a cheaper independent resource $r'$ with cost $E_{r'} = \epsilon$ such that
   $$\sum_{j \in D_r \setminus \{j^*\}} E_j < \epsilon < E_r \left(1 - \frac{1}{d_r}\right).$$
   Then:
   - Under the true DAG: $E_{\text{DAG}}(A) = E_r + \sum_{j \in D_r} E_j < E_r + E_{r'} + E_{j^*} + \sum_{j \in C} E_j = E_{\text{DAG}}(B)$ because $E_r$ is paid once by both, while $E_{r'}$ exceeds the extra marginal feature cost in $A$.
   - Under the additive model: $E_{\text{add}}(A) = E_r + \sum_{j \in D_r} E_j$, while $E_{\text{add}}(B) = \frac{1}{d_r} E_r + E_{r'} + \text{marginal} < E_r$ whenever $E_{r'}$ is sufficiently small relative to $E_r(1 - 1/d_r)$.
   Hence $E_{\text{DAG}}(A) < E_{\text{DAG}}(B)$ **and** $E_{\text{add}}(A) > E_{\text{add}}(B)$. If $f_1(A) \le f_1(B)$ and $f_2(A) \le f_2(B)$, then $A$ strictly Pareto-dominates $B$ in DAG space ($A \prec_{\text{DAG}} B$), whereas in additive space $A$ no longer dominates $B$ (and if $f_1(A)=f_1(B), f_2(A)=f_2(B)$, then $B \prec_{\text{add}} A$).
3. **Under-charging Formula**: For any $A$ with $k_r = |A \cap D_r| \ge 1$, the true DAG pays $E_r \cdot \mathbf{1}[k_r \ge 1] = E_r$, while $E_{\text{add}}$ pays $\sum_{j \in A \cap D_r} E_r / d_r = (k_r / d_r) E_r$. Subtracting yields $\Delta_r(A) = E_r (1 - k_r / d_r) > 0$ for all $1 \le k_r < d_r$. $\square$

### Empirical Tie-In (`v1.0.0`, Frozen DREAMT `N=100`)
Evaluating canonical and Pareto-front masks under `EnergyDAG` vs. `AdditiveEnergyModel` (`OUTPUT_DIR/energy/` and `docs/PROJECT_STATE.md`) confirms substantial ranking distortion:
- **Kendall-$\tau$** between DAG and additive energy rankings: **`0.76853`**.
- **Pareto dominance reversals**: **`28/45 = 62.2%`** of pairs change dominance status when shared sensor/DSP costs are replaced by degree-amortized additive summation.

---

## 3. Proposition 2 (Calibration-Error Bound on Entropy-Gated Escalation Regret)

### Setup
Consider a causal two-tier cascade (`ACC → PPG`, as adopted in `v2.1.0` after `SIMPLIFY_2TIER`, $p = 0.036244$). Given low-power Tier-0 features $X^{(0)}$, let $P^*(Y \mid X^{(0)}) \in \Delta^{K-1}$ be the true conditional sleep-stage distribution ($K=4$: Wake, Light, Deep, REM) and let $\hat{P}(Y \mid X^{(0)}) \in \Delta^{K-1}$ be the Tier-0 classifier's estimated probability vector.

With Shannon entropy $H(p) = -\sum_{k=1}^K p_k \log p_k$ and escalation threshold $\tau > 0$, define the Bayes-oracle and empirical escalation decisions:
$$a^*(X^{(0)}) = \mathbf{1}[H(P^*) \ge \tau], \qquad \hat{a}(X^{(0)}) = \mathbf{1}[H(\hat{P}) \ge \tau].$$

### Assumptions
- **(A1) Bounded Per-Epoch Utility Loss**: Escalation decision error incurs regret bounded by $L_{\max} > 0$:
  $$r(\hat{a}, a^*; X^{(0)}) \le L_{\max} \, \mathbf{1}[\hat{a} \neq a^*].$$
- **(A2) Tsybakov / Bounded-Margin Density Near $\tau$**: There exist $C_0 > 0$ and $\beta \in (0, 1]$ such that for all $\delta > 0$,
  $$\Pr\!\left(|H(P^*) - \tau| \le \delta\right) \le C_0 \delta^\beta.$$
  (The case $\beta = 1$ corresponds to bounded density of $H(P^*)$ in a neighborhood of $\tau$.)
- **(A3) Lipschitz Continuity of Entropy**: Under probability clipping $p_k \ge \epsilon_0 > 0$ (or equivalently via the Fannes–Audenaert bound up to the additive binary-entropy term),
  $$|H(\hat{P}) - H(P^*)| \le L_H \, \mathrm{TV}(\hat{P}, P^*), \qquad \mathrm{TV}(\hat{P}, P^*) = \tfrac{1}{2} \|\hat{P} - P^*\|_1,$$
  with $L_H = \log(K / \epsilon_0)$ under clipping.

### Statement
Under **(A1)–(A3)**, the expected escalation regret $\mathcal{R}(\hat{P}) := \mathbb{E}[r(\hat{a}, a^*; X^{(0)})]$ satisfies:
$$\mathcal{R}(\hat{P}) \le L_{\max} (1 + \beta) \left(\frac{C_0}{\beta^\beta}\right)^{\frac{1}{1+\beta}} \left(L_H \, \overline{\mathrm{TV}}\right)^{\frac{\beta}{1+\beta}}, \qquad \overline{\mathrm{TV}} := \mathbb{E}\!\left[\mathrm{TV}(\hat{P}, P^*)\right].$$
For a bounded-density margin ($\beta = 1$), this simplifies to:
$$\mathcal{R}(\hat{P}) \le 2 L_{\max} \sqrt{C_0 L_H \, \overline{\mathrm{TV}}}.$$

### Proof
The event $\{\hat{a} \neq a^*\}$ occurs if and only if $H(\hat{P})$ and $H(P^*)$ fall on opposite sides of $\tau$. By the triangle inequality, this implies $|H(\hat{P}) - H(P^*)| \ge |H(P^*) - \tau|$. For any $\delta > 0$, partition the probability space according to whether $|H(P^*) - \tau| \le \delta$:
$$\begin{aligned}
\Pr(\hat{a} \neq a^*)
&\le \Pr\!\left(|H(P^*) - \tau| \le \delta\right) + \Pr\!\left(|H(\hat{P}) - H(P^*)| > \delta\right) \\
&\le C_0 \delta^\beta + \frac{\mathbb{E}\!\left[|H(\hat{P}) - H(P^*)|\right]}{\delta} && \text{(by A2 and Markov's inequality)} \\
&\le C_0 \delta^\beta + \frac{L_H \, \overline{\mathrm{TV}}}{\delta} && \text{(by A3)}.
\end{aligned}$$
Let $\phi(\delta) := C_0 \delta^\beta + L_H \overline{\mathrm{TV}} \, \delta^{-1}$. Differentiating and setting $\phi'(\delta^*) = \beta C_0 (\delta^*)^{\beta - 1} - L_H \overline{\mathrm{TV}} (\delta^*)^{-2} = 0$ gives the unique minimizer:
$$\delta^* = \left(\frac{L_H \, \overline{\mathrm{TV}}}{\beta C_0}\right)^{\frac{1}{1+\beta}}.$$
Substituting $\delta^*$ into $\phi(\delta^*)$ yields:
$$\phi(\delta^*) = C_0 \left(\frac{L_H \overline{\mathrm{TV}}}{\beta C_0}\right)^{\frac{\beta}{1+\beta}} + L_H \overline{\mathrm{TV}} \left(\frac{\beta C_0}{L_H \overline{\mathrm{TV}}}\right)^{\frac{1}{1+\beta}} = (1 + \beta) \left(\frac{C_0}{\beta^\beta}\right)^{\frac{1}{1+\beta}} \left(L_H \, \overline{\mathrm{TV}}\right)^{\frac{\beta}{1+\beta}}.$$
Multiplying by $L_{\max}$ via **(A1)** completes the proof. Setting $\beta = 1$ gives $2 L_{\max} \sqrt{C_0 L_H \, \overline{\mathrm{TV}}}$. $\square$

### Empirical Tie-In (Subject-Clustered $N=100$ DREAMT Check)
- Across all $5$ outer folds ($15/15$ tier models calibrated strictly on inner folds via temperature scaling), Tier-0 (`static_tier0`, `ACC`-only, `0.369 mJ/ep`) achieves out-of-fold $\text{ECE} = 0.06022$ and $\text{Brier} = 0.48579$, compared to `Full-77` $\text{ECE} = 0.0462$.
- Lowering $\overline{\mathrm{TV}}$ (tracked via top-label ECE, which lower-bounds $\overline{\mathrm{TV}}$) via leak-free inner-fold temperature scaling directly tightens the entropy-gating boundary around $\tau$, reducing both wasted optical warm-ups and missed ambiguous sleep-stage epochs.
- Combined with `v2.1.0` dwell hysteresis ($D_{\min}=40$, `min_off=10`) and `blend_t0_short_ppg`, the 2-tier cascade reaches **`kappa_4 = 0.32389`** (`subj = 0.30161`) at **`52.46 mJ/ep`**.
