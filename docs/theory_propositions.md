# Theory & Formal Propositions

This document records two core analytical properties motivating the SleepEnergyMO hierarchical shared-cost Energy DAG (Phase 3A/3B) and entropy-gated sensor cascade (Phase 4).

---

## Proposition 1 (Submodularity of Shared-Cost Energy & Optical Cliff Escape)

**Setup.** Let $\mathcal{F} = \{1, \dots, d\}$ ($d = 77$) be the ground set of registered causal features, identified with binary masks $x \in \{0,1\}^d$ (or subsets $A \subseteq \mathcal{F}$). Let $\mathcal{R} = \mathcal{S} \cup \mathcal{P} \cup \{\text{clf}\}$ be the set of shared resources consisting of sensor front-ends $s \in \mathcal{S} = \{\text{ACC}, \text{PPG}, \text{EDA}, \text{TEMP}\}$, shared DSP nodes $p \in \mathcal{P}$ ($|\mathcal{P}| = 13$), and the one-time classifier invocation node `clf` (activated whenever $A \neq \emptyset$). Each resource $r \in \mathcal{R}$ has non-negative activation cost $w_r \ge 0$ and dependency set $D_r \subseteq \mathcal{F}$ (with $D_{\text{clf}} = \mathcal{F}$), and each feature $j \in \mathcal{F}$ has non-negative marginal compute cost $c_j \ge 0$.

Define the incremental energy above idle:
$$g(A) := E(A) - E_{\text{idle}} = \sum_{r \in \mathcal{R}} w_r \, \mathbf{1}[A \cap D_r \neq \emptyset] + \sum_{j \in A} c_j.$$

**Statement.**
1. **$g$ is normalized, monotone non-decreasing, and submodular** over $2^{\mathcal{F}}$.
2. **Strict submodularity** holds for any $A \subsetneq B \subseteq \mathcal{F}$ and $j \notin B$ whenever there exists a shared resource $r \in \mathcal{R}$ with $w_r > 0$, $j \in D_r$, $A \cap D_r = \emptyset$, and $B \cap D_r \neq \emptyset$.
3. **Optical Cliff Trap for Single-Bit Search.** Let $A_0$ be any non-optical mask ($A_0 \cap D_{\text{PPG}} = \emptyset$). For any single PPG feature $j \in D_{\text{PPG}}$, its single-bit marginal energy is
   $$\Delta_g(j \mid A_0) \ge w_{\text{PPG}} + c_j,$$
   while adding a full block $S \subseteq D_{\text{PPG}}$ of $|S| = k$ PPG features incurs amortized cost
   $$\frac{g(A_0 \cup S) - g(A_0)}{k} = \frac{w_{\text{PPG}} + \sum_{p \in \mathcal{P}(S) \setminus \mathcal{P}(A_0)} w_p}{k} + \bar{c}_S \ll w_{\text{PPG}} + c_j.$$
   Consequently, if the utility gain $\Delta u(j \mid A_0)$ of any *single* PPG feature is insufficient to offset the full activation cliff $w_{\text{PPG}}$ (e.g., $\Delta u(j \mid A_0) / \Delta_g(j \mid A_0) < \lambda$), coordinate-wise greedy selection and single-bit mutation stall at the optical cliff, whereas modality group-block moves ($A_0 \mapsto A_0 \cup S$) amortize $w_{\text{PPG}}$ across all $k$ features in one step and can escape the cliff.

**Proof Sketch.**
1. *Normalization*: $g(\emptyset) = 0$ directly from the indicator definition.
2. *Monotonicity*: For $A \subseteq B$, $\mathbf{1}[A \cap D_r \neq \emptyset] \le \mathbf{1}[B \cap D_r \neq \emptyset]$ for every $r \in \mathcal{R}$, and $\sum_{j \in A} c_j \le \sum_{j \in B} c_j$ since $w_r, c_j \ge 0$.
3. *Submodularity*: Define $h_r(A) := \mathbf{1}[A \cap D_r \neq \emptyset]$. For any $A \subseteq B \subseteq \mathcal{F}$ and $j \notin B$, the marginal gain is
   $$\Delta_{h_r}(j \mid A) = \begin{cases} 1 & \text{if } j \in D_r \text{ and } A \cap D_r = \emptyset, \\ 0 & \text{otherwise.} \end{cases}$$
   Since $A \subseteq B$, $B \cap D_r = \emptyset \implies A \cap D_r = \emptyset$, so $\Delta_{h_r}(j \mid A) \ge \Delta_{h_r}(j \mid B)$ for all $r$. The linear term $\sum_{j \in A} c_j$ is modular ($\Delta(j \mid A) = \Delta(j \mid B) = c_j$). Since non-negative linear combinations of submodular and modular functions are submodular, $g$ is submodular. Strict inequality holds whenever at least one $r$ satisfies $w_r > 0$, $j \in D_r$, $A \cap D_r = \emptyset$, and $B \cap D_r \neq \emptyset$ (e.g., $r = \text{PPG}$ or any shared DSP node such as `ppg_hrv_buf5m`).
4. *Optical Cliff*: For $A_0$ with $A_0 \cap D_{\text{PPG}} = \emptyset$ and any $j \in D_{\text{PPG}}$, $h_{\text{PPG}}(A_0 \cup \{j\}) - h_{\text{PPG}}(A_0) = 1$, forcing the entire optical front-end cost $w_{\text{PPG}}$ onto the first feature added. For a joint block move $S \subseteq D_{\text{PPG}}$ of size $k$, $h_{\text{PPG}}(A_0 \cup S) - h_{\text{PPG}}(A_0) = 1$ is paid *once* across all $k$ features, reducing the per-feature optical overhead by a factor of $k$. $\square$

---

## Proposition 2 (Calibration-Regret Bound for Entropy-Gated Sensor Escalation)

**Setup.** Consider a two-tier causal cascade that observes low-power features $X^{(0)}$ and decides whether to escalate to the expensive optical tier ($a = 1$, cost $\lambda > 0$ reflecting the marginal PPG energy penalty) or terminate at Tier 0 ($a = 0$, cost $0$). Let $P^*(Y \mid X^{(0)})$ be the true conditional class distribution over $K$ sleep stages, and let $\hat{P}(Y \mid X^{(0)})$ be the Tier-0 classifier's estimated probability vector.

Define the Bayes-optimal escalation value difference (utility gain of escalating minus energy penalty $\lambda$) as a function of the predictive distribution $p \in \Delta^{K-1}$ via its Shannon entropy $H(p) = -\sum_{k=1}^K p_k \log p_k$ (or, equivalently, a bounded-loss decision rule $\mathbf{1}[H(p) \ge \tau]$). Let the escalation action be:
$$a^* = \mathbf{1}[H(P^*) \ge \tau], \qquad \hat{a} = \mathbf{1}[H(\hat{P}) \ge \tau].$$

Assume:
- **(A1) Bounded Per-Epoch Utility Loss**: The maximum difference in true stage-utility between escalating and not escalating is bounded by $L_{\max} > 0$, so the per-epoch decision regret is
  $$r(\hat{a}, a^*; X^{(0)}) \le L_{\max} \, \mathbf{1}[\hat{a} \neq a^*].$$
- **(A2) Bounded-Margin / Tsybakov Density Near Threshold $\tau$**: For every $\delta > 0$, the probability mass of Tier-0 entropy falling within $\delta$ of threshold $\tau$ satisfies
  $$\Pr\!\left(|H(P^*) - \tau| \le \delta\right) \le C_0 \delta^\beta$$
  for constants $C_0 > 0$ and $\beta \in (0, 1]$ (the special case $\beta = 1$ corresponds to bounded density of $H(P^*)$ near $\tau$).
- **(A3) Clipped / Lipschitz Entropy**: For distributions bounded away from zero by $p_k \ge \epsilon_0 > 0$ (or using the standard Pinsker/Fannes–Audenaert continuity bound on $\Delta^{K-1}$), entropy error is controlled by total variation distance $\text{TV}(\hat{P}, P^*) = \frac{1}{2}\|\hat{P} - P^*\|_1$:
  $$|H(\hat{P}) - H(P^*)| \le L_H \, \text{TV}(\hat{P}, P^*)$$
  with $L_H = \log(K / \epsilon_0)$ under clipping (or via Fannes–Audenaert: $|H(\hat{P}) - H(P^*)| \le T \log(K-1) + h_2(T)$ where $T = \text{TV}(\hat{P}, P^*)$ and $h_2$ is binary entropy).

**Statement.** Under **(A1)–(A3)**, the expected sensor-escalation regret $\mathcal{R}(\hat{P}) := \mathbb{E}[r(\hat{a}, a^*; X^{(0)})]$ satisfies:
$$\mathcal{R}(\hat{P}) \le L_{\max} \inf_{\delta > 0} \left\{ C_0 \delta^\beta + \frac{L_H}{\delta} \, \mathbb{E}\!\left[\text{TV}(\hat{P}, P^*)\right] \right\} = L_{\max} \left(1 + \beta\right) \left(\frac{C_0}{\beta^\beta}\right)^{\frac{1}{1+\beta}} \left(L_H \, \overline{\text{TV}}\right)^{\frac{\beta}{1+\beta}},$$
where $\overline{\text{TV}} := \mathbb{E}[\text{TV}(\hat{P}, P^*)]$. In particular, for a bounded-density margin ($\beta = 1$),
$$\mathcal{R}(\hat{P}) \le 2 L_{\max} \sqrt{C_0 L_H \, \overline{\text{TV}}}.$$

*Link to Top-Label ECE.* Since top-label $\text{ECE} = \mathbb{E}\big[\big|\max_k \hat{P}_k - \Pr(Y = \hat{y} \mid \hat{P}_{\hat{y}})\big|\big]$ lower-bounds the expected multi-class calibration gap $\overline{\text{TV}}$ (and equals $\overline{\text{TV}}$ up to binning error for $K=2$ binary wake/sleep gating), poor Tier-0 calibration directly inflates escalation regret at rate $O(\overline{\text{TV}}^{\beta/(1+\beta)})$.

**Proof Sketch.**
A suboptimal escalation decision ($\hat{a} \neq a^*$) occurs only if $H(\hat{P})$ and $H(P^*)$ lie on opposite sides of $\tau$, which implies $|H(\hat{P}) - H(P^*)| \ge |H(P^*) - \tau|$. For any $\delta > 0$, decompose the event into a near-threshold margin region and a far region:
$$\Pr(\hat{a} \neq a^*) \le \Pr(|H(P^*) - \tau| \le \delta) + \Pr(|H(\hat{P}) - H(P^*)| > \delta).$$
By **(A2)**, the first term is at most $C_0 \delta^\beta$. By Markov's inequality and **(A3)**, the second term is at most
$$\Pr(|H(\hat{P}) - H(P^*)| > \delta) \le \frac{\mathbb{E}[|H(\hat{P}) - H(P^*)|]}{\delta} \le \frac{L_H \, \overline{\text{TV}}}{\delta}.$$
Applying **(A1)** and optimizing over $\delta > 0$ (setting $\delta^* = (L_H \overline{\text{TV}} / (\beta C_0))^{1/(1+\beta)}$) yields the stated bound. $\square$

**Practical Implication for Phase 4.** Temperature scaling / isotonic calibration fitted strictly on inner training folds reduces Tier-0 probability error ($\text{Brier}$ and $\text{ECE}$), tightening the entropy-gating decision boundary and reducing both unnecessary PPG activations (wasted battery) and missed ambiguous epochs (lost sleep-staging accuracy).
