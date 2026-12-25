# SynapseVec — Mathematical & Algorithmic Specification

**Version:** `2.0` (`synapsevec-1.0.0-mental12d` · Frontier Controllable Edition)  
**Author:** Arshia Seyedjalili

---

## 1. Unified 12-Dimensional Latent Mental & Behavioral Space

SynapseVec maps four heterogeneous entity classes — **Users** ($u$), **Posts/Media** ($p$), **Structured Activities** ($a$), and **Free-Text Queries** ($q$) — into a single bounded hypercube:

$$\mathbf{v} \in [0, 1]^{12}$$

| Index | Axis Key | Domain | Signal Basis |
| :---: | :--- | :--- | :--- |
| 0 | `mindfulness_calm` | Cognitive | Meditation, breathwork telemetry, stillness lexicon |
| 1 | `physical_vitality` | Physical | Aerobic endurance, strength cadence, movement load |
| 2 | `social_harmony` | Social | Social graph degree, circle participation, dialogue |
| 3 | `sleep_recovery` | Cognitive | Sleep logs, evening recovery sessions, circadian cues |
| 4 | `stress_resilience` | Cognitive | Regulation events, low-mood recovery, composure |
| 5 | `focus_cognition` | Cognitive | Deep-work sessions, reading & analytical semantics |
| 6 | `habit_consistency` | Hybrid | Consistency level, authored logs, routine adherence |
| 7 | `purpose_growth` | Hybrid | Gratitude reflections, milestones, goal progression |
| 8 | `tech_innovation` | Hybrid | Software engineering, AI/ML, systems architecture |
| 9 | `creative_expression` | Cognitive | Visual reels, audio soundscapes, artistic flow |
| 10 | `gamified_drive` | Physical | Challenges, streaks, collectibles, reward drive |
| 11 | `altruism_support` | Social | Mentoring, recognition gifting, pro-social support |

---

## 2. Controllable Input Projection & Normalization

### 2.1 Logarithmic Telemetry Compression
Heavy-tailed behavioral counters $x \ge 0$ are compressed to $[0, 1]$:

$$\phi(x; s) = \operatorname{clip}_{[0,1]}\!\left(\frac{\ln(1 + x)}{\ln(1 + s)}\right)$$

### 2.2 Exponential Semantic Saturation
To prevent keyword-stuffing distortion, $m_i$ unique lexicon matches on dimension $i$ saturate monotonically:

$$\sigma_i(m_i) = 0.65 \cdot \left(1 - e^{-0.48 \, m_i}\right)$$

### 2.3 Inference-Time Input Steering (`InputControlPolicy`)
Given user fusion vector $\mathbf{v}^{(0)}$ weighted by controllable modality gains $(w_{\text{tel}}, w_{\text{post}}, w_{\text{act}}, w_{\text{bio}}, w_{\text{sess}})$ and per-axis steering multipliers $\mathbf{m} \in [0, 3]^{12}$:

$$v_i = \operatorname{clip}_{[0,1]}\!\big(m_i \cdot v_i^{(0)}\big)$$

### 2.4 Time-Decayed Session Intent & Soft Negative Feedback
Events at age $\Delta t$ (minutes) with controllable half-lives $(\tau_s, \tau_n)$ update the active user representation:

$$\mathbf{b}(u) = \operatorname{clip}_{[0, 0.45]}\!\left(\sum_{e \in E^+(u)} w_e \, \mathbf{v}_e \, e^{-\Delta t_e / \tau_s}\right), \qquad \mathbf{p}(u) = \operatorname{clip}_{[0, 0.45]}\!\left(\sum_{e \in E^-(u)} \alpha_e \, \mathbf{v}_e \, e^{-\Delta t_e / \tau_n}\right)$$

---

## 3. Geometric Similarity & Attribution Metrics

For any $\mathbf{u}, \mathbf{v} \in [0, 1]^{12}$:

$$\operatorname{cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}, \qquad \operatorname{ang}(\mathbf{u}, \mathbf{v}) = 1 - \frac{2}{\pi}\arccos\!\big(\operatorname{cos}(\mathbf{u}, \mathbf{v})\big), \qquad \operatorname{euc}(\mathbf{u}, \mathbf{v}) = \frac{1}{1 + \|\mathbf{u} - \mathbf{v}\|_2}$$

Per-axis explainable attribution computes geometric synergy $g_i = \sqrt{u_i v_i}$ and divergence $\Delta_i = |u_i - v_i|$.

---

## 4. Frontier Multi-Objective Optimization & Re-Ranking

### 4.1 Counterfactual Popularity Debiasing (IPS & SNIPS)
To neutralize historical presentation & popularity bias (*Schnabel et al., ICML 2016*), candidate $i$ with engagement proxy $E_i$ relative to catalog median $E_{\text{med}}$ receives a variance-clipped Inverse Propensity Weight governed by controllable exponent $\eta \in [0, 1]$:

$$w_{\text{IPS}}(i; \eta) = \operatorname{clip}_{[0.55, 1.85]}\!\left(\left(\frac{E_i + 2}{E_{\text{med}} + 2}\right)^{-0.55\,\eta}\right)$$

Off-policy evaluation uses the **Self-Normalized IPS (SNIPS)** estimator for bounded variance:

$$\hat{V}_{\text{SNIPS}}(\pi) = \frac{\sum_{i} r_i / \hat{e}_i}{\sum_{i} 1 / \hat{e}_i}$$

### 4.2 Online Contextual Bandit (12D LinUCB via Sherman–Morrison)
SynapseVec maintains an online ridge-regression inverse covariance matrix $A^{-1} \in \mathbb{R}^{12 \times 12}$ (*Li et al., WWW 2010*) over L2-normalized embeddings $\mathbf{x} = \hat{\mathbf{v}} \in \mathbb{S}^{11}$:

$$\text{UCB}(\mathbf{x}; \alpha) = \boldsymbol{\theta}^\top \mathbf{x} + \alpha \sqrt{\mathbf{x}^\top A^{-1} \mathbf{x}}, \qquad \boldsymbol{\theta} = A^{-1} \mathbf{b}$$

Upon observing feedback reward $r \in [0, 1]$, $A^{-1}$ updates in exact $O(d^2) = O(144)$ time without matrix inversion via the **Sherman–Morrison** rank-1 identity:

$$A^{-1}_{t+1} = A^{-1}_t - \frac{(A^{-1}_t \mathbf{x})(\mathbf{x}^\top A^{-1}_t)}{1 + \mathbf{x}^\top A^{-1}_t \mathbf{x}}, \qquad \mathbf{b}_{t+1} = \mathbf{b}_t + r\,\mathbf{x}$$

### 4.3 Fast Greedy MAP Determinantal Point Process (DPP)
Following *Chen et al. (NeurIPS 2018)*, the Quality–Diversity Gram kernel $L \in \mathbb{R}^{N \times N}$ is factored as:

$$L_{ij} = q_i \, (\boldsymbol{\phi}_i^\top \boldsymbol{\phi}_j) \, q_j, \qquad q_i = \exp\!\big(\beta \cdot (\text{Rel}_i + \text{UCB}_i)\big), \qquad \boldsymbol{\phi}_i = \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2}$$

Maximizing $\log\det(L_S)$ selects a subset $S$ with both high individual quality and maximal spanning volume in $\mathbb{R}^{12}$. Using incremental Cholesky orthogonalization ($d_i^2 \leftarrow d_i^2 - e_i^2$), exact greedy MAP inference runs in $O(K^2 N)$ time.

### 4.4 Steck's Smoothed KL-Divergence Calibration
Following *Steck (ACM RecSys 2018)*, let $p(d \mid u) = v_{u,d} / \sum_k v_{u,k}$ be the user's normalized 12D mental-space distribution and $q(d \mid S)$ be the empirical distribution of the recommended list $S$. With smoothing $\tilde{q}(d) = (1 - \alpha)\,q(d) + \alpha\,p(d)$ ($\alpha = 0.01$):

$$C_{\text{KL}}(p \,\|\, \tilde{q}_S) = \sum_{d=1}^{12} p(d) \log \frac{p(d)}{\tilde{q}_S(d)}$$

The calibrated objective trades utility against distributional drift via $\gamma \in [0, 0.85]$:

$$\max_{S} \; (1 - \gamma)\sum_{i \in S} U(u, i) - \gamma \, C_{\text{KL}}(p \,\|\, \tilde{q}_S)$$

### 4.5 Exposure Gini Fairness & Zero-PII Privacy Firewall
Multi-sided creator exposure fairness across selected authors with sorted counts $c_{(1)} \le \dots \le c_{(m)}$ is quantified by the Gini coefficient:

$$G = \frac{\sum_{j=1}^{m} (2j - m - 1)\,c_{(j)}}{m \sum_{j=1}^{m} c_{(j)}} \in [0, 1]$$

Hard post-ranking constraints enforce `max_items_per_author`, `min_long_tail_share`, and a **Zero-PII Privacy Firewall** (`strict_firewall` / `anonymize_all`).

---

## 5. Academic References

1. **Chen, L., Zhang, G., & Zhou, E. (2018).** *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity.* NeurIPS 2018.
2. **Steck, H. (2018).** *Calibrated Recommendations.* Proceedings of the 12th ACM Conference on Recommender Systems (RecSys '18).
3. **Schnabel, T., Swaminathan, A., Singh, A., Chandak, N., & Joachims, T. (2016).** *Recommendations as Treatments: Debiasing Learning and Evaluation.* ICML 2016.
4. **Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010).** *A Contextual-Bandit Approach to Personalized News Article Recommendation.* WWW 2010.
5. **Carbonell, J., & Goldstein, J. (1998).** *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* ACM SIGIR 1998.
