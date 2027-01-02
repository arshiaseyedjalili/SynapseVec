<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/synapsevec-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/synapsevec-logo-light.svg" />
    <img alt="SynapseVec — Controllable 12D Mental-Space & Frontier AI Recommendation Engine" src="./assets/synapsevec-logo-light.svg" width="580" />
  </picture>

  <br /><br />
  <img src="./assets/synapsevec-hero-banner.jpg" width="100%" alt="SynapseVec — 12-Dimensional Geodesic Mental-Space Architecture" />

  <h3>Controllable 12-Dimensional Latent Mental-Space &amp; Frontier Multi-Objective AI Recommendation Engine</h3>
  <p><em>Fast Greedy MAP DPP · Steck KL Calibration · Counterfactual IPS/SNIPS Debiasing · 12D LinUCB Contextual Bandit · Full Input &amp; Output Policy Governance</em></p>

  <p>
    <strong>English</strong> &nbsp;|&nbsp; <a href="./README.fa.md"><strong>فارسی (نسخه کامل مستندات فارسی)</strong></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/TypeScript-5.7-2563EB?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/Core-Zero%20LLM%20Dependency-059669?style=flat-square" alt="Zero LLM Dependency" />
    <img src="https://img.shields.io/badge/Tests-13%2F13%20Passing-059669?style=flat-square" alt="13/13 Tests Passing" />
    <img src="https://img.shields.io/badge/Latency-0.72ms%20P95-0F172A?style=flat-square" alt="0.72ms P95" />
    <img src="https://img.shields.io/badge/NDCG%405-0.9889-2563EB?style=flat-square" alt="NDCG@5 0.9889" />
    <img src="https://img.shields.io/badge/License-MIT-D97706?style=flat-square" alt="MIT License" />
  </p>
</div>

---

## Live Visual Intro Showcase

<p align="center">
  <img src="./assets/synapsevec-intro.gif" alt="SynapseVec Animated Product & Frontier Benchmark Walkthrough" width="100%" />
</p>

<p align="center">
  <sub>🎬 Full 1080p/720p H.264 Intro Video (30 fps): <a href="./assets/synapsevec-intro.mp4"><strong>Watch / Download <code>assets/synapsevec-intro.mp4</code></strong></a> &nbsp;·&nbsp; Interactive Studio: <code>npm start</code> → <code>http://localhost:4012</code></sub>
</p>

---

**SynapseVec** is a deterministic, sub-millisecond, **inference-time steerable AI recommendation and similarity engine** grounded in a unified **12-Dimensional Mental & Behavioral Space** $[0, 1]^{12}$.

Unlike opaque black-box recommenders optimized purely for historical click-through rate, SynapseVec fuses **peer-reviewed frontier RecSys algorithms** with an explicit **Dual Input & Output Control Plane** — giving engineers, researchers, and product teams live mathematical control over:
- **What enters the encoder (`input_control`):** real-time 12D axis steering multipliers, 5-modality signal fusion weights, exponential temporal decay half-lives, candidate allow/deny gates, and cold-start prior modes.
- **What leaves the ranker (`output_control`):** live solver selection (**Fast Greedy MAP DPP**, **Steck KL Calibration**, **Pareto Hybrid**, **Greedy MMR**), counterfactual IPS popularity debiasing ($\eta$), online 12D LinUCB bandit exploration ($\alpha$), hard Exposure Gini creator caps, long-tail floors, Zero-PII Privacy Firewall modes, and response payload contracts.

---

## Scientific Edge — Frontier AI RecSys Stack

| Layer | Algorithm / Formulation | Scientific Reference | Live Control Knob |
| :--- | :--- | :--- | :--- |
| **Unified 12D Space** | Log-normalized behavioral telemetry + exponential semantic saturation + FNV-1a cold-start prior | Bounded $[0, 1]^{12}$ latent geometry | `input_control.dimension_weights`, `signal_fusion`, `cold_start_mode` |


---

## Contributing

Contributions are welcome! Start with a [good first issue](https://github.com/arshiaseyedjalili/SynapseVec/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22), read [CONTRIBUTING.md](CONTRIBUTING.md), and join [Discussions](https://github.com/arshiaseyedjalili/SynapseVec/discussions). Comment on an issue to claim it before opening a pull request.
| **Spanning Diversity** | **Fast Greedy MAP Determinantal Point Process (DPP)** via incremental Cholesky ($\log\det L_S$) | Chen et al., *NeurIPS 2018* | `rerank_strategy: "dpp"`, `dpp_quality_beta` |
| **Distributional Calibration** | **Steck's Smoothed KL-Divergence** $C_{\text{KL}}(p \,\|\, \tilde{q}_S)$ across all 12 axes | Steck, *ACM RecSys 2018* | `rerank_strategy: "calibrated_kl"`, `calibration_gamma` |
| **Popularity Debiasing** | **Counterfactual Inverse Propensity Weighting (IPS)** + **SNIPS** off-policy estimator | Schnabel et al., *ICML 2016* | `popularity_debias_eta`, `min_long_tail_share` |
| **Online Exploration** | **12D Contextual Bandit (`LinUCB`)** with exact $O(d^2)$ Sherman–Morrison rank-1 updates | Li et al., *WWW 2010* | `bandit_exploration_alpha`, `POST /v1/bandit/feedback` |
| **Redundancy Control** | **Greedy Maximal Marginal Relevance (MMR)** + creator fatigue & hard per-author caps | Carbonell & Goldstein, *SIGIR 1998* | `relevance_lambda`, `max_items_per_author` |
| **Privacy & Fairness** | **Exposure Gini** tracking + **Zero-PII Privacy Firewall** (`strict_firewall` / `anonymize_all`) | Multi-sided fairness audit | `privacy_mode`, `response_contract` |

---

## Visual Architecture & Studio Gallery

### 1. Empirical Pareto Frontier & Dual Input/Output Control Governance
<p align="center">
  <img src="./assets/pareto-frontier-comparison.png" alt="SynapseVec Empirical 4-Strategy Pareto Frontier and Dual Input/Output Control Plane" width="100%" />
</p>

### 2. Interactive Swiss Scientific Monograph Studio — 12D Latent Geometry
<p align="center">
  <img src="./assets/synapsevec-workbench-preview.png" alt="SynapseVec 12D Mental Space Geometry Workbench" width="100%" />
</p>

### 3. Live Inference-Time Input & Output Control Plane (`Tab 3`)
<p align="center">
  <img src="./assets/studio-controllable-recsys.png" alt="SynapseVec Live Controllable RecSys Studio Tab 3" width="100%" />
</p>

### 4. End-to-End System Architecture Pipeline
<p align="center">
  <img src="./assets/architecture-diagram.svg" alt="SynapseVec System Architecture Pipeline" width="100%" />
</p>

---

## Specialized Engineering CLI (`synapsevec`)

[Try three CLI commands and compare their JSON output](docs/CLI_EXAMPLES.md).

<p align="center">
  <img src="./assets/cli-showcase.png" alt="SynapseVec Specialized CLI Terminal Showcase" width="100%" />
</p>

SynapseVec ships with a dedicated zero-dependency CLI (`src/cli/synapsevec.ts`, exposed via `"bin": { "synapsevec": "./dist/cli/synapsevec.js" }`) providing full shell-level control over both inputs and outputs plus `--json` pipeline output:

```bash
# Steer 12D input axes + Fast Greedy MAP DPP + hard 1/author Exposure Gini cap
npm run cli -- recommend --user usr_elena --strategy dpp --steer sleep_recovery=1.8,mindfulness_calm=1.6 --eta 0.6 --max-author 1 --k 5

# Apply a scientific preset across Posts, People & Activities in strict JSON mode
npm run cli -- recommend --user usr_elena --preset steck_strict_calibration --target all --privacy anonymize_all --json

# Project arbitrary free-text into the 12-Dimensional Mental Space [0, 1]^12
npm run cli -- encode-text "Morning 5K tempo run followed by deep-work open-source AI engineering"

# Side-by-side Cosine, Angular, Euclidean distance & top shared/divergent axes
npm run cli -- compare usr_elena usr_marcus

# Online 12D LinUCB Contextual Bandit feedback update + posterior trace check
npm run cli -- bandit feedback --entity post_101 --reward 1.0
npm run cli -- bandit state

# Deterministic k-Means++ 12D cohort discovery & 4-strategy Pareto benchmark
npm run cli -- cluster --k 3
npm run cli -- benchmark
```

> 📖 See **[`docs/CLI_REFERENCE.md`](./docs/CLI_REFERENCE.md)** for all 10 CLI commands, every Input/Output Control flag, and `--policy-file` JSON schema recipes.

---

## Verified Empirical Benchmarks (`npm run benchmark`)

Measured directly on the synthetic reference benchmark suite (Node.js 22+, TypeScript 5.7, zero external LLM calls, **13/13 automated tests passing**):

### Multi-Strategy Pareto Frontier Comparison

| Re-Ranking Strategy | NDCG@5 ↑ | ILD Diversity ↑ | Steck KL Calibration ↓ | Exposure Gini ↓ | DPP Log-Det Volume ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pareto_hybrid`** *(Default)* | **`0.9889`** | `0.1697` | `0.0330` | `0.1333` | `10.28` |
| **`dpp`** *(Fast Greedy MAP)* | `0.9537` | **`0.2151`** *(+27%)* | **`0.0328`** | `0.0667` | **`12.13`** |
| **`calibrated_kl`** *(Steck RecSys '18)* | **`0.9889`** | `0.1678` | `0.0334` | `0.0667` | `10.61` |
| **`mmr`** *(Greedy MMR)* | `0.9800` | `0.1696` | `0.0367` | **`0.0500`** | `10.79` |

### System Telemetry & Guarantees

- **SNIPS Counterfactual Off-Policy Utility:** **`0.9112`**
- **Mean Reciprocal Rank (MRR):** **`1.0000`**
- **12D Axis Coverage Ratio:** **`91.67%`** (`11 / 12` orthogonal axes surfaced)
- **Privacy Firewall PII Leaks:** **`0`** (strict CI-enforced zero-leakage gate)
- **Median / Tail Inference Latency:** **`0.553 ms` P50** · **`0.720 ms` P95** (`99.0%` L1 vector cache hit rate)

---

## Quick Start (Studio, SDK & REST API)

### 1. Launch Interactive Studio + REST API

```bash
npm install
npm start
```

Open **`http://localhost:4012`** (or `http://localhost:4012/?tab=detector` for the live Input/Output Control Plane):
- **Tab 1 — 12D Geometry:** Live 12-axis radar comparison, Cosine/Angular/Euclidean readouts, per-axis synergy attribution, and live free-text-to-12D projector.
- **Tab 2 — Cosine Matrix:** Cross-entity $N \times N$ similarity heatmap across Users, Posts, and Activities.
- **Tab 3 — Controllable RecSys:** Live **Input Control Plane** (axis steering sliders, presets, format gates) + **Output Control Plane** (`Pareto Hybrid / DPP / Steck KL / MMR`, $\gamma$, $\eta$, $\alpha$, creator cap, privacy firewall) + real-time Pareto metrics + **Copy API JSON**.
- **Tab 4 — Benchmarks & Pareto:** Live 4-strategy comparison table, SNIPS utility, Exposure Gini, and deterministic k-Means++ 12D cohorts.

### 2. Run Verification Suite

```bash
npm run typecheck   # Strict TypeScript check
npm run build       # Compile library & CLI binary to ./dist
npm test            # 13 automated tests (12D math, DPP, Steck KL, IPS/SNIPS, LinUCB, privacy, I/O controls, CLI)
npm run benchmark   # Live 4-strategy Pareto benchmark & k-Means++ clustering report
```

### 3. TypeScript SDK — Full Input & Output Control Example

```ts
import { createSampleDataset, recommendControlled, sharedContextualBandit, encodePost } from 'synapsevec';

const dataset = createSampleDataset();
const user = dataset.users[0];

const res = recommendControlled(user, dataset, {
  target: 'all',
  // CONTROL INPUTS: steer 12D axes, decay windows, signal fusion & candidate gates
  input_control: {
    dimension_weights: { sleep_recovery: 1.8, mindfulness_calm: 1.5, physical_vitality: 0.7 },
    temporal_decay: { session_half_life_min: 30, negative_feedback_half_life_days: 10 },
    candidate_filters: { allowed_formats: ['reflection', 'audio', 'task_log'], max_age_days: 14 },
    cold_start_mode: 'deterministic_fnv1a',
  },
  // CONTROL OUTPUTS: pick frontier algorithm, Pareto sliders, fairness caps & payload contract
  output_control: {
    rerank_strategy: 'dpp', // 'pareto_hybrid' | 'dpp' | 'calibrated_kl' | 'mmr'
    objectives: {
      dpp_quality_beta: 2.0,
      calibration_gamma: 0.35,
      popularity_debias_eta: 0.65,
      bandit_exploration_alpha: 0.30,
    },
    constraints: { limit: 6, max_items_per_author: 1, min_long_tail_share: 0.35 },
    privacy_mode: 'strict_firewall', // or 'anonymize_all'
    response_contract: { include_vectors: false, include_pareto_metrics: true, include_control_audit: true },
  },
});

console.log(res.pareto_metrics, res.control_audit);

// Online 12D LinUCB Contextual Bandit feedback update (exact O(d^2) Sherman-Morrison)
if (res.posts?.[0]) {
  sharedContextualBandit.recordReward(encodePost(res.posts[0].post), 1.0);
}
```

### 4. REST API Control Surface

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/recommend/controlled` | **Flagship steerable endpoint** accepting full `input_control`, `output_control`, and `preset_id` |
| `GET` / `PUT` | `/v1/control/policy` | Inspect or hot-update the global default Input & Output Control Policy live |
| `GET` | `/v1/control/presets` | Retrieve all 5 built-in scientific presets (`pareto_research_default`, `dpp_maximum_diversity`, `steck_strict_calibration`, `counterfactual_fairness`, `recovery_and_wellbeing`) |
| `POST` / `GET` | `/v1/bandit/feedback` · `/v1/bandit/state` | Feed online LinUCB rewards & inspect posterior uncertainty trace / $\boldsymbol{\theta}$ weights |
| `POST` / `GET` | `/v1/encode/text` · `/v1/encode/user/:id` | Project text or users into $[0, 1]^{12}$ |
| `POST` / `GET` | `/v1/similarity/compare` · `/v1/similarity/matrix` | Side-by-side 12D attribution & $N \times N$ cross-entity cosine heatmap |
| `GET` | `/v1/detect/posts` · `/people` · `/activities` | Direct detection endpoints for posts, privacy-verified peers, and balance-aware activities |
| `POST` | `/v1/events` | Stream live behavioral events (`LIKED_POST`, `NOT_INTERESTED`, `LOGGED_SLEEP`, `COMPLETED_ACTIVITY`) |
| `GET` | `/v1/clusters?k=3` · `/v1/benchmark` | Deterministic k-Means++ 12D cohorts & live 4-strategy Pareto benchmark suite |

---

## Complete Documentation (English & فارسی)

- **[`docs/CONTROL_AND_USAGE_GUIDE.md`](./docs/CONTROL_AND_USAGE_GUIDE.md)** — Exhaustive Input & Output Control Plane handbook, every parameter & valid bound, all 5 presets, SDK recipes, and `curl` examples.
- **[`docs/CLI_REFERENCE.md`](./docs/CLI_REFERENCE.md)** — Complete engineering CLI handbook (`synapsevec`) with every command, flag, `--policy-file` schema, and shell recipes.
- **[`docs/MATHEMATICAL_SPECIFICATION.md`](./docs/MATHEMATICAL_SPECIFICATION.md)** — Formal equations for 12D encoding, Fast Greedy MAP DPP, Steck KL Calibration, IPS/SNIPS Debiasing, Sherman–Morrison LinUCB, Exposure Gini, and academic citations.
- **[`README.fa.md`](./README.fa.md)** — نسخه کامل فارسی معرفی، معماری علمی، بنچمارک‌ها، تصاویر، ویدیو اینترو و راهنمای CLI.
- **[`docs/CONTROL_AND_USAGE_GUIDE.fa.md`](./docs/CONTROL_AND_USAGE_GUIDE.fa.md)** — راهنمای جامع و دقیق فارسی کنترل ورودی‌ها، کنترل خروجی‌ها، پریست‌ها، SDK، REST API و CLI.

---

## Citation

```bibtex
@software{seyedjalili2026synapsevec,
  author  = {Seyedjalili, Arshia},
  title   = {SynapseVec: A Controllable 12-Dimensional Mental-Space and Frontier Multi-Objective AI Recommendation Engine},
  year    = {2026},
  version = {2.0.0},
  license = {MIT}
}
```
