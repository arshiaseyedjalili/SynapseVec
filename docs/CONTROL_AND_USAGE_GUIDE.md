# SynapseVec — Complete Input & Output Control & Integration Guide

SynapseVec is engineered as a **glass-box, inference-time steerable AI recommendation service**. Rather than acting as an opaque black-box ranker, every recommendation call exposes two symmetrical, schema-validated governance planes:

1. **`input_control`** — Governs **what enters** the 12-Dimensional Mental Space Encoder, how multi-modal signals fuse, how fast behavioral history decays, how cold-start users are initialized, and which candidates pass pre-ranking gates.
2. **`output_control`** — Governs **what leaves** the frontier re-ranker: the exact mathematical optimization algorithm (`pareto_hybrid`, `dpp`, `calibrated_kl`, `mmr`), Pareto multi-objective sliders, counterfactual popularity debiasing ($\eta$), online LinUCB bandit exploration ($\alpha$), hard creator/long-tail fairness caps, privacy firewall strictness, and response payload shape.

Every controlled request automatically returns a **`control_audit`** trace listing any safely clamped values, active dimension overrides, and pre-ranking filter counts, plus live **`pareto_metrics`** (`calibration_kl_divergence`, `dpp_log_det_volume`, `intra_list_diversity_ild`, `exposure_gini`, `long_tail_share`).

---

## 1. Controlling Inputs (`input_control`)

| Field | Type & Bounds | Purpose |
| :--- | :--- | :--- |
| `dimension_weights` | `Partial<Record<MentalDimensionKey, number>>` (`[0.0, 3.0]`) | Real-time axis multipliers applied to the user's 12D vector without retraining. Example: `{ sleep_recovery: 1.9, physical_vitality: 0.4 }` steers the ranker toward restorative recovery immediately. |
| `signal_fusion.telemetry_weight` | `number` (`[0.0, 2.5]`) | Scales cumulative behavioral telemetry contribution. Set `0` to ignore historical telemetry and rely strictly on posts/bio/session. |
| `signal_fusion.posts_weight` | `number` (`[0.0, 2.5]`) | Scales semantic aggregation from authored posts. |
| `signal_fusion.activities_weight` | `number` (`[0.0, 2.5]`) | Scales completed activity history contribution. |
| `signal_fusion.bio_weight` | `number` (`[0.0, 2.5]`) | Scales profile bio & handle semantic signals. |
| `signal_fusion.session_intent_weight` | `number` (`[0.0, 2.5]`) | Scales short-term session intent vector boost. |
| `temporal_decay.session_half_life_min` | `number` (`[5, 1440]`) | Exponential half-life (minutes) for recent positive session clicks/completions (default `45`). |
| `temporal_decay.negative_feedback_half_life_days` | `number` (`[0.5, 90]`) | Exponential half-life (days) for soft negative feedback (`NOT_INTERESTED`, default `7`). |
| `candidate_filters.allowed_formats` | `PostFormat[]` | Allowlist formats (`post`, `reel`, `task_log`, `reflection`, `audio`). |
| `candidate_filters.excluded_formats` | `PostFormat[]` | Denylist formats before scoring. |
| `candidate_filters.required_tags` | `string[]` | Require at least one matching tag. |
| `candidate_filters.excluded_tags` | `string[]` | Hard-exclude items containing any listed tag. |
| `candidate_filters.excluded_author_ids` | `string[]` | Hard-exclude specific creators before scoring. |
| `candidate_filters.max_age_days` | `number \| null` | Exclude posts older than $N$ days. |
| `candidate_filters.min_engagement` | `number` (`[0, 100000]`) | Minimum total engagement threshold (`likes + comments + gifts`). |
| `candidate_filters.exclude_already_followed` | `boolean` | Controls whether peer affinity excludes existing social edges. |
| `cold_start_mode` | `'deterministic_fnv1a' \| 'uniform_prior' \| 'strict_zero'` | Governs latent prior initialization for sparse/new users. |

---

## 2. Controlling Outputs (`output_control`)

| Field | Type & Bounds | Purpose |
| :--- | :--- | :--- |
| `rerank_strategy` | `'pareto_hybrid' \| 'dpp' \| 'calibrated_kl' \| 'mmr'` | Selects the frontier re-ranking solver live per request. |
| `objectives.relevance_lambda` | `number` (`[0.2, 0.98]`) | Relevance vs. semantic redundancy trade-off in `mmr` and `pareto_hybrid`. |
| `objectives.dpp_quality_beta` | `number` (`[0.5, 6.0]`) | Quality temperature $\beta$ in DPP kernel $L_{ij} = \exp(\beta r_i)\,\phi_i^\top \phi_j\,\exp(\beta r_j)$. Lower $\beta$ emphasizes spanning volume diversity; higher $\beta$ emphasizes top relevance. |
| `objectives.calibration_gamma` | `number` (`[0.0, 0.85]`) | Steck KL-divergence calibration penalty $\gamma$. Higher $\gamma$ enforces tighter proportional fidelity to the user's 12D distribution. |
| `objectives.popularity_debias_eta` | `number` (`[0.0, 1.0]`) | Counterfactual Inverse Propensity Weighting exponent $\eta$. `0.0` = raw popularity; `0.8–1.0` = aggressive long-tail lift. |
| `objectives.bandit_exploration_alpha` | `number` (`[0.0, 1.5]`) | 12D LinUCB epistemic uncertainty multiplier $\alpha \sqrt{x^\top A^{-1} x}$ for serendipity/curiosity exploration. |
| `objectives.wellbeing_multiplier` | `number` (`[0.0, 2.0]`) | Scales constructive wellness & reflection outcome lift. |
| `objectives.freshness_multiplier` | `number` (`[0.0, 2.0]`) | Scales temporal recency decay score. |
| `constraints.limit` | `integer` (`[1, 200]`) | Maximum items returned per target. |
| `constraints.min_score_threshold` | `number` (`[0.0, 0.95]`) | Minimum calibrated score floor; drops weak candidates. |
| `constraints.max_items_per_author` | `integer` (`[1, 50]`) | Hard exposure cap per creator to guarantee low Exposure Gini. |
| `constraints.min_long_tail_share` | `number` (`[0.0, 0.6]`) | Guaranteed minimum fraction of output slots reserved for long-tail creators. |
| `constraints.creator_fatigue_penalty` | `number` (`[0.0, 0.35]`) | Incremental penalty per repeated creator appearance. |
| `constraints.exploration_split` | `{ core, related, exploration }` | Normalized tier assignment ratio (default `0.70 / 0.20 / 0.10`). |
| `privacy_mode` | `'strict_firewall' \| 'anonymize_all'` | `strict_firewall` masks `is_private` profiles with zero PII; `anonymize_all` anonymizes every peer in the output. |
| `response_contract` | `{ include_vectors, include_score_breakdown, include_explanations, include_pareto_metrics, include_control_audit }` | Shapes exact response payload size for mobile/edge bandwidth optimization vs. full research observability. |

---

## 3. Built-In Research Policy Presets

Pass `"preset_id"` to instantly configure both input and output planes (and optionally layer per-field overrides on top):

1. **`pareto_research_default`** — Jointly optimizes 12D relevance, DPP/MMR diversity, Steck KL calibration ($\gamma = 0.28$), moderate IPS debiasing ($\eta = 0.35$), and LinUCB exploration ($\alpha = 0.22$).
2. **`dpp_maximum_diversity`** — Exact Fast Greedy MAP DPP (`dpp`) with $\alpha = 0.45$, max 1 item/author, and 35% long-tail floor for maximum echo-chamber breaking.
3. **`steck_strict_calibration`** — Minimizes Steck smoothed KL divergence ($\gamma = 0.62$) to preserve exact proportional 12D user interest balance.
4. **`counterfactual_fairness`** — Aggressive Inverse Propensity Debiasing ($\eta = 0.80$), max 1 item/author, and 45% long-tail share floor to drive Exposure Gini toward zero.
5. **`recovery_and_wellbeing`** — Steers input axes (`sleep_recovery × 1.85`, `mindfulness_calm × 1.65`, `stress_resilience × 1.60`) and boosts output `wellbeing_multiplier = 1.85`.

---

## 4. Production Usage Recipes

### A. TypeScript SDK — Full Per-Request Input & Output Steering

```ts
import {
  createSampleDataset,
  recommendControlled,
  ContextualLinUCBBandit,
  encodePost,
} from 'synapsevec';

const dataset = createSampleDataset();
const user = dataset.users[0];
const bandit = new ContextualLinUCBBandit(1.0);

// Steer BOTH input encoding and output optimization in a single call
const response = recommendControlled(user, dataset, {
  target: 'all',
  preset_id: 'pareto_research_default',
  input_control: {
    dimension_weights: {
      sleep_recovery: 1.75,
      mindfulness_calm: 1.5,
      tech_innovation: 1.2,
    },
    temporal_decay: {
      session_half_life_min: 30,
      negative_feedback_half_life_days: 14,
    },
    candidate_filters: {
      excluded_formats: ['reel'],
      max_age_days: 10,
      exclude_already_followed: false,
    },
  },
  output_control: {
    rerank_strategy: 'dpp',
    objectives: {
      dpp_quality_beta: 2.0,
      popularity_debias_eta: 0.65,
      bandit_exploration_alpha: 0.35,
    },
    constraints: {
      limit: 6,
      max_items_per_author: 1,
      min_long_tail_share: 0.33,
    },
    privacy_mode: 'strict_firewall',
    response_contract: {
      include_vectors: false, // lean payload for mobile clients
      include_score_breakdown: true,
      include_explanations: true,
      include_pareto_metrics: true,
      include_control_audit: true,
    },
  },
  bandit,
});

console.log(response.pareto_metrics);
// => { strategy_used: 'dpp', dpp_log_det_volume, calibration_kl_divergence, intra_list_diversity_ild, exposure_gini, ... }

// Close the online learning loop when the user engages with a recommended post
const topPost = response.posts?.[0]?.post;
if (topPost) {
  bandit.recordReward(encodePost(topPost), 1.0);
}
```

### B. REST API — Controlled Recommendation (`POST /v1/recommend/controlled`)

```bash
curl -X POST http://localhost:4012/v1/recommend/controlled \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "usr_elena",
    "target": "posts",
    "input_control": {
      "dimension_weights": { "sleep_recovery": 1.8, "mindfulness_calm": 1.6 },
      "candidate_filters": { "allowed_formats": ["reflection", "audio", "task_log"] }
    },
    "output_control": {
      "rerank_strategy": "calibrated_kl",
      "objectives": {
        "calibration_gamma": 0.55,
        "popularity_debias_eta": 0.5,
        "bandit_exploration_alpha": 0.25
      },
      "constraints": {
        "limit": 5,
        "max_items_per_author": 1,
        "min_long_tail_share": 0.4
      },
      "response_contract": {
        "include_vectors": false,
        "include_pareto_metrics": true,
        "include_control_audit": true
      }
    }
  }'
```

### C. Global Hot-Reload Policy Update (`PUT /v1/control/policy`)

```bash
curl -X PUT http://localhost:4012/v1/control/policy \
  -H "Content-Type: application/json" \
  -d '{
    "preset_id": "counterfactual_fairness",
    "output_control": {
      "constraints": { "max_items_per_author": 1 }
    }
  }'
```

### D. Online Contextual Bandit Reward Feedback (`POST /v1/bandit/feedback`)

```bash
curl -X POST http://localhost:4012/v1/bandit/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "entity_type": "post",
    "entity_id": "post_101",
    "reward": 1.0
  }'
```
