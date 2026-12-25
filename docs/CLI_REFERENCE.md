# SynapseVec CLI Reference (`synapsevec`)

The **`synapsevec`** CLI is a specialized, zero-external-LLM engineering command-line interface for inspecting, steering, benchmarking, and automating the **12-Dimensional Mental Space & Frontier Controllable AI Recommendation Engine**.

Every Input Control Plane parameter (`dimension_weights`, candidate format/tag/age gates, temporal decay half-lives, cold-start prior modes, JSON policy files) and every Output Control Plane parameter (`rerank_strategy`, DPP $\beta$, Steck KL $\gamma$, IPS $\eta$, LinUCB $\alpha$, creator exposure caps, long-tail floors, privacy firewall modes, `--json` piping) is directly controllable from your shell.

---

## 1. Installation & Invocation

### Local Workspace (via `npm`)

```bash
npm install
npm run cli -- help
```

### Compiled Binary / Global Link

```bash
npm run build
npm link          # installs `synapsevec` globally from ./dist/cli/synapsevec.js
synapsevec help
```

> **Windows PowerShell note:** Use `npm.cmd run cli -- <command>` if PowerShell execution policy restricts `npm.ps1`.

---

## 2. Command Reference

| Command | Syntax | Description |
| :--- | :--- | :--- |
| **`recommend`** | `synapsevec recommend [flags]` | Run the full Input/Output controlled frontier recommendation pipeline across `posts`, `people`, `activities`, or `all`. |
| **`encode-text`** | `synapsevec encode-text "<text>" [--json]` | Project any free-text caption, query, or journal note into $[0, 1]^{12}$ with visual ASCII bars and top axes. |
| **`encode-user`** | `synapsevec encode-user <userId\|handle> [--steer ...] [--cold-start ...] [--json]` | Encode a user's multi-modal telemetry, posts, and bio into $[0, 1]^{12}$ and classify their mental archetype. |
| **`compare`** | `synapsevec compare <userA> <userB> [--json]` | Compute side-by-side Cosine, Angular, Euclidean, and L2 distances plus top shared synergy axes and divergent axes. |
| **`matrix`** | `synapsevec matrix [--json]` | Compute and render the symmetric $N \times N$ cross-entity Cosine Similarity Matrix across Users, Posts, and Activities. |
| **`bandit`** | `synapsevec bandit <state\|feedback> [--entity post_101] [--reward 1.0] [--json]` | Inspect online 12D LinUCB posterior uncertainty trace or submit live rank-1 Sherman–Morrison reward updates. |
| **`cluster`** | `synapsevec cluster [--k 3] [--json]` | Run deterministic k-Means++ clustering in 12D mental space with intra-cluster cosine cohesion readouts. |
| **`benchmark`** | `synapsevec benchmark [--json]` | Execute the 4-strategy Pareto benchmark (`pareto_hybrid`, `dpp`, `calibrated_kl`, `mmr`), SNIPS utility, P95 latency, and privacy audit. |
| **`presets`** | `synapsevec presets [--json]` | List all 5 built-in scientific Input/Output Control presets with their hyperparameters. |
| **`serve`** | `synapsevec serve [--port 4012]` | Launch the Express REST API and Interactive Swiss Scientific Monograph Studio (`http://localhost:4012`). |

---

## 3. Complete Flag Reference (`recommend` & `encode-user`)

### Input Control Plane Flags (Pre-Ranking Governance)

| Flag | Format / Range | Maps To | Description |
| :--- | :--- | :--- | :--- |
| `--user` | `<userId \| @handle>` | Target user | Selects the user profile (e.g., `usr_elena`, `@elena_runs_ai`). |
| `--steer` | `axis1=w1,axis2=w2` (`[0..3]`) | `input_control.dimension_weights` | Real-time 12D axis multipliers applied at inference time without retraining. |
| `--formats` | `f1,f2` | `candidate_filters.allowed_formats` | Allowlist formats (`post`, `reel`, `task_log`, `reflection`, `audio`). |
| `--exclude-formats` | `f1,f2` | `candidate_filters.excluded_formats` | Denylist formats before scoring. |
| `--tags` | `t1,t2` | `candidate_filters.required_tags` | Require candidates to contain at least one listed tag. |
| `--exclude-tags` | `t1,t2` | `candidate_filters.excluded_tags` | Hard-exclude candidates matching any listed tag. |
| `--max-age` | `<days>` | `candidate_filters.max_age_days` | Exclude posts older than $N$ days. |
| `--include-followed` | boolean flag | `exclude_already_followed: false` | Include already-followed accounts in peer affinity detection. |
| `--session-hl` | `<minutes>` (`[5..1440]`) | `temporal_decay.session_half_life_min` | Exponential decay half-life for recent session intent. |
| `--neg-hl` | `<days>` (`[0.5..90]`) | `temporal_decay.negative_feedback_half_life_days` | Exponential decay half-life for soft negative feedback (`NOT_INTERESTED`). |
| `--cold-start` | `deterministic_fnv1a \| uniform_prior \| strict_zero` | `input_control.cold_start_mode` | Governs latent vector initialization for sparse/new users. |
| `--policy-file` | `<path.json>` | Unified policy | Loads `{ preset_id, input_control, output_control }` from JSON; CLI flags override file fields. |

### Output Control Plane Flags (Post-Ranking & Frontier Optimization)

| Flag | Format / Range | Maps To | Description |
| :--- | :--- | :--- | :--- |
| `--preset` | `<preset_id>` | `preset_id` | Applies one of the 5 scientific presets (see `synapsevec presets`). |
| `--strategy` | `pareto_hybrid \| dpp \| calibrated_kl \| mmr` | `output_control.rerank_strategy` | Selects the exact frontier re-ranking algorithm. |
| `--target` | `posts \| people \| activities \| all` | `target` | Output entity scope (default: `posts`). |
| `--lambda` | `[0.2..0.98]` | `objectives.relevance_lambda` | Relevance vs. semantic redundancy trade-off (`mmr` / `pareto_hybrid`). |
| `--beta` | `[0.5..6.0]` | `objectives.dpp_quality_beta` | Quality temperature $\beta$ in the DPP kernel $L_{ij} = \exp(\beta r_i)\phi_i^\top\phi_j\exp(\beta r_j)$. |
| `--gamma` | `[0.0..0.85]` | `objectives.calibration_gamma` | Steck smoothed KL-divergence calibration weight $\gamma$. |
| `--eta` | `[0.0..1.0]` | `objectives.popularity_debias_eta` | Counterfactual IPS popularity debiasing exponent $\eta$. |
| `--alpha` | `[0.0..1.5]` | `objectives.bandit_exploration_alpha` | Online 12D LinUCB epistemic exploration multiplier $\alpha$. |
| `--limit`, `--k` | `[1..200]` | `constraints.limit` | Maximum output items returned (default: `6`). |
| `--max-author` | `[1..50]` | `constraints.max_items_per_author` | Hard cap per creator to minimize Exposure Gini. |
| `--min-long-tail` | `[0.0..0.6]` | `constraints.min_long_tail_share` | Minimum guaranteed long-tail creator share floor. |
| `--min-score` | `[0.0..0.95]` | `constraints.min_score_threshold` | Minimum calibrated score floor. |
| `--privacy` | `strict_firewall \| anonymize_all` | `output_control.privacy_mode` | Zero-PII privacy firewall mode for peer affinity detection. |
| `--json` | boolean flag | Output format | Emits strict machine-readable JSON for pipelines, `jq`, and CI assertions. |

---

## 4. Valid 12D Mental Space Axis Keys (`--steer`)

```text
physical_vitality      sleep_recovery        mindfulness_calm       social_connection
creative_expression    intellectual_focus    emotional_openness     stress_resilience
habit_consistency      nature_outdoors       purpose_meaning        tech_innovation
```

---

## 5. Policy JSON File Schema (`--policy-file`)

Create a reusable policy file (e.g., `wellbeing-policy.json`):

```json
{
  "preset_id": "recovery_and_wellbeing",
  "input_control": {
    "dimension_weights": {
      "sleep_recovery": 1.9,
      "mindfulness_calm": 1.6,
      "physical_vitality": 0.7
    },
    "candidate_filters": {
      "allowed_formats": ["reflection", "audio", "task_log"],
      "max_age_days": 14
    }
  },
  "output_control": {
    "rerank_strategy": "dpp",
    "objectives": {
      "dpp_quality_beta": 2.0,
      "calibration_gamma": 0.35,
      "popularity_debias_eta": 0.6,
      "bandit_exploration_alpha": 0.25
    },
    "constraints": {
      "limit": 5,
      "max_items_per_author": 1,
      "min_long_tail_share": 0.35
    },
    "privacy_mode": "strict_firewall"
  }
}
```

Execute with per-run overrides:

```bash
synapsevec recommend --user usr_elena --policy-file ./wellbeing-policy.json --k 4 --json
```

---

## 6. High-Craft Shell Recipes

```bash
# 1. Echo-chamber breaking via Fast Greedy MAP DPP + hard 1/author Exposure Gini cap
synapsevec recommend --user usr_elena --strategy dpp --beta 1.8 --eta 0.65 --max-author 1 --k 5

# 2. Strict Steck KL calibration across Posts, People & Activities in JSON for downstream CI
synapsevec recommend --user usr_elena --preset steck_strict_calibration --target all --privacy anonymize_all --json

# 3. Real-time free-text projection into [0, 1]^12
synapsevec encode-text "Evening 4-7-8 breathwork and neuroscience reading for REM sleep recovery"

# 4. Pairwise behavioral synergy & divergence analysis
synapsevec compare usr_elena usr_marcus

# 5. Live 12D LinUCB online bandit reward feedback & posterior trace inspection
synapsevec bandit feedback --entity post_101 --reward 1.0
synapsevec bandit state --json

# 6. Full 4-strategy Pareto benchmark & privacy firewall audit
synapsevec benchmark
```
