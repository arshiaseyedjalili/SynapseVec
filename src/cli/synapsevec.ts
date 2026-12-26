#!/usr/bin/env node
/**
 * SynapseVec — Specialized Engineering CLI (`synapsevec`)
 *
 * Full command-line control over BOTH Input Governance (`--steer`, `--formats`,
 * `--tags`, `--cold-start`, `--policy-file`) AND Output Governance (`--strategy`,
 * `--gamma`, `--eta`, `--alpha`, `--lambda`, `--beta`, `--max-author`,
 * `--min-long-tail`, `--privacy`, `--json`) for the 12D Mental-Space Frontier Engine.
 */

import { SAMPLE_RELEVANCE } from '../data/sampleDataset';
import fs from 'fs';
import path from 'path';
import {
  clusterMentalSpace,
  compareEntities,
  computePairwiseSimilarityMatrix,
  createSampleDataset,
  DeepPartialInputControl,
  DeepPartialOutputControl,
  DIMENSION_KEYS,
  DIMENSION_META_BY_KEY,
  encodeActivity,
  encodePost,
  encodeTextQuery,
  encodeUserMentalSpace,
  ENGINE_VERSION,
  getTopDimensions,
  MentalDimensionKey,
  MentalSpaceVector,
  POLICY_PRESETS,
  PostFormat,
  recommendControlled,
  RerankStrategy,
  runOfflineBenchmark,
  sharedContextualBandit,
  classifyMentalArchetype,
  ColdStartMode,
  PrivacyMode,
} from '../index';

const C = {
  reset: '\x1b[0m',
  bold: '\x1b[1m',
  dim: '\x1b[2m',
  blue: '\x1b[34m',
  cyan: '\x1b[36m',
  green: '\x1b[32m',
  amber: '\x1b[33m',
  red: '\x1b[31m',
};

function bar(val: number, width = 20): string {
  const filled = Math.max(0, Math.min(width, Math.round(val * width)));
  return '█'.repeat(filled) + '░'.repeat(width - filled);
}

function parseFlags(argv: string[]): { positional: string[]; flags: Record<string, string | boolean> } {
  const positional: string[] = [];
  const flags: Record<string, string | boolean> = {};
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (tok.startsWith('--')) {
      const eq = tok.indexOf('=');
      if (eq > 0) {
        flags[tok.slice(2, eq)] = tok.slice(eq + 1);
      } else {
        const key = tok.slice(2);
        const next = argv[i + 1];
        if (next && !next.startsWith('--')) {
          flags[key] = next;
          i++;
        } else {
          flags[key] = true;
        }
      }
    } else {
      positional.push(tok);
    }
  }
  return { positional, flags };
}

function parseSteerMap(raw?: string | boolean): Partial<Record<MentalDimensionKey, number>> | undefined {
  if (typeof raw !== 'string' || !raw.trim()) return undefined;
  const out: Partial<Record<MentalDimensionKey, number>> = {};
  for (const part of raw.split(',')) {
    const [kRaw, vRaw] = part.split('=').map((s) => s.trim());
    const num = Number(vRaw);
    if (kRaw && Number.isFinite(num) && (DIMENSION_KEYS as readonly string[]).includes(kRaw)) {
      out[kRaw as MentalDimensionKey] = num;
    }
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function parseCsv(raw?: string | boolean): string[] | undefined {
  if (typeof raw !== 'string' || !raw.trim()) return undefined;
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

function printVectorBars(vec: MentalSpaceVector): void {
  const rows = DIMENSION_KEYS.map((k) => ({
    key: k,
    label: DIMENSION_META_BY_KEY[k].shortLabel.padEnd(13),
    val: vec[k] || 0,
  })).sort((a, b) => b.val - a.val);

  for (const r of rows) {
    const col = r.val >= 0.75 ? C.blue : r.val >= 0.5 ? C.green : C.dim;
    console.log(`  ${r.label} ${col}${bar(r.val, 24)}${C.reset}  ${r.val.toFixed(4)}  ${C.dim}(${r.key})${C.reset}`);
  }
}

function printHelp(): void {
  console.log(`
${C.bold}${C.blue}SynapseVec CLI${C.reset} ${C.dim}(${ENGINE_VERSION} · Controllable 12D Mental-Space & Frontier AI RecSys)${C.reset}

${C.bold}USAGE${C.reset}
  synapsevec <command> [options]

${C.bold}COMMANDS${C.reset}
  ${C.blue}recommend${C.reset}                  Steerable recommendations with full Input & Output Control
  ${C.blue}encode-text${C.reset} "<text>"       Project any free-text caption or query into [0, 1]^12
  ${C.blue}encode-user${C.reset} <userId>       Encode a user profile + posts + activities into 12D space
  ${C.blue}compare${C.reset} <userA> <userB>    Side-by-side Cosine, Angular, Euclidean & axis attribution
  ${C.blue}matrix${C.reset}                     Compute N x N cross-entity Cosine Similarity Matrix
  ${C.blue}bandit${C.reset} <state|feedback>    Inspect or update online 12D LinUCB Contextual Bandit
  ${C.blue}cluster${C.reset} [--k 3]            Deterministic k-Means++ behavioral cohort discovery
  ${C.blue}benchmark${C.reset}                  Run 4-strategy Pareto benchmark (NDCG@5, ILD, KL, SNIPS, Gini)
  ${C.blue}presets${C.reset}                    List all 5 built-in scientific Input/Output Control presets
  ${C.blue}serve${C.reset} [--port 4012]        Start REST API + Interactive Swiss Scientific Monograph Studio

${C.bold}KEY INPUT CONTROL FLAGS${C.reset} (for ${C.cyan}recommend${C.reset} / ${C.cyan}encode-user${C.reset})
  --steer k=v,k2=v2          Axis steering multipliers in [0..3], e.g. sleep_recovery=1.8
  --formats f1,f2            Allowlist formats: post,reel,task_log,reflection,audio
  --exclude-formats f1,f2    Denylist formats before scoring
  --tags t1,t2               Require matching tags before ranking
  --exclude-tags t1,t2       Exclude matching tags before ranking
  --max-age <days>           Exclude posts older than N days
  --session-hl <minutes>     Session intent decay half-life [5..1440]
  --neg-hl <days>            Negative feedback decay half-life [0.5..90]
  --cold-start <mode>        deterministic_fnv1a | uniform_prior | strict_zero
  --policy-file <path.json>  Load unified { input_control, output_control } JSON file

${C.bold}KEY OUTPUT CONTROL FLAGS${C.reset} (for ${C.cyan}recommend${C.reset})
  --preset <id>              Apply scientific preset (see: synapsevec presets)
  --strategy <name>          pareto_hybrid | dpp | calibrated_kl | mmr
  --target <scope>           posts | people | activities | all (default: posts)
  --lambda <0.2..0.98>       MMR / Hybrid relevance-diversity balance
  --beta <0.5..6.0>          DPP quality kernel temperature exp(beta * score)
  --gamma <0..0.85>          Steck smoothed KL-divergence calibration penalty
  --eta <0..1.0>             Counterfactual IPS popularity debiasing exponent
  --alpha <0..1.5>           12D LinUCB epistemic exploration multiplier
  --limit, --k <1..200>      Max output items (default: 6)
  --max-author <1..50>       Hard cap per creator to minimize Exposure Gini
  --min-long-tail <0..0.6>   Minimum long-tail share floor
  --min-score <0..0.95>      Minimum calibrated relevance score floor
  --privacy <mode>           strict_firewall | anonymize_all
  --json                     Emit strict machine-readable JSON output

${C.bold}EXAMPLES${C.reset}
  synapsevec recommend --user usr_elena --strategy dpp --steer sleep_recovery=1.8 --max-author 1
  synapsevec recommend --user usr_elena --preset steck_strict_calibration --target all --json
  synapsevec encode-text "Morning 5K tempo run and deep-work AI engineering"
  synapsevec compare usr_elena usr_marcus
  synapsevec benchmark
`);
}

export async function runCli(argv: string[]): Promise<number> {
  const { positional, flags } = parseFlags(argv);
  const cmd = (positional[0] || 'help').toLowerCase();
  const asJson = Boolean(flags.json);
  const ds = createSampleDataset();

  const findUser = (id?: string | boolean) => {
    const clean = typeof id === 'string' ? id : '';
    return (
      ds.users.find((u) => u.id === clean || u.handle.toLowerCase() === clean.toLowerCase()) ||
      ds.users[0]
    );
  };

  if (cmd === 'help' || cmd === '--help' || cmd === '-h' || flags.help) {
    printHelp();
    return 0;
  }

  if (cmd === 'presets') {
    if (asJson) {
      console.log(JSON.stringify(POLICY_PRESETS, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}SynapseVec · Scientific Input/Output Control Presets (${POLICY_PRESETS.length})${C.reset}\n`);
    for (const p of POLICY_PRESETS) {
      const oc = p.policy.output_control;
      console.log(`  ${C.bold}${p.preset_id}${C.reset}  ${C.dim}— ${p.name}${C.reset}`);
      console.log(`    ${p.description}`);
      console.log(
        `    ${C.green}strategy=${oc.rerank_strategy}${C.reset}  gamma=${oc.objectives.calibration_gamma}  eta=${oc.objectives.popularity_debias_eta}  alpha=${oc.objectives.bandit_exploration_alpha}  maxAuthor=${oc.constraints.max_items_per_author}\n`
      );
    }
    return 0;
  }

  if (cmd === 'encode-text') {
    const text = positional.slice(1).join(' ').trim() || String(flags.text || '');
    if (!text) {
      console.error('Error: provide text to encode, e.g. synapsevec encode-text "Morning 5K run"');
      return 1;
    }
    const vec = encodeTextQuery(text);
    const top = getTopDimensions(vec, 4);
    if (asJson) {
      console.log(JSON.stringify({ text, vector: vec, top_dimensions: top }, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}12D Mental Space Projection${C.reset} ${C.dim}("${text}")${C.reset}\n`);
    printVectorBars(vec);
    console.log(`\n  ${C.bold}Top Axes:${C.reset} ${top.map((t) => `${t.meta.shortLabel} (${t.score.toFixed(2)})`).join(' · ')}\n`);
    return 0;
  }

  if (cmd === 'encode-user') {
    const user = findUser(positional[1] || flags.user);
    const steer = parseSteerMap(flags.steer);
    const coldStart = (typeof flags['cold-start'] === 'string'
      ? flags['cold-start']
      : 'deterministic_fnv1a') as ColdStartMode;
    const vec = encodeUserMentalSpace(
      user,
      ds.posts.filter((p) => p.author_id === user.id),
      [],
      undefined,
      undefined,
      {
        dimension_weights: steer || {},
        signal_fusion: {
          telemetry_weight: 1,
          posts_weight: 1,
          activities_weight: 1,
          bio_weight: 1,
          session_intent_weight: 1,
        },
        temporal_decay: { session_half_life_min: 45, negative_feedback_half_life_days: 7 },
        candidate_filters: {},
        cold_start_mode: coldStart,
      }
    );
    const arch = classifyMentalArchetype(user, vec);
    if (asJson) {
      console.log(JSON.stringify({ user_id: user.id, display_name: user.display_name, archetype: arch, vector: vec }, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}User 12D Profile:${C.reset} ${user.display_name} (${user.handle}) — ${C.green}${arch.archetype}${C.reset}\n`);
    printVectorBars(vec);
    console.log('');
    return 0;
  }

  if (cmd === 'compare') {
    const uA = findUser(positional[1] || 'usr_elena');
    const uB = findUser(positional[2] || 'usr_marcus');
    const vA = encodeUserMentalSpace(uA, ds.posts.filter((p) => p.author_id === uA.id));
    const vB = encodeUserMentalSpace(uB, ds.posts.filter((p) => p.author_id === uB.id));
    const cmp = compareEntities({ id: uA.id, vector: vA }, { id: uB.id, vector: vB }, 4);
    if (asJson) {
      console.log(JSON.stringify({ entity_a: uA.display_name, entity_b: uB.display_name, comparison: cmp }, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}12D Pairwise Comparison:${C.reset} ${uA.display_name} vs. ${uB.display_name}`);
    console.log(
      `  ${C.bold}Cosine:${C.reset} ${C.blue}${cmp.metrics.cosine.toFixed(4)}${C.reset}   ${C.bold}Angular:${C.reset} ${C.green}${cmp.metrics.angular.toFixed(4)}${C.reset}   ${C.bold}Euclidean:${C.reset} ${cmp.metrics.euclidean.toFixed(4)}   ${C.bold}L2 Dist:${C.reset} ${cmp.metrics.l2_distance.toFixed(4)}\n`
    );
    console.log(`  ${C.bold}Top Shared Synergy Axes:${C.reset}`);
    for (const ax of cmp.shared_top_axes) {
      console.log(`    ${ax.label.padEnd(28)} synergy=${ax.joint_synergy.toFixed(3)}  (${ax.value_a.toFixed(2)} vs ${ax.value_b.toFixed(2)})`);
    }
    console.log(`\n  ${C.bold}Most Divergent Axes:${C.reset}`);
    for (const ax of cmp.divergent_axes.slice(0, 3)) {
      console.log(`    ${ax.label.padEnd(28)} delta=${ax.absolute_delta.toFixed(3)}    (${ax.value_a.toFixed(2)} vs ${ax.value_b.toFixed(2)})`);
    }
    console.log('');
    return 0;
  }

  if (cmd === 'recommend') {
    const user = findUser(flags.user || positional[1]);
    let filePolicy: { input_control?: DeepPartialInputControl; output_control?: DeepPartialOutputControl; preset_id?: string } = {};
    if (typeof flags['policy-file'] === 'string') {
      const resolved = path.resolve(process.cwd(), flags['policy-file']);
      filePolicy = JSON.parse(fs.readFileSync(resolved, 'utf8'));
    }

    const inputControl: DeepPartialInputControl = {
      ...(filePolicy.input_control || {}),
      ...(parseSteerMap(flags.steer) ? { dimension_weights: parseSteerMap(flags.steer) } : {}),
      ...(typeof flags['cold-start'] === 'string'
        ? { cold_start_mode: flags['cold-start'] as ColdStartMode }
        : {}),
      temporal_decay: {
        ...(filePolicy.input_control?.temporal_decay || {}),
        ...(flags['session-hl'] !== undefined ? { session_half_life_min: Number(flags['session-hl']) } : {}),
        ...(flags['neg-hl'] !== undefined ? { negative_feedback_half_life_days: Number(flags['neg-hl']) } : {}),
      },
      candidate_filters: {
        ...(filePolicy.input_control?.candidate_filters || {}),
        ...(parseCsv(flags.formats) ? { allowed_formats: parseCsv(flags.formats) as PostFormat[] } : {}),
        ...(parseCsv(flags['exclude-formats'])
          ? { excluded_formats: parseCsv(flags['exclude-formats']) as PostFormat[] }
          : {}),
        ...(parseCsv(flags.tags) ? { required_tags: parseCsv(flags.tags) } : {}),
        ...(parseCsv(flags['exclude-tags']) ? { excluded_tags: parseCsv(flags['exclude-tags']) } : {}),
        ...(flags['max-age'] !== undefined ? { max_age_days: Number(flags['max-age']) } : {}),
        ...(flags['include-followed'] ? { exclude_already_followed: false } : {}),
      },
    };

    const limitVal = flags.limit !== undefined ? Number(flags.limit) : flags.k !== undefined ? Number(flags.k) : undefined;
    const outputControl: DeepPartialOutputControl = {
      ...(filePolicy.output_control || {}),
      ...(typeof flags.strategy === 'string' ? { rerank_strategy: flags.strategy as RerankStrategy } : {}),
      ...(typeof flags.privacy === 'string' ? { privacy_mode: flags.privacy as PrivacyMode } : {}),
      objectives: {
        ...(filePolicy.output_control?.objectives || {}),
        ...(flags.lambda !== undefined ? { relevance_lambda: Number(flags.lambda) } : {}),
        ...(flags.beta !== undefined ? { dpp_quality_beta: Number(flags.beta) } : {}),
        ...(flags.gamma !== undefined ? { calibration_gamma: Number(flags.gamma) } : {}),
        ...(flags.eta !== undefined ? { popularity_debias_eta: Number(flags.eta) } : {}),
        ...(flags.alpha !== undefined ? { bandit_exploration_alpha: Number(flags.alpha) } : {}),
      },
      constraints: {
        ...(filePolicy.output_control?.constraints || {}),
        ...(limitVal !== undefined ? { limit: limitVal } : { limit: 6 }),
        ...(flags['max-author'] !== undefined ? { max_items_per_author: Number(flags['max-author']) } : {}),
        ...(flags['min-long-tail'] !== undefined ? { min_long_tail_share: Number(flags['min-long-tail']) } : {}),
        ...(flags['min-score'] !== undefined ? { min_score_threshold: Number(flags['min-score']) } : {}),
      },
    };

    const target = (typeof flags.target === 'string' ? flags.target : 'posts') as
      | 'posts'
      | 'people'
      | 'activities'
      | 'all';
    const presetId = typeof flags.preset === 'string' ? flags.preset : filePolicy.preset_id;

    const res = recommendControlled(user, ds, {
      target,
      preset_id: presetId,
      input_control: inputControl,
      output_control: outputControl,
    });

    if (asJson) {
      console.log(JSON.stringify(res, null, 2));
      return 0;
    }

    console.log(`\n${C.bold}${C.blue}SynapseVec · Controlled Frontier Recommendation${C.reset} ${C.dim}(user=${user.id}, target=${target})${C.reset}`);
    if (res.control_audit) {
      console.log(
        `  ${C.dim}preset=${res.control_audit.preset_applied} | strategy=${res.control_audit.rerank_strategy} | privacy=${res.control_audit.privacy_mode} | filtered=${res.input_filtering_summary.filtered_out_posts_count}/${res.input_filtering_summary.raw_posts_count}${C.reset}`
      );
    }
    if (res.pareto_metrics) {
      const pm = res.pareto_metrics;
      console.log(
        `  ${C.green}Steck KL=${pm.calibration_kl_divergence.toFixed(4)}${C.reset} · ${C.blue}DPP LogDet=${pm.dpp_log_det_volume.toFixed(2)}${C.reset} · ILD=${pm.intra_list_diversity_ild.toFixed(3)} · ${C.amber}Gini=${pm.exposure_gini.toFixed(3)}${C.reset} · LongTail=${Math.round(pm.long_tail_share * 100)}%\n`
      );
    }

    if (res.posts && res.posts.length > 0) {
      console.log(`  ${C.bold}Ranked Posts:${C.reset}`);
      for (const p of res.posts) {
        console.log(
          `   #${p.rank}  ${C.bold}[${p.score.toFixed(3)}]${C.reset} ${p.post.author_handle.padEnd(17)} (${p.post.format.padEnd(10)}) ${p.post.caption.slice(0, 68)}...`
        );
        if (p.breakdown) {
          console.log(
            `        ${C.dim}cos=${p.breakdown.semantic_cosine.toFixed(3)}  IPS=${p.breakdown.propensity_weight.toFixed(2)}  LinUCB=+${p.breakdown.bandit_ucb_bonus.toFixed(3)}  tier=${p.exploration_tier}${C.reset}`
          );
        }
      }
    }

    if (res.people && res.people.length > 0) {
      console.log(`\n  ${C.bold}Privacy-Verified Peer Affinity:${C.reset}`);
      for (const p of res.people) {
        console.log(
          `   #${p.rank}  ${C.green}[${p.compatibility_percent}%]${C.reset} ${p.display_name.padEnd(24)} (${p.handle})  mutuals=${p.mutual_connections_count}  mode=${p.introduction_mode}`
        );
      }
    }

    if (res.activities && res.activities.length > 0) {
      console.log(`\n  ${C.bold}Balance-Aware Activities:${C.reset}`);
      for (const a of res.activities) {
        console.log(
          `   #${a.rank}  ${C.blue}[${a.score.toFixed(3)}]${C.reset} ${a.activity.title} (${a.activity.duration_min}m, ${a.activity.intensity})`
        );
      }
    }
    console.log('');
    return 0;
  }

  if (cmd === 'matrix') {
    const entities = [
      ...ds.users.slice(0, 4).map((u) => ({
        id: u.id,
        label: `U:${u.display_name.split(' ')[0]}`,
        type: 'user' as const,
        vector: encodeUserMentalSpace(u, ds.posts.filter((p) => p.author_id === u.id)),
      })),
      ...ds.posts.slice(0, 3).map((p) => ({
        id: p.id,
        label: `P:${p.id.replace('post_', '#')}`,
        type: 'post' as const,
        vector: encodePost(p),
      })),
      ...ds.activities.slice(0, 3).map((a) => ({
        id: a.id,
        label: `A:${a.category.slice(0, 5)}`,
        type: 'activity' as const,
        vector: encodeActivity(a),
      })),
    ];
    const mat = computePairwiseSimilarityMatrix(entities);
    if (asJson) {
      console.log(JSON.stringify(mat, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}Cross-Entity 12D Cosine Matrix${C.reset} ${C.dim}(mean off-diag=${mat.mean_off_diagonal_cosine}, ${mat.computed_ms}ms)${C.reset}\n`);
    console.log('          ' + mat.entity_labels.map((l) => l.padStart(8)).join(''));
    mat.matrix.forEach((row, idx) => {
      console.log(
        mat.entity_labels[idx].padEnd(10) + row.map((v) => v.toFixed(2).padStart(8)).join('')
      );
    });
    console.log('');
    return 0;
  }

  if (cmd === 'bandit') {
    const sub = (positional[1] || 'state').toLowerCase();
    if (sub === 'feedback') {
      const reward = Number(flags.reward ?? 1.0);
      const entityId = String(flags.entity || 'post_101');
      const vec =
        typeof flags.text === 'string'
          ? encodeTextQuery(flags.text)
          : flags.type === 'activity'
          ? encodeActivity(ds.activities.find((a) => a.id === entityId) || ds.activities[0])
          : encodePost(ds.posts.find((p) => p.id === entityId) || ds.posts[0]);
      sharedContextualBandit.recordReward(vec, reward);
    }
    const diag = sharedContextualBandit.getDiagnostics();
    if (asJson) {
      console.log(JSON.stringify(diag, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}12D LinUCB Contextual Bandit Diagnostics${C.reset}`);
    console.log(`  Updates: ${diag.total_updates} | Posterior Trace Uncertainty: ${diag.posterior_trace_uncertainty}\n`);
    return 0;
  }

  if (cmd === 'cluster') {
    const k = Math.max(2, Math.min(6, Number(flags.k || 3)));
    const clusters = clusterMentalSpace(
      ds.users.map((u) => ({
        id: u.id,
        vector: encodeUserMentalSpace(u, ds.posts.filter((p) => p.author_id === u.id)),
      })),
      k
    );
    if (asJson) {
      console.log(JSON.stringify(clusters, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}Deterministic k-Means++ 12D Cohorts (k=${k})${C.reset}\n`);
    for (const c of clusters) {
      console.log(`  Cluster #${c.cluster_id} · ${C.bold}${c.archetype_label}${C.reset}  ${C.green}(cohesion=${c.cohesion_cosine})${C.reset}`);
      console.log(`    Members: ${c.member_ids.join(', ')}\n`);
    }
    return 0;
  }

  if (cmd === 'benchmark') {
    runOfflineBenchmark(ds, { relevance: SAMPLE_RELEVANCE, relevanceSource: "synthetic_manual_demo" }); // warmup L1 cache
    const report = runOfflineBenchmark(ds, { relevance: SAMPLE_RELEVANCE, relevanceSource: "synthetic_manual_demo" });
    if (asJson) {
      console.log(JSON.stringify(report, null, 2));
      return 0;
    }
    console.log(`\n${C.bold}${C.blue}SynapseVec · 4-Strategy Synthetic Demo Benchmark${C.reset} ${C.dim}(${report.engine_version})${C.reset}\n`);
    console.log('  Strategy         NDCG@5 ↑   ILD ↑     Steck KL ↓  Gini ↓    DPP LogDet ↑');
    console.log('  ────────────────────────────────────────────────────────────────────────');
    for (const [name, s] of Object.entries(report.strategy_comparison || {})) {
      console.log(
        `  ${name.padEnd(16)} ${(s.ndcg_at_5?.toFixed(4) ?? "N/A").padEnd(10)} ${s.ild.toFixed(4).padEnd(9)} ${s.calibration_kl.toFixed(4).padEnd(11)} ${s.exposure_gini.toFixed(4).padEnd(9)} ${s.dpp_log_det.toFixed(2)}`
      );
    }
    console.log(
      `\n  ${C.bold}SNIPS (requires logged policies):${C.reset} ${C.green}${report.snips_counterfactual_utility ?? "N/A"}${C.reset}  |  ${C.bold}MRR:${C.reset} ${report.mrr}  |  ${C.bold}P95:${C.reset} ${C.amber}${report.latency_p95_ms}ms${C.reset}  |  ${C.bold}Cache Hit:${C.reset} ${report.cache_metrics.hit_ratio_percent}%  |  ${C.bold}PII Leaks:${C.reset} ${C.green}${report.privacy_leaks_detected}${C.reset}\n`
    );
    return 0;
  }

  if (cmd === 'serve') {
    if (flags.port) process.env.PORT = String(flags.port);
    (await import('../server/api')).startDemoServer();
    return 0;
  }

  console.error(`Unknown command: "${cmd}". Run "synapsevec help" for usage.`);
  return 1;
}

// Run directly when executed from CLI
const isDirect =
  process.argv[1] &&
  (process.argv[1].endsWith('synapsevec.ts') || process.argv[1].endsWith('synapsevec.js'));
if (isDirect) {
  runCli(process.argv.slice(2)).then((code) => {
    if (code !== 0) process.exit(code);
  });
}
