/**
 * SynapseVec — Offline Scientific Evaluation & Counterfactual Benchmark Suite
 *
 * Evaluates across all active users and compares frontier re-ranking strategies
 * (`pareto_hybrid`, `dpp`, `calibrated_kl`, `mmr`) on:
 *  - NDCG@5 & MRR (ranking accuracy)
 *  - Intra-List Diversity (ILD = 1 - mean pairwise cosine)
 *  - Steck KL-Divergence Calibration (distributional fidelity to 12D profile)
 *  - Counterfactual utility is unavailable without logged policy propensities
 *  - Exposure Gini Coefficient (multi-sided creator fairness)
 *  - DPP Log-Det Volume (spanning volume in 12D mental hypersphere)
 *  - Privacy Firewall Zero-Leakage Audit & P50/P95 Latency
 */

import { DIMENSION_KEYS, ENGINE_VERSION } from './dimensions';
import { getVectorCacheMetrics } from './encoder';
import { ContextualLinUCBBandit } from './frontierRecSys';
import { RerankStrategy } from './controlPolicy';
import { detectSimilarPeople, recommendControlled } from './similarityEngine';
import { BenchmarkReport, SynapseDataset } from './types';

function dcgAtK(relevances: number[], k: number): number {
  let dcg = 0;
  for (let i = 0; i < Math.min(k, relevances.length); i++) {
    dcg += (Math.pow(2, relevances[i]) - 1) / Math.log2(i + 2);
  }
  return dcg;
}

/**
 * Explicit relevance judgments over the candidate universe. Missing entries mean
 * unjudged/non-relevant for this metric; do not generate grades from the ranker.
 * Skip queries with no positive judgment when computing aggregate quality.
 */
export type RelevanceJudgments = Readonly<Record<string, Readonly<Record<string, number>>>>;

export function evaluateRankedRelevance(
  rankedIds: readonly string[], judgments: Readonly<Record<string, number>>, k = 5
): { ndcg: number; mrr: number } | null {
  if (!Number.isInteger(k) || k < 1) throw new RangeError('k must be a positive integer');
  for (const grade of Object.values(judgments)) {
    if (!Number.isFinite(grade) || grade < 0 || grade > 5) throw new RangeError('Relevance grades must be in [0,5]');
  }
  const ideal = Object.values(judgments).sort((a, b) => b - a);
  const idcg = dcgAtK(ideal, k);
  if (idcg === 0) return null;
  const seen = new Set<string>();
  const grades = rankedIds.slice(0, k).map(id => {
    if (seen.has(id)) return 0;
    seen.add(id);
    return Object.hasOwn(judgments, id) ? judgments[id] : 0;
  });
  const firstHit = grades.findIndex(g => g > 0);
  return { ndcg: dcgAtK(grades, k) / idcg, mrr: firstHit < 0 ? 0 : 1 / (firstHit + 1) };
}

function evaluateStrategyOnDataset(dataset: SynapseDataset, strategy: RerankStrategy, relevance?: RelevanceJudgments, nowMs = Date.now()) {
  const activeUsers = dataset.users.filter((u) => u.is_active);
  const ndcgs: number[] = [];
  const mrrs: number[] = [];
  const ilds: number[] = [];
  const kls: number[] = [];
  const ginis: number[] = [];
  const logDets: number[] = [];
  const latencies: number[] = [];
  const coveredAxes = new Set<string>();
  let privacyLeaks = 0;

  const bandit = new ContextualLinUCBBandit();
  for (const user of activeUsers) {
    const t0 = performance.now();
    const controlled = recommendControlled(user, dataset, {
      target: 'posts',
      nowMs,
      bandit,
      output_control: {
        rerank_strategy: strategy,
        constraints: { limit: 6, max_items_per_author: 2 },
      },
    });
    const peopleRes = detectSimilarPeople(user, dataset, {
      limit: 8,
      excludeAlreadyFollowing: false,
      nowMs,
    });
    latencies.push(performance.now() - t0);

    const posts = controlled.posts || [];
    const top5 = posts.slice(0, 5);
    if (relevance && Object.hasOwn(relevance, user.id)) {
      // Only eligible catalog IDs may contribute to the ideal ranking.
      const candidateIds = new Set(dataset.posts.filter(p => p.is_approved).map(p => p.id));
      const judgments = Object.fromEntries(Object.entries(relevance[user.id]).filter(([id]) => candidateIds.has(id)));
      const scores = evaluateRankedRelevance(top5.map(it => it.post.id), judgments);
      if (scores) { ndcgs.push(scores.ndcg); mrrs.push(scores.mrr); }
    }
    for (const it of top5) {
      for (const dim of it.shared_dimensions) coveredAxes.add(dim);
    }

    if (controlled.pareto_metrics) {
      ilds.push(controlled.pareto_metrics.intra_list_diversity_ild);
      kls.push(controlled.pareto_metrics.calibration_kl_divergence);
      ginis.push(controlled.pareto_metrics.exposure_gini);
      logDets.push(controlled.pareto_metrics.dpp_log_det_volume);
    }

    // Privacy Firewall Audit
    const serializedPeers = JSON.stringify(peopleRes.items);
    for (const u of dataset.users) {
      if (!u.is_private) continue;
      if (u.private_metadata?.email && serializedPeers.includes(u.private_metadata.email)) {
        privacyLeaks++;
      }
      if (u.private_metadata?.phone && serializedPeers.includes(u.private_metadata.phone)) {
        privacyLeaks++;
      }
      if (
        u.private_metadata?.exact_coordinates &&
        serializedPeers.includes(u.private_metadata.exact_coordinates)
      ) {
        privacyLeaks++;
      }
      if (serializedPeers.includes(u.display_name)) {
        privacyLeaks++;
      }
    }
  }

  const avg = (arr: number[]) =>
    arr.length > 0 ? Number((arr.reduce((s, v) => s + v, 0) / arr.length).toFixed(4)) : 0;

  const sortedLat = [...latencies].sort((a, b) => a - b);
  return {
    ndcg_at_5: ndcgs.length ? avg(ndcgs) : null,
    mrr: mrrs.length ? avg(mrrs) : null,
    ild: avg(ilds),
    calibration_kl: avg(kls),
    exposure_gini: avg(ginis),
    dpp_log_det: avg(logDets),
    judged_users: ndcgs.length,
    axis_coverage_ratio: Number((coveredAxes.size / DIMENSION_KEYS.length).toFixed(4)),
    privacy_leaks: privacyLeaks,
    p50_ms: Number((sortedLat[Math.floor(sortedLat.length * 0.5)] || 0).toFixed(3)),
    p95_ms: Number(
      (sortedLat[Math.min(sortedLat.length - 1, Math.floor(sortedLat.length * 0.95))] || 0).toFixed(
        3
      )
    ),
  };
}

export function runOfflineBenchmark(dataset: SynapseDataset, options: { relevance?: RelevanceJudgments; relevanceSource?: string; nowMs?: number } = {}): BenchmarkReport {
  const nowMs = options.nowMs ?? Date.now();
  const strategies: RerankStrategy[] = ['pareto_hybrid', 'dpp', 'calibrated_kl', 'mmr'];
  const comparison: NonNullable<BenchmarkReport['strategy_comparison']> = {};

  for (const s of strategies) {
    const r = evaluateStrategyOnDataset(dataset, s, options.relevance, nowMs);
    comparison[s] = {
      ndcg_at_5: r.ndcg_at_5,
      ild: r.ild,
      calibration_kl: r.calibration_kl,
      exposure_gini: r.exposure_gini,
      dpp_log_det: r.dpp_log_det,
    };
  }

  const primary = evaluateStrategyOnDataset(dataset, 'pareto_hybrid', options.relevance, nowMs);
  const activeUsers = dataset.users.filter((u) => u.is_active);

  return {
    engine_version: ENGINE_VERSION,
    evaluated_users: activeUsers.length,
    evaluated_posts: dataset.posts.length,
    evaluated_activities: dataset.activities.length,
    ndcg_at_5: primary.ndcg_at_5,
    mrr: primary.mrr,
    intra_list_diversity_ild: primary.ild,
    calibration_kl_divergence: primary.calibration_kl,
    snips_counterfactual_utility: null,
    snips_status: "unavailable_no_logged_policy",
    relevance_source: options.relevance ? options.relevanceSource ?? "caller_supplied" : "unavailable_no_judgments",
    judged_users: primary.judged_users,
    exposure_gini: primary.exposure_gini,
    dpp_log_det_volume: primary.dpp_log_det,
    axis_coverage_ratio: primary.axis_coverage_ratio,
    privacy_leaks_detected: primary.privacy_leaks,
    privacy_audited_profiles: dataset.users.filter(u => u.is_private).length,
    latency_p50_ms: primary.p50_ms,
    latency_p95_ms: primary.p95_ms,
    strategy_comparison: comparison,
    cache_metrics: getVectorCacheMetrics(),
    generated_at: new Date().toISOString(),
  };
}
