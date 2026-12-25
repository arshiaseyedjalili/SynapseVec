/**
 * SynapseVec — Frontier AI Recommendation Algorithms
 *
 * Peer-reviewed mathematical implementations with zero external runtime dependencies:
 *  1. Fast Greedy MAP Determinantal Point Processes (DPP) via incremental Cholesky
 *     (Chen et al., NeurIPS 2018)
 *  2. Steck's Smoothed KL-Divergence Distributional Calibration
 *     (Steck, ACM RecSys 2018)
 *  3. Counterfactual Popularity Debiasing (Inverse Propensity Scoring & SNIPS)
 *     + Multi-Sided Exposure Gini Fairness (Schnabel et al., ICML 2016)
 *  4. Online Contextual Bandit (12D LinUCB) with exact Sherman-Morrison O(d^2) updates
 *     (Li et al., WWW 2010)
 */

import { DIMENSION_KEYS } from './dimensions';
import { clamp, cosineSimilarity, l2Normalize, vectorToArray } from './metrics';
import { MentalSpaceVector } from './types';

// ============================================================================
// 1. STECK'S DISTRIBUTIONAL CALIBRATION (Smoothed KL-Divergence over 12D Axes)
// ============================================================================

/**
 * Converts a non-negative 12D MentalSpaceVector into a discrete probability
 * distribution p in Delta^11 summing to 1.0.
 */
export function vectorToDistribution(vec: MentalSpaceVector): number[] {
  const arr = vectorToArray(vec).map((v) => Math.max(0, v));
  const sum = arr.reduce((a, b) => a + b, 0);
  if (sum <= 1e-9) {
    return new Array<number>(DIMENSION_KEYS.length).fill(1 / DIMENSION_KEYS.length);
  }
  return arr.map((v) => v / sum);
}

/**
 * Computes Steck's smoothed Kullback-Leibler divergence C_KL(p || q_tilde):
 *   q_tilde(d) = (1 - alpha) * q(d) + alpha * p(d),  alpha = 0.01
 * Lower values indicate tighter proportional fidelity (0.0 = perfect calibration).
 */
export function computeSteckCalibrationKL(
  targetUserVector: MentalSpaceVector,
  selectedVectors: MentalSpaceVector[],
  smoothingAlpha = 0.01
): number {
  if (selectedVectors.length === 0) return 0;
  const p = vectorToDistribution(targetUserVector);
  const qSum = new Array<number>(DIMENSION_KEYS.length).fill(0);

  for (const sv of selectedVectors) {
    const dist = vectorToDistribution(sv);
    for (let i = 0; i < DIMENSION_KEYS.length; i++) {
      qSum[i] += dist[i];
    }
  }
  const q = qSum.map((v) => v / selectedVectors.length);

  let kl = 0;
  for (let i = 0; i < DIMENSION_KEYS.length; i++) {
    if (p[i] <= 1e-9) continue;
    const qTilde = (1 - smoothingAlpha) * q[i] + smoothingAlpha * p[i];
    kl += p[i] * Math.log(p[i] / Math.max(1e-12, qTilde));
  }
  return Number(Math.max(0, kl).toFixed(5));
}

// ============================================================================
// 2. FAST GREEDY MAP DETERMINANTAL POINT PROCESS (Chen et al., NeurIPS 2018)
// ============================================================================

export interface FrontierCandidate<T> {
  id: string;
  author_id: string;
  payload: T;
  vector: MentalSpaceVector;
  base_relevance: number;
  popularity_score: number; // raw engagement / exposure proxy >= 0
  propensity_weight: number;
  bandit_ucb_bonus: number;
  is_long_tail: boolean;
}

export interface RerankExecutionMetrics {
  strategy_used: string;
  dpp_log_det_volume: number;
  calibration_kl_divergence: number;
  intra_list_diversity_ild: number;
  exposure_gini: number;
  long_tail_share: number;
  unique_authors_count: number;
  mean_propensity_weight: number;
  mean_bandit_ucb_bonus: number;
}

/**
 * Computes exact incremental Cholesky Fast Greedy MAP DPP selection over the
 * quality-diversity kernel L_ij = q_i * (phi_i . phi_j) * q_j, where
 * q_i = exp(beta * score_i) and phi_i = L2-normalized 12D vector.
 */
export function fastGreedyMapDppSelect<T>(
  candidates: FrontierCandidate<T>[],
  options: {
    limit: number;
    qualityBeta: number;
    maxItemsPerAuthor: number;
    minScoreThreshold: number;
  }
): {
  selected: Array<{ candidate: FrontierCandidate<T>; marginal_gain: number }>;
  logDetVolume: number;
} {
  const n = candidates.length;
  if (n === 0) return { selected: [], logDetVolume: 0 };

  const kTarget = Math.min(options.limit, n);
  const unitVecs = candidates.map((c) => vectorToArray(l2Normalize(c.vector)));
  const qualities = candidates.map((c) =>
    Math.exp(options.qualityBeta * Math.max(0.01, c.base_relevance + c.bandit_ucb_bonus))
  );

  // Diagonal squared norms d_i^2 = L_ii = q_i^2 * ||phi_i||^2 = q_i^2
  const di2 = qualities.map((q) => q * q);
  // Orthogonal basis rows c_i stored incrementally (k x n)
  const cis: number[][] = [];
  const chosenIndices = new Set<number>();
  const authorCounts = new Map<string, number>();
  const selected: Array<{ candidate: FrontierCandidate<T>; marginal_gain: number }> = [];
  let logDet = 0;

  const kernelEntry = (i: number, j: number): number => {
    let dot = 0;
    const vi = unitVecs[i];
    const vj = unitVecs[j];
    for (let d = 0; d < vi.length; d++) dot += vi[d] * vj[d];
    return qualities[i] * qualities[j] * dot;
  };

  for (let step = 0; step < kTarget; step++) {
    let bestIdx = -1;
    let bestVal = -Infinity;

    for (let i = 0; i < n; i++) {
      if (chosenIndices.has(i)) continue;
      if (candidates[i].base_relevance < options.minScoreThreshold) continue;
      const authorSeen = authorCounts.get(candidates[i].author_id) || 0;
      if (authorSeen >= options.maxItemsPerAuthor) continue;
      if (di2[i] > bestVal) {
        bestVal = di2[i];
        bestIdx = i;
      }
    }

    if (bestIdx < 0 || bestVal <= 1e-10) break;

    chosenIndices.add(bestIdx);
    const cand = candidates[bestIdx];
    authorCounts.set(cand.author_id, (authorCounts.get(cand.author_id) || 0) + 1);

    const marginalLogDet = Math.log(Math.max(1e-9, bestVal));
    logDet += marginalLogDet;
    selected.push({
      candidate: cand,
      marginal_gain: Number(marginalLogDet.toFixed(4)),
    });

    // Incremental Cholesky update: e_i = (L_{best, i} - sum_{t < step} c_{t, best} * c_{t, i}) / sqrt(d_best^2)
    const dj = Math.sqrt(bestVal);
    const newRow = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      if (chosenIndices.has(i)) continue;
      let dotPrev = 0;
      for (let t = 0; t < cis.length; t++) {
        dotPrev += cis[t][bestIdx] * cis[t][i];
      }
      const ei = (kernelEntry(bestIdx, i) - dotPrev) / dj;
      newRow[i] = ei;
      di2[i] = Math.max(0, di2[i] - ei * ei);
    }
    cis.push(newRow);
  }

  return {
    selected,
    logDetVolume: Number(logDet.toFixed(4)),
  };
}

// ============================================================================
// 3. COUNTERFACTUAL POPULARITY DEBIASING (IPS / SNIPS) & EXPOSURE GINI
// ============================================================================

/**
 * Estimates item exposure propensity p_hat(i) proportional to (popularity + c)^eta
 * and returns a clipped Inverse Propensity Weight in [0.55, 1.85] to counteract
 * popularity bias without inducing high IPS variance.
 */
export function computeDebiasedPropensityWeight(
  popularityScore: number,
  medianPopularity: number,
  debiasEta: number
): number {
  if (debiasEta <= 1e-4) return 1.0;
  const baseline = Math.max(1, medianPopularity);
  const ratio = (Math.max(0, popularityScore) + 2) / (baseline + 2);
  // Inverse power law with variance clipping
  const rawWeight = Math.pow(ratio, -0.55 * debiasEta);
  return clamp(rawWeight, 0.55, 1.85);
}

/**
 * Self-Normalized Inverse Propensity Scoring (SNIPS) off-policy estimator:
 *   V_SNIPS = sum( (r_i / e_i) ) / sum( 1 / e_i )
 * Dramatically lowers variance compared to raw Horvitz-Thompson IPS.
 */
export function computeSnipsEstimator(
  samples: Array<{ reward: number; propensity: number }>
): number {
  if (samples.length === 0) return 0;
  let num = 0;
  let den = 0;
  for (const s of samples) {
    const w = 1 / Math.max(0.05, s.propensity);
    num += s.reward * w;
    den += w;
  }
  return den > 0 ? Number((num / den).toFixed(4)) : 0;
}

/**
 * Computes the Exposure Gini Coefficient across unique creators/authors in [0, 1].
 * 0.0 = perfectly equitable exposure across all authors; closer to 1.0 = winner-take-all monopoly.
 */
export function computeExposureGini(authorIds: string[]): number {
  if (authorIds.length <= 1) return 0;
  const countsMap = new Map<string, number>();
  for (const a of authorIds) {
    countsMap.set(a, (countsMap.get(a) || 0) + 1);
  }
  const counts = Array.from(countsMap.values()).sort((a, b) => a - b);
  const n = counts.length;
  const total = counts.reduce((s, v) => s + v, 0);
  if (n <= 1 || total === 0) return 0;

  let weightedSum = 0;
  for (let i = 0; i < n; i++) {
    weightedSum += (2 * (i + 1) - n - 1) * counts[i];
  }
  return Number(Math.max(0, Math.min(1, weightedSum / (n * total))).toFixed(4));
}

// ============================================================================
// 4. ONLINE CONTEXTUAL BANDIT — 12D LinUCB (Exact Sherman-Morrison O(d^2))
// ============================================================================

/**
 * Online Disjoint/Global Linear Upper Confidence Bound (LinUCB) operating natively
 * over the 12-Dimensional Mental Space.
 *
 * Maintains A^{-1} in R^{12 x 12} via exact rank-1 Sherman-Morrison updates:
 *   A^{-1}_{t+1} = A^{-1}_t - (A^{-1}_t x x^T A^{-1}_t) / (1 + x^T A^{-1}_t x)
 * Zero matrix inversions required — O(144) flops per feedback update!
 */
export class ContextualLinUCBBandit {
  private readonly dim = DIMENSION_KEYS.length; // 12
  private aInv: number[][];
  private b: number[];
  private totalUpdates = 0;

  constructor(ridgeLambda = 1.0) {
    const invDiag = 1 / Math.max(0.05, ridgeLambda);
    this.aInv = Array.from({ length: this.dim }, (_, i) =>
      Array.from({ length: this.dim }, (_, j) => (i === j ? invDiag : 0))
    );
    this.b = new Array<number>(this.dim).fill(0);
  }

  /** Computes ridge parameter vector theta = A^{-1} b */
  public getTheta(): number[] {
    const theta = new Array<number>(this.dim).fill(0);
    for (let i = 0; i < this.dim; i++) {
      let s = 0;
      for (let j = 0; j < this.dim; j++) s += this.aInv[i][j] * this.b[j];
      theta[i] = Number(s.toFixed(4));
    }
    return theta;
  }

  /**
   * Scores an item/context vector x in R^12 returning:
   *  - expected_reward = theta^T x
   *  - uncertainty_std = sqrt(x^T A^{-1} x)
   *  - ucb_bonus = alpha * uncertainty_std (scaled cleanly for multi-objective fusion)
   */
  public scoreContext(
    contextVec: MentalSpaceVector,
    alpha = 0.25
  ): {
    expected_reward: number;
    uncertainty_std: number;
    ucb_bonus: number;
  } {
    const x = vectorToArray(l2Normalize(contextVec));
    const ax = new Array<number>(this.dim).fill(0);
    for (let i = 0; i < this.dim; i++) {
      let s = 0;
      for (let j = 0; j < this.dim; j++) s += this.aInv[i][j] * x[j];
      ax[i] = s;
    }

    let variance = 0;
    let expected = 0;
    const theta = this.getTheta();
    for (let i = 0; i < this.dim; i++) {
      variance += x[i] * ax[i];
      expected += theta[i] * x[i];
    }

    const std = Math.sqrt(Math.max(0, variance));
    const bonus = clamp(alpha * std * 0.28, 0, 0.35);
    return {
      expected_reward: Number(expected.toFixed(4)),
      uncertainty_std: Number(std.toFixed(4)),
      ucb_bonus: bonus,
    };
  }

  /**
   * Online feedback update with reward r in [0, 1] using exact Sherman-Morrison formula.
   */
  public recordReward(contextVec: MentalSpaceVector, reward: number): void {
    const x = vectorToArray(l2Normalize(contextVec));
    const r = clamp(reward, 0, 1);

    // Compute u = A^{-1} x
    const u = new Array<number>(this.dim).fill(0);
    for (let i = 0; i < this.dim; i++) {
      let s = 0;
      for (let j = 0; j < this.dim; j++) s += this.aInv[i][j] * x[j];
      u[i] = s;
    }

    // denom = 1 + x^T u
    let denom = 1;
    for (let i = 0; i < this.dim; i++) denom += x[i] * u[i];

    // Update A^{-1} <- A^{-1} - (u u^T) / denom
    for (let i = 0; i < this.dim; i++) {
      for (let j = 0; j < this.dim; j++) {
        this.aInv[i][j] -= (u[i] * u[j]) / denom;
      }
    }

    // Update b <- b + r * x
    for (let i = 0; i < this.dim; i++) {
      this.b[i] += r * x[i];
    }
    this.totalUpdates++;
  }

  public getDiagnostics() {
    let trace = 0;
    for (let i = 0; i < this.dim; i++) trace += this.aInv[i][i];
    return {
      total_updates: this.totalUpdates,
      posterior_trace_uncertainty: Number(trace.toFixed(4)),
      theta: this.getTheta(),
    };
  }
}

// ============================================================================
// 5. UNIFIED PARETO FRONTIER RE-RANKER (DPP / Steck KL / MMR / Pareto Hybrid)
// ============================================================================

export function computeIntraListDiversity(vectors: MentalSpaceVector[]): number {
  if (vectors.length <= 1) return 0;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < vectors.length; i++) {
    for (let j = i + 1; j < vectors.length; j++) {
      sum += cosineSimilarity(vectors[i], vectors[j]);
      count++;
    }
  }
  return count > 0 ? Number(Math.max(0, 1 - sum / count).toFixed(4)) : 0;
}

/**
 * Computes exact log-det Gram volume for any chosen subset S (for apples-to-apples
 * comparison across DPP, Calibrated KL, MMR, and Pareto Hybrid strategies).
 */
export function computeSubsetLogDetVolume(
  vectors: MentalSpaceVector[],
  qualities: number[]
): number {
  const k = vectors.length;
  if (k === 0) return 0;
  const unit = vectors.map((v) => vectorToArray(l2Normalize(v)));
  // Build k x k positive semi-definite matrix L_S + 1e-6 I and compute Cholesky log-det
  const mat: number[][] = Array.from({ length: k }, (_, i) =>
    Array.from({ length: k }, (_, j) => {
      let dot = 0;
      for (let d = 0; d < unit[i].length; d++) dot += unit[i][d] * unit[j][d];
      return qualities[i] * qualities[j] * dot + (i === j ? 1e-6 : 0);
    })
  );
  let logDet = 0;
  const L: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  for (let i = 0; i < k; i++) {
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let t = 0; t < j; t++) s += L[i][t] * L[j][t];
      if (i === j) {
        const diag = Math.max(1e-9, mat[i][i] - s);
        L[i][j] = Math.sqrt(diag);
        logDet += 2 * Math.log(L[i][j]);
      } else {
        L[i][j] = (mat[i][j] - s) / Math.max(1e-9, L[j][j]);
      }
    }
  }
  return Number(logDet.toFixed(4));
}

export function executeParetoFrontierRerank<T>(
  targetUserVector: MentalSpaceVector,
  candidates: FrontierCandidate<T>[],
  options: {
    strategy: 'pareto_hybrid' | 'dpp' | 'calibrated_kl' | 'mmr';
    limit: number;
    relevanceLambda: number;
    dppQualityBeta: number;
    calibrationGamma: number;
    maxItemsPerAuthor: number;
    minScoreThreshold: number;
    minLongTailShare: number;
    creatorFatiguePenalty: number;
  }
): {
  ordered: Array<{
    candidate: FrontierCandidate<T>;
    final_score: number;
    diversity_adjustment: number;
  }>;
  metrics: RerankExecutionMetrics;
} {
  const filtered = candidates.filter((c) => c.base_relevance >= options.minScoreThreshold);
  if (filtered.length === 0) {
    return {
      ordered: [],
      metrics: {
        strategy_used: options.strategy,
        dpp_log_det_volume: 0,
        calibration_kl_divergence: 0,
        intra_list_diversity_ild: 0,
        exposure_gini: 0,
        long_tail_share: 0,
        unique_authors_count: 0,
        mean_propensity_weight: 1,
        mean_bandit_ucb_bonus: 0,
      },
    };
  }

  let ordered: Array<{
    candidate: FrontierCandidate<T>;
    final_score: number;
    diversity_adjustment: number;
  }> = [];

  if (options.strategy === 'dpp') {
    const dppRes = fastGreedyMapDppSelect(filtered, {
      limit: options.limit,
      qualityBeta: options.dppQualityBeta,
      maxItemsPerAuthor: options.maxItemsPerAuthor,
      minScoreThreshold: options.minScoreThreshold,
    });
    ordered = dppRes.selected.map((s) => ({
      candidate: s.candidate,
      final_score: clamp(
        s.candidate.base_relevance * s.candidate.propensity_weight + s.candidate.bandit_ucb_bonus,
        0.01,
        0.99
      ),
      diversity_adjustment: Number(Math.max(-0.25, Math.min(0.25, s.marginal_gain * 0.04)).toFixed(4)),
    }));
  } else {
    // Greedy Pareto / Calibrated KL / MMR solver with hard author caps & long-tail fairness floor
    const pool = [...filtered].sort(
      (a, b) =>
        b.base_relevance * b.propensity_weight +
        b.bandit_ucb_bonus -
        (a.base_relevance * a.propensity_weight + a.bandit_ucb_bonus)
    );
    const chosen: FrontierCandidate<T>[] = [];
    const authorCounts = new Map<string, number>();
    let longTailPicked = 0;
    const minLongTailNeeded = Math.round(options.limit * options.minLongTailShare);

    while (pool.length > 0 && chosen.length < options.limit) {
      const slotsLeft = options.limit - chosen.length;
      const mustPickLongTail =
        minLongTailNeeded - longTailPicked >= slotsLeft &&
        pool.some((c) => c.is_long_tail && (authorCounts.get(c.author_id) || 0) < options.maxItemsPerAuthor);

      let bestIdx = -1;
      let bestObj = -Infinity;
      let bestDivAdj = 0;

      for (let i = 0; i < pool.length; i++) {
        const cand = pool[i];
        const authorSeen = authorCounts.get(cand.author_id) || 0;
        if (authorSeen >= options.maxItemsPerAuthor) continue;
        if (mustPickLongTail && !cand.is_long_tail) continue;

        const utility = clamp(
          cand.base_relevance * cand.propensity_weight + cand.bandit_ucb_bonus,
          0.01,
          0.99
        );

        // Max cosine redundancy to sliding window of already picked items
        let maxSim = 0;
        const win = chosen.slice(-6);
        for (const s of win) {
          const sim = cosineSimilarity(cand.vector, s.vector);
          if (sim > maxSim) maxSim = sim;
        }
        const fatigue = authorSeen * options.creatorFatiguePenalty;
        const mmrPen = chosen.length === 0 ? 0 : (1 - options.relevanceLambda) * maxSim + fatigue;

        let obj = utility;
        let divAdj = -mmrPen;

        if (options.strategy === 'mmr') {
          obj = options.relevanceLambda * utility - mmrPen;
        } else if (options.strategy === 'calibrated_kl') {
          const klAfter = computeSteckCalibrationKL(
            targetUserVector,
            [...chosen.map((c) => c.vector), cand.vector]
          );
          const calPen = options.calibrationGamma * klAfter + fatigue;
          obj = (1 - options.calibrationGamma) * utility - calPen;
          divAdj = -calPen;
        } else {
          // pareto_hybrid: jointly optimizes Debiased Utility + LinUCB + Steck KL Calibration + MMR Diversity
          const klAfter = computeSteckCalibrationKL(
            targetUserVector,
            [...chosen.map((c) => c.vector), cand.vector]
          );
          const calPen = options.calibrationGamma * klAfter;
          obj = utility - 0.55 * mmrPen - calPen;
          divAdj = -(0.55 * mmrPen + calPen);
        }

        if (obj > bestObj) {
          bestObj = obj;
          bestIdx = i;
          bestDivAdj = Number(divAdj.toFixed(4));
        }
      }

      if (bestIdx < 0) break;
      const picked = pool.splice(bestIdx, 1)[0];
      chosen.push(picked);
      if (picked.is_long_tail) longTailPicked++;
      authorCounts.set(picked.author_id, (authorCounts.get(picked.author_id) || 0) + 1);

      const finalScore = clamp(
        picked.base_relevance * picked.propensity_weight + picked.bandit_ucb_bonus + bestDivAdj,
        0.01,
        0.99
      );
      ordered.push({
        candidate: picked,
        final_score: finalScore,
        diversity_adjustment: bestDivAdj,
      });
    }
  }

  const selVecs = ordered.map((o) => o.candidate.vector);
  const selQualities = ordered.map((o) =>
    Math.exp(options.dppQualityBeta * Math.max(0.01, o.candidate.base_relevance))
  );
  const authors = ordered.map((o) => o.candidate.author_id);
  const longTailCount = ordered.filter((o) => o.candidate.is_long_tail).length;

  return {
    ordered,
    metrics: {
      strategy_used: options.strategy,
      dpp_log_det_volume: computeSubsetLogDetVolume(selVecs, selQualities),
      calibration_kl_divergence: computeSteckCalibrationKL(targetUserVector, selVecs),
      intra_list_diversity_ild: computeIntraListDiversity(selVecs),
      exposure_gini: computeExposureGini(authors),
      long_tail_share:
        ordered.length > 0 ? Number((longTailCount / ordered.length).toFixed(4)) : 0,
      unique_authors_count: new Set(authors).size,
      mean_propensity_weight:
        ordered.length > 0
          ? Number(
              (
                ordered.reduce((s, o) => s + o.candidate.propensity_weight, 0) / ordered.length
              ).toFixed(4)
            )
          : 1,
      mean_bandit_ucb_bonus:
        ordered.length > 0
          ? Number(
              (
                ordered.reduce((s, o) => s + o.candidate.bandit_ucb_bonus, 0) / ordered.length
              ).toFixed(4)
            )
          : 0,
    },
  };
}
