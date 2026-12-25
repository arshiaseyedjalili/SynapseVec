/**
 * SynapseVec — Vector-Space Geometric Metrics & Linear Algebra Primitives
 *
 * All operations operate strictly over the bounded 12-dimensional latent
 * mental space [0, 1]^12 with zero external runtime dependencies.
 */

import { DIMENSION_KEYS, DIMENSION_META_BY_KEY, MENTAL_DIMENSIONS } from './dimensions';
import {
  AxisContribution,
  MentalDimensionKey,
  MentalDimensionMeta,
  MentalSpaceVector,
  PairwiseMatrixResult,
  SimilarityMetrics,
} from './types';

export function clamp(value: number, min = 0, max = 1): number {
  if (!Number.isFinite(value) || Number.isNaN(value)) return min;
  return Math.max(min, Math.min(max, Number(value.toFixed(4))));
}

export function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

/**
 * Logarithmic saturation normalization: log(1 + x) / log(1 + scale) in [0, 1].
 * Prevents heavy-tailed behavioral counts from drowning out subtle signals.
 */
export function logNormalize(value: number, scale: number): number {
  const safeVal = Math.max(0, Number(value) || 0);
  const safeScale = Math.max(1, Number(scale) || 1);
  return clamp01(Math.log1p(safeVal) / Math.log1p(safeScale));
}

export function createZeroVector(): MentalSpaceVector {
  return {
    mindfulness_calm: 0,
    physical_vitality: 0,
    social_harmony: 0,
    sleep_recovery: 0,
    stress_resilience: 0,
    focus_cognition: 0,
    habit_consistency: 0,
    purpose_growth: 0,
    tech_innovation: 0,
    creative_expression: 0,
    gamified_drive: 0,
    altruism_support: 0,
  };
}

export function vectorToArray(vec: MentalSpaceVector): number[] {
  return DIMENSION_KEYS.map((k) => Number(vec[k] || 0));
}

export function arrayToVector(values: readonly number[]): MentalSpaceVector {
  const vec = createZeroVector();
  for (let i = 0; i < DIMENSION_KEYS.length; i++) {
    vec[DIMENSION_KEYS[i]] = clamp01(values[i] ?? 0);
  }
  return vec;
}

/**
 * FNV-1a 32-bit deterministic cold-start micro-prior in [0.08, 0.22].
 * Ensures sparse/cold-start entities maintain reproducible non-degenerate
 * geometry without introducing non-deterministic RNG noise.
 */
export function fnv1aDeterministicPrior(seed: string, dimIndex: number): number {
  let hash = 2166136261 ^ Math.imul(dimIndex + 1, 16777619);
  for (let i = 0; i < seed.length; i++) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const unit = ((hash >>> 0) % 1000) / 1000;
  return Number((0.08 + unit * 0.14).toFixed(4));
}

export function l2Norm(vec: MentalSpaceVector): number {
  let sumSq = 0;
  for (const k of DIMENSION_KEYS) {
    const v = vec[k] || 0;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq);
}

/**
 * Projects a 12D Mental Space vector onto the unit hypersphere S^11.
 */
export function l2Normalize(vec: MentalSpaceVector): MentalSpaceVector {
  const norm = l2Norm(vec);
  if (norm <= 1e-9) return createZeroVector();
  const out = createZeroVector();
  for (const k of DIMENSION_KEYS) {
    out[k] = Number(((vec[k] || 0) / norm).toFixed(4));
  }
  return out;
}

export function dotProduct(a: MentalSpaceVector, b: MentalSpaceVector): number {
  let dot = 0;
  for (const k of DIMENSION_KEYS) {
    dot += (a[k] || 0) * (b[k] || 0);
  }
  return Number(dot.toFixed(4));
}

/**
 * Cosine similarity in [0, 1] for non-negative mental space vectors.
 * Returns 0 safely if either vector has zero L2 norm.
 */
export function cosineSimilarity(a: MentalSpaceVector, b: MentalSpaceVector): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (const k of DIMENSION_KEYS) {
    const va = a[k] || 0;
    const vb = b[k] || 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA <= 1e-9 || normB <= 1e-9) return 0;
  return clamp01(dot / (Math.sqrt(normA) * Math.sqrt(normB)));
}

/**
 * Angular similarity: 1 - (2 / pi) * arccos(cos(u, v)) in [0, 1] for non-negative vectors.
 * More discriminative than raw cosine when vectors cluster near high similarity (> 0.85).
 */
export function angularSimilarity(a: MentalSpaceVector, b: MentalSpaceVector): number {
  const cos = Math.max(-1, Math.min(1, cosineSimilarity(a, b)));
  if (l2Norm(a) <= 1e-9 || l2Norm(b) <= 1e-9) return 0;
  const angle = Math.acos(cos);
  return clamp01(1 - (2 * angle) / Math.PI);
}

export function euclideanDistance(a: MentalSpaceVector, b: MentalSpaceVector): number {
  let sumSq = 0;
  for (const k of DIMENSION_KEYS) {
    const diff = (a[k] || 0) - (b[k] || 0);
    sumSq += diff * diff;
  }
  return Number(Math.sqrt(sumSq).toFixed(4));
}

/**
 * Bounded Euclidean similarity: 1 / (1 + ||a - b||_2) in (0, 1].
 */
export function euclideanSimilarity(a: MentalSpaceVector, b: MentalSpaceVector): number {
  return clamp01(1 / (1 + euclideanDistance(a, b)));
}

export function computeSimilarityMetrics(
  a: MentalSpaceVector,
  b: MentalSpaceVector
): SimilarityMetrics {
  const dist = euclideanDistance(a, b);
  return {
    cosine: cosineSimilarity(a, b),
    angular: angularSimilarity(a, b),
    euclidean: clamp01(1 / (1 + dist)),
    l2_distance: dist,
    dot_product: dotProduct(a, b),
  };
}

/**
 * Computes per-axis geometric synergy sqrt(a_i * b_i) and absolute delta |a_i - b_i|
 * across all 12 axes for fully explainable similarity attribution.
 */
export function computeAxisContributions(
  a: MentalSpaceVector,
  b: MentalSpaceVector
): AxisContribution[] {
  return DIMENSION_KEYS.map((dim) => {
    const va = clamp01(a[dim] || 0);
    const vb = clamp01(b[dim] || 0);
    return {
      dimension: dim,
      label: DIMENSION_META_BY_KEY[dim].label,
      value_a: va,
      value_b: vb,
      joint_synergy: Number(Math.sqrt(va * vb).toFixed(4)),
      absolute_delta: Number(Math.abs(va - vb).toFixed(4)),
    };
  });
}

export function getTopDimensions(
  vec: MentalSpaceVector,
  topN = 3
): Array<{ meta: MentalDimensionMeta; score: number }> {
  return [...MENTAL_DIMENSIONS]
    .map((meta) => ({ meta, score: clamp01(vec[meta.key] || 0) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topN);
}

export function getSharedDominantDimensions(
  a: MentalSpaceVector,
  b: MentalSpaceVector,
  topN = 3
): MentalDimensionMeta[] {
  return [...MENTAL_DIMENSIONS]
    .map((meta) => ({
      meta,
      synergy: Math.sqrt((a[meta.key] || 0) * (b[meta.key] || 0)),
    }))
    .sort((x, y) => y.synergy - x.synergy)
    .slice(0, topN)
    .map((x) => x.meta);
}

/**
 * Computes the symmetric N x N pairwise cosine similarity matrix across any
 * mixed set of Users, Posts, and Activities projected into the unified 12D space.
 */
export function computePairwiseSimilarityMatrix(
  entities: Array<{
    id: string;
    label: string;
    type: 'user' | 'post' | 'activity';
    vector: MentalSpaceVector;
  }>
): PairwiseMatrixResult {
  const started = performance.now();
  const n = entities.length;
  const matrix: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  let offDiagSum = 0;
  let offDiagCount = 0;

  for (let i = 0; i < n; i++) {
    matrix[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(entities[i].vector, entities[j].vector);
      matrix[i][j] = sim;
      matrix[j][i] = sim;
      offDiagSum += sim;
      offDiagCount++;
    }
  }

  return {
    entity_ids: entities.map((e) => e.id),
    entity_labels: entities.map((e) => e.label),
    entity_types: entities.map((e) => e.type),
    matrix,
    mean_off_diagonal_cosine:
      offDiagCount > 0 ? Number((offDiagSum / offDiagCount).toFixed(4)) : 1,
    computed_ms: Number(Math.max(0.05, performance.now() - started).toFixed(3)),
  };
}

export function averageVectors(vectors: MentalSpaceVector[]): MentalSpaceVector {
  if (vectors.length === 0) return createZeroVector();
  const sum = createZeroVector();
  for (const v of vectors) {
    for (const k of DIMENSION_KEYS) {
      sum[k] += v[k] || 0;
    }
  }
  const out = createZeroVector();
  for (const k of DIMENSION_KEYS) {
    out[k] = clamp01(sum[k] / vectors.length);
  }
  return out;
}

export function describeDimensionList(keys: MentalDimensionKey[]): string {
  return keys.map((k) => DIMENSION_META_BY_KEY[k]?.label || k).join(' & ');
}
