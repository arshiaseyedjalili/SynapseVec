/**
 * SynapseVec — 12D Mental Space Multi-Signal Encoder & L1 Vector Cache
 *
 * Maps heterogeneous behavioral entities — Users, Posts, Structured Activities,
 * and Free-Text Queries — into a single unified [0, 1]^12 latent geometry.
 */

import { DIMENSION_KEYS, SEMANTIC_LEXICON } from './dimensions';
import { ColdStartMode, InputControlPolicy } from './controlPolicy';
import {
  clamp01,
  createZeroVector,
  fnv1aDeterministicPrior,
  getTopDimensions,
  logNormalize,
} from './metrics';
import {
  ActivityRecord,
  MentalDimensionKey,
  MentalSpaceVector,
  PostItem,
  UserProfile,
  VectorCacheMetrics,
} from './types';

// ---------------------------------------------------------------------------
// Content-Addressable L1 Vector Cache (Bounded FIFO/LRU eviction)
// ---------------------------------------------------------------------------

const MAX_CACHE_PER_STORE = 2000;

const userCache = new Map<string, MentalSpaceVector>();
const postCache = new Map<string, MentalSpaceVector>();
const activityCache = new Map<string, MentalSpaceVector>();
const queryCache = new Map<string, MentalSpaceVector>();

let userHits = 0;
let userMisses = 0;
let postHits = 0;
let postMisses = 0;
let activityHits = 0;
let activityMisses = 0;
let queryHits = 0;
let queryMisses = 0;

function setBoundedCache(
  store: Map<string, MentalSpaceVector>,
  key: string,
  value: MentalSpaceVector
): void {
  if (store.size >= MAX_CACHE_PER_STORE) {
    const oldestKey = store.keys().next().value;
    if (oldestKey !== undefined) store.delete(oldestKey);
  }
  store.set(key, { ...value });
}

export function clearVectorCache(resetCounters = false): void {
  userCache.clear();
  postCache.clear();
  activityCache.clear();
  queryCache.clear();
  if (resetCounters) {
    userHits = 0;
    userMisses = 0;
    postHits = 0;
    postMisses = 0;
    activityHits = 0;
    activityMisses = 0;
    queryHits = 0;
    queryMisses = 0;
  }
}

export function getVectorCacheMetrics(): VectorCacheMetrics {
  const totalHits = userHits + postHits + activityHits + queryHits;
  const totalMisses = userMisses + postMisses + activityMisses + queryMisses;
  const total = totalHits + totalMisses;
  return {
    post_hits: postHits,
    post_misses: postMisses,
    user_hits: userHits,
    user_misses: userMisses,
    activity_hits: activityHits,
    activity_misses: activityMisses,
    query_hits: queryHits,
    query_misses: queryMisses,
    cached_entries: userCache.size + postCache.size + activityCache.size + queryCache.size,
    hit_ratio_percent: total > 0 ? Number(((totalHits / total) * 100).toFixed(1)) : 100,
  };
}

// ---------------------------------------------------------------------------
// Semantic Signal Extraction (Tokenized + Exponential Saturation)
// ---------------------------------------------------------------------------

/**
 * Extracts bounded semantic affinities per dimension using tokenized phrase matching
 * and exponential saturation: s(m) = 0.65 * (1 - exp(-0.48 * m)).
 * Prevents repeated keyword stuffing while preserving multi-cue richness.
 */
export function extractSemanticSignals(text: string): Partial<MentalSpaceVector> {
  const normalized = (text || '').toLowerCase().trim();
  if (!normalized) return {};

  const tokens = new Set(normalized.split(/[^a-z0-9_-]+/).filter(Boolean));
  const scores: Partial<MentalSpaceVector> = {};

  for (const dim of DIMENSION_KEYS) {
    const lexicon = SEMANTIC_LEXICON[dim];
    let matches = 0;
    for (const term of lexicon) {
      if (term.includes('-')) {
        if (normalized.includes(term) || normalized.includes(term.replace(/-/g, ' '))) {
          matches += 1;
        }
      } else if (tokens.has(term)) {
        matches += 1;
      }
    }
    if (matches > 0) {
      scores[dim] = Number((0.65 * (1 - Math.exp(-0.48 * matches))).toFixed(4));
    }
  }

  return scores;
}

// ---------------------------------------------------------------------------
// 1. Free-Text Query Encoder
// ---------------------------------------------------------------------------

export function encodeTextQuery(
  text: string,
  priorVector?: MentalSpaceVector
): MentalSpaceVector {
  const clean = (text || '').trim();
  const cacheKey = `q:${clean.toLowerCase()}`;
  if (!priorVector) {
    const cached = queryCache.get(cacheKey);
    if (cached) {
      queryHits++;
      return { ...cached };
    }
  }
  queryMisses++;

  const vec = createZeroVector();
  const signals = extractSemanticSignals(clean);
  let anySignal = false;

  for (const dim of DIMENSION_KEYS) {
    const sig = signals[dim] || 0;
    if (sig > 0) anySignal = true;
    const base = priorVector ? priorVector[dim] * 0.35 : 0.14;
    vec[dim] = clamp01(base + sig * 0.86);
  }

  if (!anySignal) {
    for (let i = 0; i < DIMENSION_KEYS.length; i++) {
      const k = DIMENSION_KEYS[i];
      const prior = fnv1aDeterministicPrior(clean || 'neutral_query', i);
      vec[k] = priorVector
        ? clamp01(priorVector[k] * 0.75 + prior * 0.25)
        : clamp01(0.18 + prior);
    }
  }

  if (!priorVector) {
    setBoundedCache(queryCache, cacheKey, vec);
  }
  return vec;
}

// ---------------------------------------------------------------------------
// 2. Structured Activity Encoder
// ---------------------------------------------------------------------------

const CATEGORY_PRIORS: Record<ActivityRecord['category'], Partial<MentalSpaceVector>> = {
  running: { physical_vitality: 0.56, habit_consistency: 0.26, stress_resilience: 0.18, gamified_drive: 0.16 },
  strength: { physical_vitality: 0.54, habit_consistency: 0.28, purpose_growth: 0.2 },
  meditation: { mindfulness_calm: 0.58, stress_resilience: 0.32, focus_cognition: 0.22, sleep_recovery: 0.18 },
  breathwork: { mindfulness_calm: 0.5, stress_resilience: 0.44, sleep_recovery: 0.24 },
  sleep_recovery: { sleep_recovery: 0.62, mindfulness_calm: 0.28, stress_resilience: 0.26 },
  deep_focus: { focus_cognition: 0.56, purpose_growth: 0.28, tech_innovation: 0.22, habit_consistency: 0.2 },
  journaling: { purpose_growth: 0.52, mindfulness_calm: 0.28, stress_resilience: 0.24, creative_expression: 0.18 },
  creative_flow: { creative_expression: 0.58, mindfulness_calm: 0.22, focus_cognition: 0.2 },
  social_circle: { social_harmony: 0.56, altruism_support: 0.34, purpose_growth: 0.18 },
  challenge: { gamified_drive: 0.54, habit_consistency: 0.32, physical_vitality: 0.24, purpose_growth: 0.22 },
};

export function encodeActivity(activity: ActivityRecord): MentalSpaceVector {
  const cacheKey = `a:${activity.id}:${activity.category}:${activity.intensity}:${activity.duration_min}:${activity.tags.join(',')}:${activity.title}`;
  const cached = activityCache.get(cacheKey);
  if (cached) {
    activityHits++;
    return { ...cached };
  }
  activityMisses++;

  const vec = createZeroVector();
  const seed = `activity:${activity.id}:${activity.category}`;

  // Baseline cold-start geometric stability
  for (let i = 0; i < DIMENSION_KEYS.length; i++) {
    vec[DIMENSION_KEYS[i]] = fnv1aDeterministicPrior(seed, i) * 0.65;
  }

  // Category structural priors
  const catPrior = CATEGORY_PRIORS[activity.category] || {};
  for (const dim of DIMENSION_KEYS) {
    if (catPrior[dim]) vec[dim] += catPrior[dim]!;
  }

  // Semantic signal from title, description, and tags
  const sem = extractSemanticSignals(
    `${activity.title} ${activity.description} ${activity.tags.join(' ')}`
  );
  for (const dim of DIMENSION_KEYS) {
    if (sem[dim]) vec[dim] += sem[dim]! * 0.72;
  }

  // Intensity & reward weighting
  if (activity.intensity === 'high') {
    vec.physical_vitality += 0.12;
    vec.gamified_drive += 0.1;
  } else if (activity.intensity === 'low') {
    vec.mindfulness_calm += 0.1;
    vec.sleep_recovery += 0.1;
  }

  const rw = activity.reward_weights;
  if (rw) {
    if (rw.physical) vec.physical_vitality += logNormalize(rw.physical, 100) * 0.22;
    if (rw.mindfulness) vec.mindfulness_calm += logNormalize(rw.mindfulness, 100) * 0.22;
    if (rw.social) vec.social_harmony += logNormalize(rw.social, 100) * 0.22;
  }

  for (const dim of DIMENSION_KEYS) {
    vec[dim] = clamp01(vec[dim]);
  }

  setBoundedCache(activityCache, cacheKey, vec);
  return vec;
}

// ---------------------------------------------------------------------------
// 3. Post / Media Content Encoder
// ---------------------------------------------------------------------------

export function encodePost(
  post: PostItem,
  authorVector?: MentalSpaceVector
): MentalSpaceVector {
  const authorSig = authorVector
    ? `${authorVector.mindfulness_calm.toFixed(2)}:${authorVector.physical_vitality.toFixed(2)}:${authorVector.tech_innovation.toFixed(2)}`
    : 'none';
  const cacheKey = `p:${post.id}:${post.author_id}:${post.format}:${post.like_count}:${post.comment_count}:${post.support_gifts_count}:${post.tags.join(',')}:${post.caption.slice(0, 80)}:${authorSig}`;

  const cached = postCache.get(cacheKey);
  if (cached) {
    postHits++;
    return { ...cached };
  }
  postMisses++;

  const vec = createZeroVector();
  const seed = `post:${post.id}:${post.author_id}`;

  // 38% creator-affinity prior when author's 12D vector is available
  if (authorVector) {
    for (const dim of DIMENSION_KEYS) {
      vec[dim] = authorVector[dim] * 0.38;
    }
  } else {
    for (let i = 0; i < DIMENSION_KEYS.length; i++) {
      vec[DIMENSION_KEYS[i]] = fnv1aDeterministicPrior(seed, i);
    }
  }

  // Semantic signal from caption & tags
  const sem = extractSemanticSignals(`${post.caption} ${post.tags.join(' ')}`);
  for (const dim of DIMENSION_KEYS) {
    if (sem[dim]) {
      vec[dim] += sem[dim]! * 0.88;
    }
  }

  // Format structural cues
  if (post.format === 'task_log') {
    vec.habit_consistency += 0.34;
    vec.purpose_growth += 0.24;
    vec.physical_vitality += 0.16;
  } else if (post.format === 'reel') {
    vec.creative_expression += 0.38;
    vec.social_harmony += 0.2;
  } else if (post.format === 'reflection') {
    vec.mindfulness_calm += 0.3;
    vec.purpose_growth += 0.28;
    vec.stress_resilience += 0.18;
  } else if (post.format === 'audio') {
    vec.creative_expression += 0.32;
    vec.mindfulness_calm += 0.26;
    vec.sleep_recovery += 0.2;
  } else {
    vec.social_harmony += 0.22;
    vec.mindfulness_calm += 0.12;
  }

  // Pro-social community signals (gifts, mentions, active dialogue)
  if (post.support_gifts_count > 0) {
    vec.altruism_support += 0.28;
    vec.gamified_drive += 0.18;
  }
  if (post.comment_count >= 3 || post.like_count >= 8) {
    vec.social_harmony += 0.2;
  }
  if (post.caption.includes('@')) {
    vec.social_harmony += 0.18;
    vec.altruism_support += 0.16;
  }

  for (const dim of DIMENSION_KEYS) {
    vec[dim] = clamp01(vec[dim]);
  }

  setBoundedCache(postCache, cacheKey, vec);
  return vec;
}

// ---------------------------------------------------------------------------
// 4. Unified 12D User Mental Space Encoder
// ---------------------------------------------------------------------------

function coldStartPrior(seed: string, dimIndex: number, mode: ColdStartMode = 'deterministic_fnv1a'): number {
  if (mode === 'strict_zero') return 0;
  if (mode === 'uniform_prior') return 0.15;
  return fnv1aDeterministicPrior(seed, dimIndex);
}

/**
 * Applies inference-time per-dimension steering multipliers from InputControlPolicy
 * while keeping every coordinate strictly bounded inside [0, 1]^12.
 */
export function applyInputDimensionSteering(
  vec: MentalSpaceVector,
  dimensionWeights?: Partial<Record<MentalDimensionKey, number>>
): MentalSpaceVector {
  if (!dimensionWeights || Object.keys(dimensionWeights).length === 0) {
    return { ...vec };
  }
  const steered = createZeroVector();
  for (const dim of DIMENSION_KEYS) {
    const mult = dimensionWeights[dim];
    steered[dim] = clamp01((vec[dim] || 0) * (typeof mult === 'number' ? mult : 1));
  }
  return steered;
}

/**
 * Projects a user into SynapseVec's 12-Dimensional Mental & Behavioral Space by fusing:
 *  1. Log-normalized behavioral telemetry indices & relative modality shares
 *  2. Authored post semantic & structural history
 *  3. Completed / engaged structured activity history
 *  4. Profile bio & identity semantics
 *  5. Time-decayed short-term session intent boosts & soft negative feedback penalties
 *  6. Optional inference-time InputControlPolicy (signal fusion weights, cold-start mode, axis steering)
 */
export function encodeUserMentalSpace(
  user: UserProfile,
  authoredPosts: PostItem[] = [],
  completedActivities: ActivityRecord[] = [],
  sessionBoosts?: Partial<MentalSpaceVector>,
  negativePenalties?: Partial<MentalSpaceVector>,
  inputControl?: InputControlPolicy
): MentalSpaceVector {
  const boostSig = sessionBoosts
    ? DIMENSION_KEYS.map((k) => (sessionBoosts[k] || 0).toFixed(3)).join(',')
    : '0';
  const penSig = negativePenalties
    ? DIMENSION_KEYS.map((k) => (negativePenalties[k] || 0).toFixed(3)).join(',')
    : '0';
  const ctrlSig = inputControl
    ? `${inputControl.cold_start_mode}:${Object.values(inputControl.signal_fusion).join(',')}:${DIMENSION_KEYS.map((k) => inputControl.dimension_weights[k] ?? 1).join(',')}`
    : 'default';
  const t = user.telemetry;
  const cacheKey = `u:${user.id}:${t.physical_index}:${t.mindfulness_index}:${t.social_index}:${t.reward_index}:${t.consistency_level}:${user.followers_count}:${user.following_count}:${user.bio}:p${authoredPosts.length}:a${completedActivities.length}:${boostSig}:${penSig}:${ctrlSig}`;

  const cached = userCache.get(cacheKey);
  if (cached) {
    userHits++;
    return { ...cached };
  }
  userMisses++;

  const fusion = inputControl?.signal_fusion || {
    telemetry_weight: 1.0,
    posts_weight: 1.0,
    activities_weight: 1.0,
    bio_weight: 1.0,
    session_intent_weight: 1.0,
  };
  const csMode: ColdStartMode = inputControl?.cold_start_mode || 'deterministic_fnv1a';

  const vec = createZeroVector();
  const seed = `${user.id}:${user.handle}`;

  // 1. Behavioral telemetry normalization & modality ratios
  const physNorm = logNormalize(t.physical_index, 50000);
  const mindNorm = logNormalize(t.mindfulness_index, 1200);
  const socNorm = logNormalize(t.social_index, 1200);
  const rewNorm = logNormalize(t.reward_index, 5000);
  const lvlNorm = clamp01((t.consistency_level || 0) / 10);

  const totalModality = t.physical_index + t.mindfulness_index + t.social_index;
  const physShare = totalModality > 0 ? t.physical_index / totalModality : 1 / 3;
  const mindShare = totalModality > 0 ? t.mindfulness_index / totalModality : 1 / 3;
  const socShare = totalModality > 0 ? t.social_index / totalModality : 1 / 3;

  const tw = fusion.telemetry_weight;
  vec.mindfulness_calm = (0.22 + mindNorm * 0.45 + mindShare * 0.2) * tw;
  vec.physical_vitality = (0.2 + physNorm * 0.5 + physShare * 0.2) * tw;
  vec.social_harmony =
    (0.18 +
      socNorm * 0.35 +
      socShare * 0.16 +
      logNormalize(user.followers_count + user.following_count, 30) * 0.24) *
    tw;
  vec.sleep_recovery = (0.2 + mindNorm * 0.32) * tw + coldStartPrior(seed, 3, csMode);
  vec.stress_resilience = (0.22 + mindNorm * 0.34 + physNorm * 0.16) * tw + coldStartPrior(seed, 4, csMode);
  vec.focus_cognition = (0.2 + mindNorm * 0.28 + lvlNorm * 0.24) * tw + coldStartPrior(seed, 5, csMode);
  vec.habit_consistency =
    (0.18 +
      lvlNorm * 0.34 +
      logNormalize(authoredPosts.length + completedActivities.length, 16) * 0.26 +
      rewNorm * 0.14) *
    tw;
  vec.purpose_growth = (0.22 + rewNorm * 0.24 + lvlNorm * 0.24 + (mindNorm + physNorm) * 0.12) * tw;
  vec.tech_innovation = 0.16 * tw + coldStartPrior(seed, 8, csMode);
  vec.creative_expression =
    (0.18 +
      logNormalize(
        authoredPosts.filter((p) => p.format === 'reel' || p.format === 'audio').length,
        5
      ) *
        0.34) *
      tw +
    coldStartPrior(seed, 9, csMode);
  vec.gamified_drive = (0.18 + rewNorm * 0.34 + physNorm * 0.18) * tw;
  vec.altruism_support =
    (0.18 + socNorm * 0.3 + logNormalize(user.following_count, 18) * 0.2) * tw +
    coldStartPrior(seed, 11, csMode);

  // Gamified / spatial collection items boost
  if (t.collection_tags && t.collection_tags.length > 0 && tw > 0) {
    vec.gamified_drive += Math.min(0.28, t.collection_tags.length * 0.08) * tw;
    const joined = t.collection_tags.join(' ').toLowerCase();
    if (joined.includes('botanical') || joined.includes('garden') || joined.includes('nature')) {
      vec.creative_expression += 0.14 * tw;
      vec.mindfulness_calm += 0.1 * tw;
    }
  }

  // 2. Bio & identity semantic signals
  if (fusion.bio_weight > 0) {
    const bioSignals = extractSemanticSignals(`${user.bio} ${user.handle}`);
    for (const dim of DIMENSION_KEYS) {
      if (bioSignals[dim]) vec[dim] += bioSignals[dim]! * fusion.bio_weight;
    }
  }

  // 3. Authored posts semantic aggregation
  if (fusion.posts_weight > 0) {
    for (const post of authoredPosts) {
      const pSignals = extractSemanticSignals(`${post.caption} ${post.tags.join(' ')}`);
      for (const dim of DIMENSION_KEYS) {
        if (pSignals[dim]) vec[dim] += pSignals[dim]! * 0.34 * fusion.posts_weight;
      }
      if (post.format === 'task_log') {
        vec.habit_consistency += 0.1 * fusion.posts_weight;
        vec.purpose_growth += 0.08 * fusion.posts_weight;
      }
      if (post.format === 'reel' || post.format === 'audio') {
        vec.creative_expression += 0.12 * fusion.posts_weight;
      }
    }
  }

  // 4. Completed activity history aggregation
  if (fusion.activities_weight > 0) {
    for (const act of completedActivities) {
      const actVec = encodeActivity(act);
      for (const dim of DIMENSION_KEYS) {
        if (actVec[dim] > 0.45) {
          vec[dim] += (actVec[dim] - 0.35) * 0.28 * fusion.activities_weight;
        }
      }
    }
  }

  // 5. Short-term session boosts & soft negative feedback adjustments
  for (const dim of DIMENSION_KEYS) {
    const boost = (sessionBoosts?.[dim] || 0) * fusion.session_intent_weight;
    const penalty = negativePenalties?.[dim] || 0;
    vec[dim] = clamp01(vec[dim] + boost - penalty);
  }

  // 6. Apply inference-time per-dimension steering weights
  const finalVec = applyInputDimensionSteering(vec, inputControl?.dimension_weights);
  setBoundedCache(userCache, cacheKey, finalVec);
  return finalVec;
}

/**
 * Derives a human-readable behavioral archetype from a user's 12D vector & telemetry.
 */
export function classifyMentalArchetype(
  user: UserProfile,
  vector: MentalSpaceVector
): { archetype: string; primary_axes: MentalDimensionKey[] } {
  const { physical_index: p, mindfulness_index: m, social_index: s } = user.telemetry;
  const top = getTopDimensions(vector, 3);
  const primaryAxes = top.map((t) => t.meta.key);

  if (p >= 1200 && m >= 500 && s >= 400) {
    return { archetype: 'Omni-Balanced Wellness Master', primary_axes: primaryAxes };
  }
  if (vector.tech_innovation >= 0.72 && vector.physical_vitality >= 0.72) {
    return { archetype: 'Systems Builder & Endurance Athlete', primary_axes: primaryAxes };
  }
  if (p > m * 3 && p > 500) {
    return { archetype: 'Physical Vitality & Endurance Pioneer', primary_axes: primaryAxes };
  }
  if (m >= p && m >= s && m > 150) {
    return { archetype: 'Mindfulness & Cognitive Focus Seeker', primary_axes: primaryAxes };
  }
  if (s > p && s > m && s > 150) {
    return { archetype: 'Community Catalyst & Social Connector', primary_axes: primaryAxes };
  }
  return {
    archetype: `${top[0].meta.shortLabel} & ${top[1].meta.shortLabel} Explorer`,
    primary_axes: primaryAxes,
  };
}
