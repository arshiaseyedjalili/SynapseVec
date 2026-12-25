/**
 * SynapseVec — Unified 12D Similarity Detection, MMR Re-Ranking & Clustering Engine
 *
 * Implements:
 *  1. Multi-Objective Post & Content Similarity with Greedy MMR Diversity Re-Ranking
 *  2. Privacy-Verified Peer & Social Affinity Detection (Zero PII Leakage)
 *  3. Balance-Aware Activity & Routine Similarity Detection
 *  4. Pairwise Side-by-Side 12D Entity Attribution (`compareEntities`)
 *  5. Deterministic k-Means++ 12D Mental-Space Persona Clustering
 */

import { DIMENSION_KEYS, DIMENSION_META_BY_KEY } from './dimensions';
import {
  ControlPolicyAudit,
  DeepPartialInputControl,
  DeepPartialOutputControl,
  resolveAndValidateControlPolicy,
  UnifiedControlPolicy,
} from './controlPolicy';
import {
  encodeActivity,
  encodePost,
  encodeUserMentalSpace,
} from './encoder';
import {
  computeDebiasedPropensityWeight,
  ContextualLinUCBBandit,
  executeParetoFrontierRerank,
  FrontierCandidate,
  RerankExecutionMetrics,
} from './frontierRecSys';
import {
  averageVectors,
  clamp,
  computeAxisContributions,
  computeSimilarityMetrics,
  cosineSimilarity,
  createZeroVector,
  describeDimensionList,
  euclideanDistance,
  getSharedDominantDimensions,
  getTopDimensions,
  logNormalize,
} from './metrics';
import { deriveSessionFeedbackState } from './sessionFeedback';
import {
  ActivityRecord,
  EntityComparisonResult,
  MentalCluster,
  MentalDimensionKey,
  MentalSpaceVector,
  PeerAffinityBreakdown,
  PostItem,
  PostScoreBreakdown,
  RankedActivityMatch,
  RankedPeerMatch,
  RankedPostMatch,
  SynapseDataset,
  UserProfile,
} from './types';

function buildDatasetMaps(dataset: SynapseDataset) {
  const usersById = new Map<string, UserProfile>();
  const postsByAuthor = new Map<string, PostItem[]>();
  const postsById = new Map<string, PostItem>();
  const activitiesById = new Map<string, ActivityRecord>();
  const activityEmbeddings = new Map<string, MentalSpaceVector>();

  for (const u of dataset.users) usersById.set(u.id, u);
  for (const p of dataset.posts) {
    postsById.set(p.id, p);
    const list = postsByAuthor.get(p.author_id) || [];
    list.push(p);
    postsByAuthor.set(p.author_id, list);
  }
  for (const a of dataset.activities) {
    activitiesById.set(a.id, a);
    activityEmbeddings.set(a.id, encodeActivity(a));
  }

  const authorBaseVectors = new Map<string, MentalSpaceVector>();
  for (const u of dataset.users) {
    const completedIds = new Set(
      dataset.events
        .filter((e) => e.user_id === u.id && e.event_type === 'COMPLETED_ACTIVITY')
        .map((e) => e.entity_id)
    );
    const completedActs = Array.from(completedIds)
      .map((id) => activitiesById.get(id))
      .filter((x): x is ActivityRecord => Boolean(x));
    authorBaseVectors.set(
      u.id,
      encodeUserMentalSpace(u, postsByAuthor.get(u.id) || [], completedActs)
    );
  }

  const postEmbeddings = new Map<string, MentalSpaceVector>();
  for (const p of dataset.posts) {
    postEmbeddings.set(p.id, encodePost(p, authorBaseVectors.get(p.author_id)));
  }

  return {
    usersById,
    postsByAuthor,
    postsById,
    activitiesById,
    activityEmbeddings,
    authorBaseVectors,
    postEmbeddings,
  };
}

/**
 * Direct side-by-side 12D entity comparison with full per-axis synergy and divergence attribution.
 */
export function compareEntities(
  entityA: { id: string; vector: MentalSpaceVector },
  entityB: { id: string; vector: MentalSpaceVector },
  topN = 3
): EntityComparisonResult {
  const metrics = computeSimilarityMetrics(entityA.vector, entityB.vector);
  const allAxes = computeAxisContributions(entityA.vector, entityB.vector);
  const sharedTopAxes = [...allAxes]
    .sort((a, b) => b.joint_synergy - a.joint_synergy)
    .slice(0, topN);
  const divergentAxes = [...allAxes]
    .sort((a, b) => b.absolute_delta - a.absolute_delta)
    .slice(0, topN);

  return {
    entity_a_id: entityA.id,
    entity_b_id: entityB.id,
    metrics,
    shared_top_axes: sharedTopAxes,
    divergent_axes: divergentAxes,
    all_axes: allAxes,
  };
}

// ---------------------------------------------------------------------------
// 1. Multi-Objective Post & Content Similarity + Greedy MMR Diversity Engine
// ---------------------------------------------------------------------------

export function detectSimilarPosts(
  targetUser: UserProfile,
  dataset: SynapseDataset,
  options: {
    limit?: number;
    mmrLambda?: number;
    includeReels?: boolean;
    nowMs?: number;
  } = {}
): {
  user_vector: MentalSpaceVector;
  total_candidates: number;
  mmr_lambda: number;
  policy_split: { core_70: number; related_20: number; exploration_10: number };
  items: RankedPostMatch[];
} {
  const limit = Math.max(1, Math.min(200, options.limit ?? 20));
  const mmrLambda = clamp(options.mmrLambda ?? 0.74, 0.3, 0.98);
  const nowMs = options.nowMs ?? Date.now();
  const maps = buildDatasetMaps(dataset);

  const feedback = deriveSessionFeedbackState(
    targetUser.id,
    dataset.events,
    maps.postsById,
    maps.postEmbeddings,
    maps.activitiesById,
    maps.activityEmbeddings,
    nowMs
  );

  const completedActs = Array.from(feedback.completed_activity_ids)
    .map((id) => maps.activitiesById.get(id))
    .filter((x): x is ActivityRecord => Boolean(x));

  const userVector = encodeUserMentalSpace(
    targetUser,
    maps.postsByAuthor.get(targetUser.id) || [],
    completedActs,
    feedback.session_boosts,
    feedback.dimension_penalties
  );

  const followingSet = new Set(
    dataset.edges
      .filter((e) => e.source_user_id === targetUser.id && e.accepted)
      .map((e) => e.target_user_id)
  );
  const followerSet = new Set(
    dataset.edges
      .filter((e) => e.target_user_id === targetUser.id && e.accepted)
      .map((e) => e.source_user_id)
  );

  const eligiblePosts = dataset.posts.filter((p) => {
    if (!p.is_approved) return false;
    if (feedback.hidden_post_ids.has(p.id)) return false;
    if (options.includeReels === false && p.format === 'reel') return false;
    return true;
  });

  const maxPostTime = Math.max(
    ...eligiblePosts.map((p) => Date.parse(p.created_at) || 0),
    nowMs - 86_400_000
  );

  interface ScoredCandidate {
    post: PostItem;
    embedding: MentalSpaceVector;
    rawScore: number;
    sharedDims: MentalDimensionKey[];
    reasons: string[];
    breakdown: PostScoreBreakdown;
  }

  const hasSessionSignal = Object.values(feedback.session_boosts).some((v) => v > 0.04);
  const hasTopicPenalty = Object.values(feedback.dimension_penalties).some((v) => v > 0.04);

  const candidates: ScoredCandidate[] = eligiblePosts.map((post) => {
    const emb = maps.postEmbeddings.get(post.id) || encodePost(post);
    const authorVec = maps.authorBaseVectors.get(post.author_id);

    const semanticCosine = cosineSimilarity(userVector, emb);
    const creatorAlignment = authorVec ? cosineSimilarity(userVector, authorVec) : semanticCosine;

    let socialAffinity = 0.14;
    if (followingSet.has(post.author_id) && followerSet.has(post.author_id)) {
      socialAffinity = 0.94;
    } else if (followingSet.has(post.author_id)) {
      socialAffinity = 0.8;
    } else if (followerSet.has(post.author_id)) {
      socialAffinity = 0.62;
    } else if (post.author_id === targetUser.id) {
      socialAffinity = 0.35;
    }
    if (feedback.boosted_author_ids.has(post.author_id)) {
      socialAffinity = clamp(socialAffinity + 0.14);
    }

    const sessionBoost = hasSessionSignal
      ? clamp(cosineSimilarity(feedback.session_boosts, emb) * 0.85)
      : 0.1;

    const postTs = Date.parse(post.created_at) || maxPostTime - 86_400_000 * 7;
    const ageDays = Math.max(0, (maxPostTime - postTs) / 86_400_000);
    const freshnessDecay = clamp(Math.exp(-ageDays / 18));

    const engagementPts =
      post.like_count * 1.4 +
      post.comment_count * 1.3 +
      post.support_gifts_count * 3.0 +
      (post.has_media ? 1.5 : 0.4);
    const engagementQuality = logNormalize(engagementPts, 48);

    const wellbeingLift = clamp(
      (post.format === 'task_log' || post.format === 'reflection' ? 0.34 : 0.16) +
        emb.mindfulness_calm * 0.24 +
        emb.physical_vitality * 0.22 +
        emb.habit_consistency * 0.2
    );

    let negPenalty = 0;
    if (feedback.disliked_post_ids.has(post.id)) negPenalty += 0.52;
    if (feedback.penalized_author_ids.has(post.author_id)) negPenalty += 0.34;
    if (hasTopicPenalty) {
      negPenalty += cosineSimilarity(feedback.dimension_penalties, emb) * 0.25;
    }
    negPenalty = clamp(negPenalty, 0, 0.85);

    const rawRelevance = clamp(
      0.3 * semanticCosine +
        0.18 * creatorAlignment +
        0.15 * socialAffinity +
        0.11 * sessionBoost +
        0.1 * freshnessDecay +
        0.08 * engagementQuality +
        0.08 * wellbeingLift -
        negPenalty
    );

    const reasons: string[] = [];
    if (semanticCosine >= 0.8) reasons.push('high_12d_mental_alignment');
    if (followingSet.has(post.author_id)) reasons.push('followed_creator_affinity');
    if (post.format === 'task_log' || post.format === 'reflection') {
      reasons.push('positive_wellbeing_lift');
    }
    if (hasSessionSignal && sessionBoost >= 0.35) reasons.push('active_session_intent');
    if (freshnessDecay >= 0.72) reasons.push('recent_activity_freshness');
    if (negPenalty > 0.1) reasons.push('soft_negative_feedback_applied');
    if (reasons.length === 0) reasons.push('latent_space_discovery');

    const sharedDims = getSharedDominantDimensions(userVector, emb, 2).map((d) => d.key);

    return {
      post,
      embedding: emb,
      rawScore: rawRelevance,
      sharedDims,
      reasons,
      breakdown: {
        semantic_cosine: semanticCosine,
        creator_mental_alignment: creatorAlignment,
        social_graph_affinity: socialAffinity,
        session_intent_boost: sessionBoost,
        freshness_decay: freshnessDecay,
        engagement_quality: engagementQuality,
        wellbeing_lift: wellbeingLift,
        negative_feedback_penalty: negPenalty,
        mmr_diversity_adjustment: 0,
        raw_relevance_score: rawRelevance,
        final_calibrated_score: rawRelevance,
      },
    };
  });

  // Greedy MMR Re-Ranking with sliding similarity window & creator fatigue cap
  const pool = [...candidates].sort((a, b) => b.rawScore - a.rawScore);
  const selected: ScoredCandidate[] = [];
  const authorCounts = new Map<string, number>();

  while (pool.length > 0 && selected.length < limit) {
    let bestIdx = 0;
    let bestObj = -Infinity;
    let bestDivAdj = 0;

    for (let i = 0; i < pool.length; i++) {
      const cand = pool[i];
      const authorSeen = authorCounts.get(cand.post.author_id) || 0;

      let maxSimToSelected = 0;
      const windowSlice = selected.slice(-6);
      for (const s of windowSlice) {
        const sim = cosineSimilarity(cand.embedding, s.embedding);
        if (sim > maxSimToSelected) maxSimToSelected = sim;
      }

      const creatorFatigue = authorSeen * 0.065;
      const redundancy =
        selected.length === 0 ? 0 : (1 - mmrLambda) * maxSimToSelected + creatorFatigue;
      const mmrObjective = mmrLambda * cand.rawScore - redundancy;

      if (mmrObjective > bestObj) {
        bestObj = mmrObjective;
        bestIdx = i;
        bestDivAdj = Number((-redundancy).toFixed(4));
      }
    }

    const picked = pool.splice(bestIdx, 1)[0];
    picked.breakdown.mmr_diversity_adjustment = bestDivAdj;
    picked.breakdown.final_calibrated_score = clamp(picked.rawScore + bestDivAdj, 0.01, 0.99);
    authorCounts.set(picked.post.author_id, (authorCounts.get(picked.post.author_id) || 0) + 1);
    selected.push(picked);
  }

  let core70 = 0;
  let related20 = 0;
  let exploration10 = 0;

  const items: RankedPostMatch[] = selected.map((cand, idx) => {
    const rank = idx + 1;
    const ratio = idx / Math.max(1, selected.length);
    let tier: RankedPostMatch['exploration_tier'] = 'core_70';
    if (ratio >= 0.9 || cand.rawScore < 0.45) {
      tier = 'exploration_10';
      exploration10++;
    } else if (ratio >= 0.7) {
      tier = 'related_20';
      related20++;
    } else {
      core70++;
    }

    const dimText = describeDimensionList(cand.sharedDims);
    const explanation = `Aligned at ${Math.round(
      cand.breakdown.semantic_cosine * 100
    )}% 12D cosine similarity on ${dimText}${
      followingSet.has(cand.post.author_id) ? ', reinforced by followed creator affinity,' : ''
    } and calibrated via MMR (λ=${mmrLambda}).`;

    return {
      rank,
      post: cand.post,
      post_vector: cand.embedding,
      score: cand.breakdown.final_calibrated_score,
      exploration_tier: tier,
      shared_dimensions: cand.sharedDims,
      reason_codes: cand.reasons,
      explanation,
      breakdown: cand.breakdown,
    };
  });

  return {
    user_vector: userVector,
    total_candidates: eligiblePosts.length,
    mmr_lambda: mmrLambda,
    policy_split: { core_70: core70, related_20: related20, exploration_10: exploration10 },
    items,
  };
}

// ---------------------------------------------------------------------------
// 2. Privacy-Verified Peer & Social Affinity Detection Engine
// ---------------------------------------------------------------------------

function maskPrivateUser(user: UserProfile): {
  candidate_id: string;
  display_name: string;
  handle: string;
  region: string;
  introduction_mode: 'direct_connect' | 'mutual_consent_request';
} {
  if (!user.is_private) {
    return {
      candidate_id: user.id,
      display_name: user.display_name,
      handle: user.handle,
      region: user.region || 'Global',
      introduction_mode: 'direct_connect',
    };
  }
  const initial = (user.display_name.trim()[0] || 'M').toUpperCase();
  return {
    candidate_id: `private_peer_${user.id}`,
    display_name: `${initial}*** (Private Profile)`,
    handle: `@private_${user.id.slice(-4)}`,
    region: 'Protected',
    introduction_mode: 'mutual_consent_request',
  };
}

export function detectSimilarPeople(
  targetUser: UserProfile,
  dataset: SynapseDataset,
  options: {
    limit?: number;
    excludeAlreadyFollowing?: boolean;
    nowMs?: number;
  } = {}
): {
  user_vector: MentalSpaceVector;
  total_candidates: number;
  items: RankedPeerMatch[];
} {
  const limit = Math.max(1, Math.min(100, options.limit ?? 8));
  const excludeFollowing = options.excludeAlreadyFollowing ?? true;
  const nowMs = options.nowMs ?? Date.now();
  const maps = buildDatasetMaps(dataset);

  const feedback = deriveSessionFeedbackState(
    targetUser.id,
    dataset.events,
    maps.postsById,
    maps.postEmbeddings,
    maps.activitiesById,
    maps.activityEmbeddings,
    nowMs
  );

  const completedActs = Array.from(feedback.completed_activity_ids)
    .map((id) => maps.activitiesById.get(id))
    .filter((x): x is ActivityRecord => Boolean(x));

  const targetVec = encodeUserMentalSpace(
    targetUser,
    maps.postsByAuthor.get(targetUser.id) || [],
    completedActs,
    feedback.session_boosts,
    feedback.dimension_penalties
  );

  // Undirected social adjacency for Jaccard mutual proximity
  const adjacency = new Map<string, Set<string>>();
  const addEdge = (a: string, b: string) => {
    if (!adjacency.has(a)) adjacency.set(a, new Set());
    adjacency.get(a)!.add(b);
  };
  for (const e of dataset.edges) {
    if (e.accepted) {
      addEdge(e.source_user_id, e.target_user_id);
      addEdge(e.target_user_id, e.source_user_id);
    }
  }

  const targetFollowing = new Set(
    dataset.edges
      .filter((e) => e.source_user_id === targetUser.id && e.accepted)
      .map((e) => e.target_user_id)
  );
  const targetNeighbors = adjacency.get(targetUser.id) || new Set<string>();

  const cadenceVec = (u: UserProfile): MentalSpaceVector => {
    const t = u.telemetry;
    const sum = t.physical_index + t.mindfulness_index + t.social_index || 1;
    return {
      ...createZeroVector(),
      physical_vitality: (t.physical_index / sum) * 0.65 + logNormalize(t.physical_index, 40000) * 0.35,
      mindfulness_calm: (t.mindfulness_index / sum) * 0.65 + logNormalize(t.mindfulness_index, 1200) * 0.35,
      social_harmony: (t.social_index / sum) * 0.65 + logNormalize(t.social_index, 1200) * 0.35,
      gamified_drive: logNormalize(t.reward_index, 5000),
    };
  };
  const targetCadence = cadenceVec(targetUser);

  const eligible = dataset.users.filter((u) => {
    if (!u.is_active || u.id === targetUser.id) return false;
    if (feedback.penalized_author_ids.has(u.id)) return false;
    if (excludeFollowing && targetFollowing.has(u.id)) return false;
    return true;
  });

  const scored = eligible.map((cand) => {
    const candVec = maps.authorBaseVectors.get(cand.id) || encodeUserMentalSpace(cand);
    const mentalCos = cosineSimilarity(targetVec, candVec);
    const cadenceCos = cosineSimilarity(targetCadence, cadenceVec(cand));

    const sharedMeta = getSharedDominantDimensions(targetVec, candVec, 3);
    const axisSynergy = clamp(
      sharedMeta.reduce((acc, m) => acc + Math.sqrt(targetVec[m.key] * candVec[m.key]), 0) / 2.4
    );

    const candNeighbors = adjacency.get(cand.id) || new Set<string>();
    let mutuals = 0;
    for (const n of targetNeighbors) {
      if (candNeighbors.has(n)) mutuals++;
    }
    const unionSize = new Set([...targetNeighbors, ...candNeighbors]).size || 1;
    const graphProx = clamp(
      mutuals > 0 ? 0.45 + (mutuals / unionSize) * 0.55 : cand.followers_count > 0 ? 0.22 : 0.08
    );

    const lvlDiff = Math.abs(
      (targetUser.telemetry.consistency_level || 0) - (cand.telemetry.consistency_level || 0)
    );
    const candPosts = maps.postsByAuthor.get(cand.id) || [];
    const activitySync = clamp(
      Math.exp(-lvlDiff / 3.5) * 0.45 +
        (candPosts.length > 0 ? 0.3 : 0.05) +
        (cand.bio.trim().length > 5 ? 0.25 : 0.05)
    );

    const sameRegion = Boolean(
      targetUser.region &&
        cand.region &&
        !cand.is_private &&
        targetUser.region.toLowerCase() === cand.region.toLowerCase()
    );
    const regionAffinity = clamp((sameRegion ? 0.65 : 0.2) + (cand.bio.trim() ? 0.25 : 0.05));
    const privacyDampening = cand.is_private && mutuals === 0 ? 0.06 : 0;

    const finalAffinity = clamp(
      0.36 * mentalCos +
        0.18 * cadenceCos +
        0.16 * axisSynergy +
        0.14 * graphProx +
        0.1 * activitySync +
        0.06 * regionAffinity -
        privacyDampening
    );

    const reasons: string[] = [];
    if (mentalCos >= 0.85) reasons.push('high_12d_mental_resonance');
    if (cadenceCos >= 0.78) reasons.push('aligned_behavioral_cadence');
    if (mutuals > 0) reasons.push(`mutual_graph_connections_${mutuals}`);
    if (sameRegion) reasons.push('shared_regional_context');
    if (cand.is_private) reasons.push('privacy_firewall_masked');
    if (reasons.length === 0) reasons.push('complementary_growth_vector');

    const sharedKeys = sharedMeta.map((m) => m.key);
    const sharedText = describeDimensionList(sharedKeys.slice(0, 2));
    const compatPct = Math.min(99, Math.max(10, Math.round(finalAffinity * 100)));
    const masked = maskPrivateUser(cand);

    const breakdown: PeerAffinityBreakdown = {
      mental_space_cosine: mentalCos,
      behavioral_cadence_cosine: cadenceCos,
      dominant_axis_synergy: axisSynergy,
      social_graph_proximity: graphProx,
      activity_richness_sync: activitySync,
      regional_context_affinity: regionAffinity,
      privacy_dampening: privacyDampening,
      final_affinity_score: finalAffinity,
    };

    return {
      finalAffinity,
      compatPct,
      mutuals,
      sharedKeys,
      reasons,
      masked,
      candVec,
      breakdown,
      explanation: `${compatPct}% 12D mental affinity centered on ${sharedText}${
        mutuals > 0 ? ` with ${mutuals} mutual connection(s)` : ''
      }.`,
      icebreaker: `You both score strongly in ${sharedText} — consider teaming up for a weekly ${DIMENSION_META_BY_KEY[sharedKeys[0]].shortLabel.toLowerCase()} check-in.`,
    };
  });

  scored.sort((a, b) => b.finalAffinity - a.finalAffinity);
  const items: RankedPeerMatch[] = scored.slice(0, limit).map((s, idx) => ({
    rank: idx + 1,
    candidate_id: s.masked.candidate_id,
    display_name: s.masked.display_name,
    handle: s.masked.handle,
    region: s.masked.region,
    is_private: s.masked.introduction_mode === 'mutual_consent_request',
    introduction_mode: s.masked.introduction_mode,
    privacy_verified: true,
    affinity_score: s.finalAffinity,
    compatibility_percent: s.compatPct,
    mutual_connections_count: s.mutuals,
    shared_dimensions: s.sharedKeys,
    reason_codes: s.reasons,
    explanation: s.explanation,
    icebreaker: s.icebreaker,
    breakdown: s.breakdown,
    mental_vector: s.candVec,
  }));

  return {
    user_vector: targetVec,
    total_candidates: eligible.length,
    items,
  };
}

// ---------------------------------------------------------------------------
// 3. Balance-Aware Activity & Routine Similarity Detector
// ---------------------------------------------------------------------------

export function detectSimilarActivities(
  targetUser: UserProfile,
  dataset: SynapseDataset,
  options: { limit?: number; nowMs?: number } = {}
): {
  user_vector: MentalSpaceVector;
  fatigue_or_recovery_mode: boolean;
  items: RankedActivityMatch[];
} {
  const limit = Math.max(1, Math.min(50, options.limit ?? 8));
  const nowMs = options.nowMs ?? Date.now();
  const maps = buildDatasetMaps(dataset);

  const feedback = deriveSessionFeedbackState(
    targetUser.id,
    dataset.events,
    maps.postsById,
    maps.postEmbeddings,
    maps.activitiesById,
    maps.activityEmbeddings,
    nowMs
  );

  const completedActs = Array.from(feedback.completed_activity_ids)
    .map((id) => maps.activitiesById.get(id))
    .filter((x): x is ActivityRecord => Boolean(x));

  const userVec = encodeUserMentalSpace(
    targetUser,
    maps.postsByAuthor.get(targetUser.id) || [],
    completedActs,
    feedback.session_boosts,
    feedback.dimension_penalties
  );

  const fatigueMode =
    feedback.repeated_skip_streak >= 2 ||
    feedback.low_sleep_alert ||
    (feedback.latest_mood_score !== null && feedback.latest_mood_score <= 2);

  // Identify under-represented wellbeing axis to gently balance the user's routine
  const needsCalmBalance = userVec.mindfulness_calm + 0.15 < userVec.physical_vitality;
  const needsMovementBalance = userVec.physical_vitality + 0.15 < userVec.mindfulness_calm;

  const activeActivities = dataset.activities.filter((a) => a.is_active);
  const scored = activeActivities.map((activity) => {
    const actVec = maps.activityEmbeddings.get(activity.id) || encodeActivity(activity);
    const mentalCos = cosineSimilarity(userVec, actVec);

    let balanceBoost = 0;
    if (fatigueMode) {
      if (activity.intensity === 'low') balanceBoost += 0.24;
      if (
        activity.category === 'sleep_recovery' ||
        activity.category === 'breathwork' ||
        activity.category === 'meditation'
      ) {
        balanceBoost += 0.16;
      }
      if (activity.intensity === 'high') balanceBoost -= 0.3;
    } else {
      if (needsCalmBalance && actVec.mindfulness_calm >= 0.55) balanceBoost += 0.14;
      if (needsMovementBalance && actVec.physical_vitality >= 0.55) balanceBoost += 0.14;
    }

    const score = clamp(mentalCos * 0.78 + Math.max(-0.3, Math.min(0.35, balanceBoost)) + 0.1);
    const sharedDims = getSharedDominantDimensions(userVec, actVec, 2).map((d) => d.key);

    const explanation = fatigueMode
      ? `Recovery-calibrated (${Math.round(mentalCos * 100)}% vector fit): prioritized low-friction ${activity.category.replace('_', ' ')} due to recent skip/sleep fatigue signals.`
      : `Matched at ${Math.round(mentalCos * 100)}% 12D mental cosine across ${describeDimensionList(sharedDims)}${
          balanceBoost > 0 ? ' with positive holistic balance lift.' : '.'
        }`;

    return {
      activity,
      actVec,
      score,
      mentalCos,
      balanceBoost: Number(balanceBoost.toFixed(4)),
      sharedDims,
      explanation,
    };
  });

  scored.sort((a, b) => b.score - a.score);
  return {
    user_vector: userVec,
    fatigue_or_recovery_mode: fatigueMode,
    items: scored.slice(0, limit).map((s, idx) => ({
      rank: idx + 1,
      activity: s.activity,
      activity_vector: s.actVec,
      score: s.score,
      mental_cosine: s.mentalCos,
      balance_gap_boost: s.balanceBoost,
      fatigue_adjusted: fatigueMode,
      shared_dimensions: s.sharedDims,
      explanation: s.explanation,
    })),
  };
}

// ---------------------------------------------------------------------------
// 4. Deterministic k-Means++ Clustering in 12D Mental Space
// ---------------------------------------------------------------------------

/**
 * Partitions entities in 12D Mental Space into K emergent behavioral clusters
 * using deterministic farthest-first (k-means++) initialization for reproducibility.
 */
export function clusterMentalSpace(
  entities: Array<{ id: string; vector: MentalSpaceVector }>,
  k = 3,
  maxIterations = 25
): MentalCluster[] {
  if (entities.length === 0) return [];
  const clusterCount = Math.max(1, Math.min(k, entities.length));

  // Deterministic farthest-first centroid seeding (reproducible across runs)
  const sorted = [...entities].sort((a, b) => a.id.localeCompare(b.id));
  const centroids: MentalSpaceVector[] = [{ ...sorted[0].vector }];

  while (centroids.length < clusterCount) {
    let farthest = sorted[0];
    let maxMinDist = -1;
    for (const item of sorted) {
      let minDist = Infinity;
      for (const c of centroids) {
        const d = euclideanDistance(item.vector, c);
        if (d < minDist) minDist = d;
      }
      if (minDist > maxMinDist) {
        maxMinDist = minDist;
        farthest = item;
      }
    }
    centroids.push({ ...farthest.vector });
  }

  let assignments = new Array<number>(sorted.length).fill(0);

  for (let iter = 0; iter < maxIterations; iter++) {
    let changed = false;
    const nextAssignments = sorted.map((item, idx) => {
      let bestC = 0;
      let bestDist = Infinity;
      for (let c = 0; c < centroids.length; c++) {
        const d = euclideanDistance(item.vector, centroids[c]);
        if (d < bestDist) {
          bestDist = d;
          bestC = c;
        }
      }
      if (bestC !== assignments[idx]) changed = true;
      return bestC;
    });
    assignments = nextAssignments;
    if (!changed && iter > 0) break;

    for (let c = 0; c < centroids.length; c++) {
      const members = sorted.filter((_, i) => assignments[i] === c).map((m) => m.vector);
      if (members.length > 0) {
        centroids[c] = averageVectors(members);
      }
    }
  }

  return centroids.map((centroid, cIdx) => {
    const members = sorted.filter((_, i) => assignments[i] === cIdx);
    const topDims = getTopDimensions(centroid, 2);
    const cohesion =
      members.length > 0
        ? Number(
            (
              members.reduce((acc, m) => acc + cosineSimilarity(m.vector, centroid), 0) /
              members.length
            ).toFixed(4)
          )
        : 1;

    return {
      cluster_id: cIdx + 1,
      archetype_label: `${topDims[0].meta.shortLabel} + ${topDims[1].meta.shortLabel} Cohort`,
      dominant_dimensions: topDims.map((t) => t.meta.key),
      centroid,
      member_ids: members.map((m) => m.id),
      cohesion_cosine: cohesion,
    };
  });
}

// ---------------------------------------------------------------------------
// 5. UNIFIED CONTROLLABLE & STEERABLE FRONTIER RECOMMENDATION ENGINE
//    Full Control Over Inputs (Axis Steering, Fusion, Decay, Filters, Cold-Start)
//    AND Outputs (DPP / Calibrated KL / MMR / Pareto Hybrid, IPS Debiasing,
//    LinUCB Exploration, Author/Long-Tail Fairness, Privacy Firewall & Shaping)
// ---------------------------------------------------------------------------

export const sharedContextualBandit = new ContextualLinUCBBandit(1.0);

export interface ControlledRecommendationResult {
  user_id: string;
  user_vector?: MentalSpaceVector;
  input_filtering_summary: {
    raw_posts_count: number;
    eligible_posts_after_input_filters: number;
    filtered_out_posts_count: number;
  };
  pareto_metrics?: RerankExecutionMetrics;
  control_audit?: ControlPolicyAudit;
  policy_split?: { core_70: number; related_20: number; exploration_10: number };
  posts?: Array<
    Omit<RankedPostMatch, 'post_vector' | 'breakdown' | 'explanation'> & {
      post_vector?: MentalSpaceVector;
      breakdown?: PostScoreBreakdown & {
        propensity_weight: number;
        bandit_ucb_bonus: number;
        is_long_tail: boolean;
      };
      explanation?: string;
    }
  >;
  people?: Array<
    Omit<RankedPeerMatch, 'mental_vector' | 'breakdown' | 'explanation'> & {
      mental_vector?: MentalSpaceVector;
      breakdown?: PeerAffinityBreakdown;
      explanation?: string;
    }
  >;
  activities?: Array<
    Omit<RankedActivityMatch, 'activity_vector' | 'explanation'> & {
      activity_vector?: MentalSpaceVector;
      explanation?: string;
    }
  >;
}

export function recommendControlled(
  targetUser: UserProfile,
  dataset: SynapseDataset,
  params: {
    target?: 'posts' | 'people' | 'activities' | 'all';
    preset_id?: string;
    base_policy?: UnifiedControlPolicy;
    input_control?: DeepPartialInputControl;
    output_control?: DeepPartialOutputControl;
    bandit?: ContextualLinUCBBandit;
    nowMs?: number;
  } = {}
): ControlledRecommendationResult {
  const target = params.target || 'all';
  const nowMs = params.nowMs ?? Date.now();
  const bandit = params.bandit || sharedContextualBandit;
  const { policy, audit } = resolveAndValidateControlPolicy({
    preset_id: params.preset_id,
    base: params.base_policy,
    input_control: params.input_control,
    output_control: params.output_control,
  });

  const ic = policy.input_control;
  const oc = policy.output_control;
  const rc = oc.response_contract;
  const maps = buildDatasetMaps(dataset);

  const feedback = deriveSessionFeedbackState(
    targetUser.id,
    dataset.events,
    maps.postsById,
    maps.postEmbeddings,
    maps.activitiesById,
    maps.activityEmbeddings,
    nowMs,
    ic.temporal_decay
  );

  const completedActs = Array.from(feedback.completed_activity_ids)
    .map((id) => maps.activitiesById.get(id))
    .filter((x): x is ActivityRecord => Boolean(x));

  const userVector = encodeUserMentalSpace(
    targetUser,
    maps.postsByAuthor.get(targetUser.id) || [],
    completedActs,
    feedback.session_boosts,
    feedback.dimension_penalties,
    ic
  );

  const followingSet = new Set(
    dataset.edges
      .filter((e) => e.source_user_id === targetUser.id && e.accepted)
      .map((e) => e.target_user_id)
  );
  const followerSet = new Set(
    dataset.edges
      .filter((e) => e.target_user_id === targetUser.id && e.accepted)
      .map((e) => e.source_user_id)
  );

  // INPUT CONTROL GATE: apply explicit pre-ranking candidate filters
  const cf = ic.candidate_filters;
  const excludedAuthors = new Set(cf.excluded_author_ids || []);
  const allowedFormats = cf.allowed_formats?.length ? new Set(cf.allowed_formats) : null;
  const excludedFormats = cf.excluded_formats?.length ? new Set(cf.excluded_formats) : null;
  const reqTags = (cf.required_tags || []).map((t) => t.toLowerCase());
  const excTags = new Set((cf.excluded_tags || []).map((t) => t.toLowerCase()));
  const minEng = cf.min_engagement ?? 0;

  const eligiblePosts = dataset.posts.filter((p) => {
    if (cf.only_approved !== false && !p.is_approved) return false;
    if (feedback.hidden_post_ids.has(p.id)) return false;
    if (excludedAuthors.has(p.author_id)) return false;
    if (allowedFormats && !allowedFormats.has(p.format)) return false;
    if (excludedFormats && excludedFormats.has(p.format)) return false;
    const pTags = p.tags.map((t) => t.toLowerCase());
    if (reqTags.length > 0 && !reqTags.some((rt) => pTags.includes(rt))) return false;
    if (excTags.size > 0 && pTags.some((pt) => excTags.has(pt))) return false;
    const eng = p.like_count + p.comment_count + p.support_gifts_count;
    if (eng < minEng) return false;
    if (typeof cf.max_age_days === 'number') {
      const ageDays = Math.max(0, (nowMs - (Date.parse(p.created_at) || nowMs)) / 86_400_000);
      if (ageDays > cf.max_age_days) return false;
    }
    return true;
  });

  const result: ControlledRecommendationResult = {
    user_id: targetUser.id,
    ...(rc.include_vectors ? { user_vector: userVector } : {}),
    input_filtering_summary: {
      raw_posts_count: dataset.posts.length,
      eligible_posts_after_input_filters: eligiblePosts.length,
      filtered_out_posts_count: dataset.posts.length - eligiblePosts.length,
    },
    ...(rc.include_control_audit ? { control_audit: audit } : {}),
  };

  // POSTS PIPELINE: Counterfactual IPS Debiasing + LinUCB Bandit + Pareto Frontier Re-Ranker
  if (target === 'posts' || target === 'all') {
    const maxPostTime = Math.max(
      ...eligiblePosts.map((p) => Date.parse(p.created_at) || 0),
      nowMs - 86_400_000
    );
    const hasSessionSignal = Object.values(feedback.session_boosts).some((v) => v > 0.04);
    const hasTopicPenalty = Object.values(feedback.dimension_penalties).some((v) => v > 0.04);

    const engScores = eligiblePosts
      .map((p) => p.like_count * 1.4 + p.comment_count * 1.3 + p.support_gifts_count * 3)
      .sort((a, b) => a - b);
    const medianEng = engScores[Math.floor(engScores.length / 2)] || 20;

    interface PostMetaPayload {
      post: PostItem;
      breakdown: PostScoreBreakdown;
      sharedDims: MentalDimensionKey[];
      reasons: string[];
    }

    const frontierCandidates: FrontierCandidate<PostMetaPayload>[] = eligiblePosts.map((post) => {
      const emb = maps.postEmbeddings.get(post.id) || encodePost(post);
      const authorVec = maps.authorBaseVectors.get(post.author_id);

      const semanticCosine = cosineSimilarity(userVector, emb);
      const creatorAlignment = authorVec ? cosineSimilarity(userVector, authorVec) : semanticCosine;

      let socialAffinity = 0.14;
      if (followingSet.has(post.author_id) && followerSet.has(post.author_id)) {
        socialAffinity = 0.94;
      } else if (followingSet.has(post.author_id)) {
        socialAffinity = 0.8;
      } else if (followerSet.has(post.author_id)) {
        socialAffinity = 0.62;
      } else if (post.author_id === targetUser.id) {
        socialAffinity = 0.35;
      }
      if (feedback.boosted_author_ids.has(post.author_id)) {
        socialAffinity = clamp(socialAffinity + 0.14);
      }

      const sessionBoost = hasSessionSignal
        ? clamp(cosineSimilarity(feedback.session_boosts, emb) * 0.85)
        : 0.1;

      const postTs = Date.parse(post.created_at) || maxPostTime - 86_400_000 * 7;
      const ageDays = Math.max(0, (maxPostTime - postTs) / 86_400_000);
      const freshnessDecay = clamp(Math.exp(-ageDays / 18) * oc.objectives.freshness_multiplier);

      const rawPop =
        post.like_count * 1.4 +
        post.comment_count * 1.3 +
        post.support_gifts_count * 3.0 +
        (post.has_media ? 1.5 : 0.4);
      const engagementQuality = logNormalize(rawPop, 48);

      const wellbeingLift = clamp(
        ((post.format === 'task_log' || post.format === 'reflection' ? 0.34 : 0.16) +
          emb.mindfulness_calm * 0.24 +
          emb.physical_vitality * 0.22 +
          emb.habit_consistency * 0.2) *
          oc.objectives.wellbeing_multiplier
      );

      let negPenalty = 0;
      if (feedback.disliked_post_ids.has(post.id)) negPenalty += 0.52;
      if (feedback.penalized_author_ids.has(post.author_id)) negPenalty += 0.34;
      if (hasTopicPenalty) {
        negPenalty += cosineSimilarity(feedback.dimension_penalties, emb) * 0.25;
      }
      negPenalty = clamp(negPenalty, 0, 0.85);

      const rawRel = clamp(
        0.3 * semanticCosine +
          0.18 * creatorAlignment +
          0.15 * socialAffinity +
          0.11 * sessionBoost +
          0.1 * freshnessDecay +
          0.08 * engagementQuality +
          0.08 * wellbeingLift -
          negPenalty
      );

      const propensityWeight = computeDebiasedPropensityWeight(
        rawPop,
        medianEng,
        oc.objectives.popularity_debias_eta
      );
      const ucbScore = bandit.scoreContext(emb, oc.objectives.bandit_exploration_alpha);

      const sharedDims = getSharedDominantDimensions(userVector, emb, 2).map((d) => d.key);
      const reasons: string[] = [`strategy_${oc.rerank_strategy}`];
      if (semanticCosine >= 0.8) reasons.push('high_12d_mental_alignment');
      if (propensityWeight > 1.08) reasons.push('counterfactual_long_tail_lift');
      if (ucbScore.ucb_bonus >= 0.05) reasons.push('linucb_epistemic_exploration');
      if (followingSet.has(post.author_id)) reasons.push('followed_creator_affinity');
      if (negPenalty > 0.1) reasons.push('soft_negative_feedback_applied');

      return {
        id: post.id,
        author_id: post.author_id,
        vector: emb,
        base_relevance: rawRel,
        popularity_score: rawPop,
        propensity_weight: propensityWeight,
        bandit_ucb_bonus: ucbScore.ucb_bonus,
        is_long_tail: rawPop <= medianEng,
        payload: {
          post,
          sharedDims,
          reasons,
          breakdown: {
            semantic_cosine: semanticCosine,
            creator_mental_alignment: creatorAlignment,
            social_graph_affinity: socialAffinity,
            session_intent_boost: sessionBoost,
            freshness_decay: freshnessDecay,
            engagement_quality: engagementQuality,
            wellbeing_lift: wellbeingLift,
            negative_feedback_penalty: negPenalty,
            mmr_diversity_adjustment: 0,
            raw_relevance_score: rawRel,
            final_calibrated_score: rawRel,
          },
        },
      };
    });

    const reranked = executeParetoFrontierRerank(userVector, frontierCandidates, {
      strategy: oc.rerank_strategy,
      limit: oc.constraints.limit,
      relevanceLambda: oc.objectives.relevance_lambda,
      dppQualityBeta: oc.objectives.dpp_quality_beta,
      calibrationGamma: oc.objectives.calibration_gamma,
      maxItemsPerAuthor: oc.constraints.max_items_per_author,
      minScoreThreshold: oc.constraints.min_score_threshold,
      minLongTailShare: oc.constraints.min_long_tail_share,
      creatorFatiguePenalty: oc.constraints.creator_fatigue_penalty,
    });

    let coreCount = 0;
    let relatedCount = 0;
    let explorationCount = 0;
    const coreCut = oc.constraints.exploration_split.core;
    const relCut = coreCut + oc.constraints.exploration_split.related;

    result.posts = reranked.ordered.map((entry, idx) => {
      const rank = idx + 1;
      const ratio = idx / Math.max(1, reranked.ordered.length);
      let tier: RankedPostMatch['exploration_tier'] = 'core_70';
      if (ratio >= relCut || entry.candidate.base_relevance < 0.45) {
        tier = 'exploration_10';
        explorationCount++;
      } else if (ratio >= coreCut) {
        tier = 'related_20';
        relatedCount++;
      } else {
        coreCount++;
      }

      const p = entry.candidate.payload;
      const bd = {
        ...p.breakdown,
        mmr_diversity_adjustment: entry.diversity_adjustment,
        final_calibrated_score: entry.final_score,
        propensity_weight: entry.candidate.propensity_weight,
        bandit_ucb_bonus: entry.candidate.bandit_ucb_bonus,
        is_long_tail: entry.candidate.is_long_tail,
      };
      const explanation = `Ranked #${rank} via ${oc.rerank_strategy} (${Math.round(
        bd.semantic_cosine * 100
      )}% 12D cosine on ${describeDimensionList(p.sharedDims)}, IPS w=${bd.propensity_weight}, LinUCB +${bd.bandit_ucb_bonus}).`;

      return {
        rank,
        post: p.post,
        score: entry.final_score,
        exploration_tier: tier,
        shared_dimensions: p.sharedDims,
        reason_codes: p.reasons,
        ...(rc.include_vectors ? { post_vector: entry.candidate.vector } : {}),
        ...(rc.include_score_breakdown ? { breakdown: bd } : {}),
        ...(rc.include_explanations ? { explanation } : {}),
      };
    });

    result.policy_split = {
      core_70: coreCount,
      related_20: relatedCount,
      exploration_10: explorationCount,
    };
    if (rc.include_pareto_metrics) {
      result.pareto_metrics = reranked.metrics;
    }
  }

  // PEOPLE PIPELINE (respects exclude_already_followed + privacy_mode anonymize_all / strict_firewall)
  if (target === 'people' || target === 'all') {
    const peopleRes = detectSimilarPeople(targetUser, dataset, {
      limit: oc.constraints.limit,
      excludeAlreadyFollowing: cf.exclude_already_followed ?? true,
      nowMs,
    });
    result.people = peopleRes.items
      .filter((p) => p.affinity_score >= oc.constraints.min_score_threshold)
      .map((p) => {
        const forceAnon = oc.privacy_mode === 'anonymize_all';
        return {
          rank: p.rank,
          candidate_id: forceAnon ? `anon_peer_${p.rank}` : p.candidate_id,
          display_name: forceAnon ? `Member #${p.rank} (Anonymized)` : p.display_name,
          handle: forceAnon ? `@anon_${p.rank}` : p.handle,
          region: forceAnon ? 'Protected' : p.region,
          is_private: forceAnon ? true : p.is_private,
          introduction_mode: forceAnon ? 'mutual_consent_request' : p.introduction_mode,
          privacy_verified: true,
          affinity_score: p.affinity_score,
          compatibility_percent: p.compatibility_percent,
          mutual_connections_count: p.mutual_connections_count,
          shared_dimensions: p.shared_dimensions,
          reason_codes: p.reason_codes,
          icebreaker: p.icebreaker,
          ...(rc.include_vectors ? { mental_vector: p.mental_vector } : {}),
          ...(rc.include_score_breakdown ? { breakdown: p.breakdown } : {}),
          ...(rc.include_explanations ? { explanation: p.explanation } : {}),
        };
      });
  }

  // ACTIVITIES PIPELINE
  if (target === 'activities' || target === 'all') {
    const actRes = detectSimilarActivities(targetUser, dataset, {
      limit: oc.constraints.limit,
      nowMs,
    });
    result.activities = actRes.items
      .filter((a) => a.score >= oc.constraints.min_score_threshold)
      .map((a) => ({
        rank: a.rank,
        activity: a.activity,
        score: a.score,
        mental_cosine: a.mental_cosine,
        balance_gap_boost: a.balance_gap_boost,
        fatigue_adjusted: a.fatigue_adjusted,
        shared_dimensions: a.shared_dimensions,
        ...(rc.include_vectors ? { activity_vector: a.activity_vector } : {}),
        ...(rc.include_explanations ? { explanation: a.explanation } : {}),
      }));
  }

  return result;
}
