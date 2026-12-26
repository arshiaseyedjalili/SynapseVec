/**
 * SynapseVec — Core Scientific Data Contracts
 * 12-Dimensional Latent Mental & Behavioral Space Engine
 */

export type MentalDimensionKey =
  | 'mindfulness_calm'
  | 'physical_vitality'
  | 'social_harmony'
  | 'sleep_recovery'
  | 'stress_resilience'
  | 'focus_cognition'
  | 'habit_consistency'
  | 'purpose_growth'
  | 'tech_innovation'
  | 'creative_expression'
  | 'gamified_drive'
  | 'altruism_support';

export type BehavioralDomain = 'cognitive' | 'physical' | 'social' | 'hybrid';

export interface MentalDimensionMeta {
  key: MentalDimensionKey;
  index: number;
  label: string;
  shortLabel: string;
  domain: BehavioralDomain;
  description: string;
}

/**
 * Bounded vector in [0, 1]^12 representing an entity's position in
 * SynapseVec's 12-Dimensional Mental & Behavioral Space.
 */
export type MentalSpaceVector = Record<MentalDimensionKey, number>;

export interface BehavioralTelemetry {
  /** Cumulative physical / endurance activity score (e.g., distance, workout load) */
  physical_index: number;
  /** Cumulative mindfulness, breathwork, and cognitive recovery score */
  mindfulness_index: number;
  /** Cumulative community interaction, peer support, and social participation score */
  social_index: number;
  /** General progression / gamified reward accumulation */
  reward_index: number;
  /** Progression tier / consistency level (0..10+) */
  consistency_level: number;
  /** Optional gamified / spatial collection items owned by user */
  collection_tags?: string[];
}

export interface UserProfile {
  id: string;
  handle: string;
  display_name: string;
  bio: string;
  region?: string;
  is_private: boolean;
  is_active: boolean;
  followers_count: number;
  following_count: number;
  telemetry: BehavioralTelemetry;
  /** Optional sensitive fields that MUST NEVER leak from privacy-verified outputs */
  private_metadata?: {
    email?: string;
    phone?: string;
    exact_coordinates?: string;
    biomarker_notes?: string;
  };
}

export type ActivityCategory =
  | 'running'
  | 'strength'
  | 'meditation'
  | 'breathwork'
  | 'sleep_recovery'
  | 'deep_focus'
  | 'journaling'
  | 'creative_flow'
  | 'social_circle'
  | 'challenge';

export interface ActivityRecord {
  id: string;
  title: string;
  description: string;
  category: ActivityCategory;
  duration_min: number;
  intensity: 'low' | 'moderate' | 'high';
  tags: string[];
  reward_weights?: {
    physical?: number;
    mindfulness?: number;
    social?: number;
  };
  is_active: boolean;
}

export type PostFormat = 'post' | 'reel' | 'task_log' | 'reflection' | 'audio';

export interface PostItem {
  id: string;
  author_id: string;
  author_handle: string;
  caption: string;
  format: PostFormat;
  tags: string[];
  created_at: string;
  like_count: number;
  comment_count: number;
  support_gifts_count: number;
  has_media: boolean;
  is_approved: boolean;
}

export interface SocialEdge {
  source_user_id: string;
  target_user_id: string;
  accepted: boolean;
  circle_id?: string;
}

export type BehavioralEventType =
  | 'VIEWED_POST'
  | 'LIKED_POST'
  | 'SHARED_POST'
  | 'COMMENTED_POST'
  | 'COMPLETED_REEL'
  | 'NOT_INTERESTED'
  | 'HIDDEN_POST'
  | 'REPORTED_POST'
  | 'COMPLETED_ACTIVITY'
  | 'SKIPPED_ACTIVITY'
  | 'COMPLETED_MEDITATION'
  | 'COMPLETED_BREATHWORK'
  | 'COMPLETED_JOURNALING'
  | 'LOGGED_SLEEP'
  | 'MOOD_CHECKIN';

export interface BehavioralEvent {
  event_id: string;
  user_id: string;
  event_type: BehavioralEventType;
  entity_type: 'post' | 'activity' | 'mood' | 'sleep';
  entity_id: string;
  timestamp: string;
  metadata?: {
    mood_score?: number; // 1..5
    sleep_hours?: number;
    skip_reason?: string;
    completion_rate?: number;
  };
}

export interface SynapseDataset {
  users: UserProfile[];
  posts: PostItem[];
  activities: ActivityRecord[];
  edges: SocialEdge[];
  events: BehavioralEvent[];
}

export interface SimilarityMetrics {
  cosine: number;
  angular: number;
  euclidean: number;
  l2_distance: number;
  dot_product: number;
}

export interface AxisContribution {
  dimension: MentalDimensionKey;
  label: string;
  value_a: number;
  value_b: number;
  joint_synergy: number;
  absolute_delta: number;
}

export interface EntityComparisonResult {
  entity_a_id: string;
  entity_b_id: string;
  metrics: SimilarityMetrics;
  shared_top_axes: AxisContribution[];
  divergent_axes: AxisContribution[];
  all_axes: AxisContribution[];
}

export interface PairwiseMatrixResult {
  entity_ids: string[];
  entity_labels: string[];
  entity_types: Array<'user' | 'post' | 'activity'>;
  matrix: number[][];
  mean_off_diagonal_cosine: number;
  computed_ms: number;
}

export interface PostScoreBreakdown {
  semantic_cosine: number;
  creator_mental_alignment: number;
  social_graph_affinity: number;
  session_intent_boost: number;
  freshness_decay: number;
  engagement_quality: number;
  wellbeing_lift: number;
  negative_feedback_penalty: number;
  mmr_diversity_adjustment: number;
  raw_relevance_score: number;
  final_calibrated_score: number;
}

export interface RankedPostMatch {
  rank: number;
  post: PostItem;
  post_vector: MentalSpaceVector;
  score: number;
  exploration_tier: 'core_70' | 'related_20' | 'exploration_10';
  shared_dimensions: MentalDimensionKey[];
  reason_codes: string[];
  explanation: string;
  breakdown: PostScoreBreakdown;
}

export interface PeerAffinityBreakdown {
  mental_space_cosine: number;
  behavioral_cadence_cosine: number;
  dominant_axis_synergy: number;
  social_graph_proximity: number;
  activity_richness_sync: number;
  regional_context_affinity: number;
  privacy_dampening: number;
  final_affinity_score: number;
}

export interface RankedPeerMatch {
  rank: number;
  candidate_id: string;
  display_name: string;
  handle: string;
  region: string;
  is_private: boolean;
  introduction_mode: 'direct_connect' | 'mutual_consent_request';
  privacy_verified: boolean;
  affinity_score: number;
  compatibility_percent: number;
  mutual_connections_count: number;
  shared_dimensions: MentalDimensionKey[];
  reason_codes: string[];
  explanation: string;
  icebreaker: string;
  breakdown: PeerAffinityBreakdown;
  mental_vector: MentalSpaceVector;
}

export interface RankedActivityMatch {
  rank: number;
  activity: ActivityRecord;
  activity_vector: MentalSpaceVector;
  score: number;
  mental_cosine: number;
  balance_gap_boost: number;
  fatigue_adjusted: boolean;
  shared_dimensions: MentalDimensionKey[];
  explanation: string;
}

export interface MentalCluster {
  cluster_id: number;
  archetype_label: string;
  dominant_dimensions: MentalDimensionKey[];
  centroid: MentalSpaceVector;
  member_ids: string[];
  cohesion_cosine: number;
}

export interface VectorCacheMetrics {
  post_hits: number;
  post_misses: number;
  user_hits: number;
  user_misses: number;
  activity_hits: number;
  activity_misses: number;
  query_hits: number;
  query_misses: number;
  cached_entries: number;
  hit_ratio_percent: number;
}

export interface BenchmarkReport {
  engine_version: string;
  evaluated_users: number;
  evaluated_posts: number;
  evaluated_activities: number;
  ndcg_at_5: number | null;
  mrr: number | null;
  intra_list_diversity_ild: number;
  calibration_kl_divergence: number;
  snips_counterfactual_utility: number | null;
  relevance_source: string;
  judged_users: number;
  snips_status: "unavailable_no_logged_policy";
  exposure_gini: number;
  dpp_log_det_volume: number;
  axis_coverage_ratio: number;
  privacy_leaks_detected: number;
  privacy_audited_profiles: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  strategy_comparison?: Record<
    string,
    {
      ndcg_at_5: number | null;
      ild: number;
      calibration_kl: number;
      exposure_gini: number;
      dpp_log_det: number;
    }
  >;
  cache_metrics: VectorCacheMetrics;
  generated_at: string;
}
