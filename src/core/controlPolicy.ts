/**
 * SynapseVec — Controllable Input & Output Governance Policy Engine
 *
 * Enables real-time, inference-time steerability over BOTH:
 *  - Input Control Policy: axis weights, signal fusion ratios, decay half-lives,
 *    candidate pre-filters, cold-start priors, and strict schema validation.
 *  - Output Control Policy: frontier re-ranking strategy (DPP / Calibrated KL /
 *    MMR / Pareto Hybrid), objective trade-off sliders, popularity debiasing (IPS),
 *    LinUCB exploration alpha, fairness caps, privacy firewall, and response shaping.
 */

import { DIMENSION_KEYS } from './dimensions';
import { clamp } from './metrics';
import { MentalDimensionKey, PostFormat } from './types';

export type ColdStartMode = 'deterministic_fnv1a' | 'uniform_prior' | 'strict_zero';
export type RerankStrategy = 'pareto_hybrid' | 'dpp' | 'calibrated_kl' | 'mmr';
export type PrivacyMode = 'strict_firewall' | 'anonymize_all';

export interface InputControlPolicy {
  /** Per-axis steering multipliers in [0, 3.0] applied at inference time without retraining */
  dimension_weights: Partial<Record<MentalDimensionKey, number>>;
  /** Multi-signal fusion weights for user mental-space construction */
  signal_fusion: {
    telemetry_weight: number;
    posts_weight: number;
    activities_weight: number;
    bio_weight: number;
    session_intent_weight: number;
  };
  /** Exponential decay half-lives for online behavioral streams */
  temporal_decay: {
    session_half_life_min: number;
    negative_feedback_half_life_days: number;
  };
  /** Hard pre-ranking candidate gates */
  candidate_filters: {
    allowed_formats?: PostFormat[];
    excluded_formats?: PostFormat[];
    required_tags?: string[];
    excluded_tags?: string[];
    excluded_author_ids?: string[];
    max_age_days?: number | null;
    min_engagement?: number;
    exclude_already_followed?: boolean;
    only_approved?: boolean;
  };
  /** Cold-start tie-breaking strategy for sparse entities */
  cold_start_mode: ColdStartMode;
}

export interface OutputControlPolicy {
  /** Frontier re-ranking algorithm */
  rerank_strategy: RerankStrategy;
  /** Real-time Pareto multi-objective sliders */
  objectives: {
    /** Relevance vs. diversity balance in MMR / Hybrid [0.2, 0.98] */
    relevance_lambda: number;
    /** DPP quality-temperature beta scaling exp(beta * rel) [0.5, 6.0] */
    dpp_quality_beta: number;
    /** Steck KL-divergence calibration weight gamma [0.0, 0.85] */
    calibration_gamma: number;
    /** Counterfactual popularity debiasing exponent eta [0.0, 1.0] (0=off, 1=full IPS) */
    popularity_debias_eta: number;
    /** Contextual LinUCB epistemic uncertainty exploration alpha [0.0, 1.5] */
    bandit_exploration_alpha: number;
    /** Wellbeing / constructive outcome boost multiplier [0.0, 2.0] */
    wellbeing_multiplier: number;
    /** Freshness recency multiplier [0.0, 2.0] */
    freshness_multiplier: number;
  };
  /** Hard post-ranking fairness & business constraints */
  constraints: {
    limit: number;
    min_score_threshold: number;
    max_items_per_author: number;
    min_long_tail_share: number; // [0, 0.6] fraction of slots reserved for lower-popularity items
    creator_fatigue_penalty: number;
    exploration_split: {
      core: number;
      related: number;
      exploration: number;
    };
  };
  /** Privacy firewall enforcement level */
  privacy_mode: PrivacyMode;
  /** Output payload contract shaping */
  response_contract: {
    include_vectors: boolean;
    include_score_breakdown: boolean;
    include_explanations: boolean;
    include_pareto_metrics: boolean;
    include_control_audit: boolean;
  };
}

export interface UnifiedControlPolicy {
  preset_id?: string;
  input_control: InputControlPolicy;
  output_control: OutputControlPolicy;
}

export interface DeepPartialInputControl {
  dimension_weights?: Partial<Record<MentalDimensionKey, number>>;
  signal_fusion?: Partial<InputControlPolicy['signal_fusion']>;
  temporal_decay?: Partial<InputControlPolicy['temporal_decay']>;
  candidate_filters?: Partial<InputControlPolicy['candidate_filters']>;
  cold_start_mode?: ColdStartMode;
}

export interface DeepPartialOutputControl {
  rerank_strategy?: RerankStrategy;
  objectives?: Partial<OutputControlPolicy['objectives']>;
  constraints?: Partial<Omit<OutputControlPolicy['constraints'], 'exploration_split'>> & {
    exploration_split?: Partial<OutputControlPolicy['constraints']['exploration_split']>;
  };
  privacy_mode?: PrivacyMode;
  response_contract?: Partial<OutputControlPolicy['response_contract']>;
}

export interface ControlPolicyAudit {
  preset_applied: string;
  clamped_fields: string[];
  active_dimension_overrides: Partial<Record<MentalDimensionKey, number>>;
  active_input_filters: string[];
  rerank_strategy: RerankStrategy;
  privacy_mode: PrivacyMode;
  validated_at: string;
}

export interface PolicyPresetDefinition {
  preset_id: string;
  name: string;
  description: string;
  policy: UnifiedControlPolicy;
}

export const DEFAULT_INPUT_CONTROL: InputControlPolicy = {
  dimension_weights: {},
  signal_fusion: {
    telemetry_weight: 1.0,
    posts_weight: 1.0,
    activities_weight: 1.0,
    bio_weight: 1.0,
    session_intent_weight: 1.0,
  },
  temporal_decay: {
    session_half_life_min: 45,
    negative_feedback_half_life_days: 7,
  },
  candidate_filters: {
    allowed_formats: undefined,
    excluded_formats: undefined,
    required_tags: undefined,
    excluded_tags: undefined,
    excluded_author_ids: undefined,
    max_age_days: null,
    min_engagement: 0,
    exclude_already_followed: true,
    only_approved: true,
  },
  cold_start_mode: 'deterministic_fnv1a',
};

export const DEFAULT_OUTPUT_CONTROL: OutputControlPolicy = {
  rerank_strategy: 'pareto_hybrid',
  objectives: {
    relevance_lambda: 0.74,
    dpp_quality_beta: 2.2,
    calibration_gamma: 0.28,
    popularity_debias_eta: 0.35,
    bandit_exploration_alpha: 0.22,
    wellbeing_multiplier: 1.0,
    freshness_multiplier: 1.0,
  },
  constraints: {
    limit: 10,
    min_score_threshold: 0.0,
    max_items_per_author: 2,
    min_long_tail_share: 0.2,
    creator_fatigue_penalty: 0.065,
    exploration_split: {
      core: 0.7,
      related: 0.2,
      exploration: 0.1,
    },
  },
  privacy_mode: 'strict_firewall',
  response_contract: {
    include_vectors: true,
    include_score_breakdown: true,
    include_explanations: true,
    include_pareto_metrics: true,
    include_control_audit: true,
  },
};

export const POLICY_PRESETS: readonly PolicyPresetDefinition[] = [
  {
    preset_id: 'pareto_research_default',
    name: 'Pareto Frontier Balanced (Default)',
    description:
      'Jointly balances 12D relevance, DPP volume diversity, Steck KL calibration (gamma=0.28), moderate IPS debiasing (eta=0.35), and LinUCB exploration (alpha=0.22).',
    policy: {
      preset_id: 'pareto_research_default',
      input_control: DEFAULT_INPUT_CONTROL,
      output_control: DEFAULT_OUTPUT_CONTROL,
    },
  },
  {
    preset_id: 'dpp_maximum_diversity',
    name: 'DPP Maximum Spanning Diversity',
    description:
      'Uses exact Fast Greedy MAP Determinantal Point Processes with elevated LinUCB curiosity (alpha=0.45) to shatter echo chambers and span orthogonal mental axes.',
    policy: {
      preset_id: 'dpp_maximum_diversity',
      input_control: DEFAULT_INPUT_CONTROL,
      output_control: {
        ...DEFAULT_OUTPUT_CONTROL,
        rerank_strategy: 'dpp',
        objectives: {
          ...DEFAULT_OUTPUT_CONTROL.objectives,
          relevance_lambda: 0.58,
          dpp_quality_beta: 1.6,
          calibration_gamma: 0.2,
          popularity_debias_eta: 0.55,
          bandit_exploration_alpha: 0.45,
        },
        constraints: {
          ...DEFAULT_OUTPUT_CONTROL.constraints,
          max_items_per_author: 1,
          min_long_tail_share: 0.35,
        },
      },
    },
  },
  {
    preset_id: 'steck_strict_calibration',
    name: 'Steck Strict Distributional Calibration',
    description:
      'Minimizes smoothed KL-divergence between the user 12D profile distribution and the recommended list so proportional interests stay faithfully preserved.',
    policy: {
      preset_id: 'steck_strict_calibration',
      input_control: DEFAULT_INPUT_CONTROL,
      output_control: {
        ...DEFAULT_OUTPUT_CONTROL,
        rerank_strategy: 'calibrated_kl',
        objectives: {
          ...DEFAULT_OUTPUT_CONTROL.objectives,
          calibration_gamma: 0.62,
          popularity_debias_eta: 0.25,
          bandit_exploration_alpha: 0.12,
        },
      },
    },
  },
  {
    preset_id: 'counterfactual_fairness',
    name: 'Counterfactual Long-Tail Exposure Fairness',
    description:
      'Applies strong Inverse Propensity Debiasing (eta=0.80) and strict per-creator caps (max 1/author, 45% long-tail floor) to minimize Exposure Gini.',
    policy: {
      preset_id: 'counterfactual_fairness',
      input_control: DEFAULT_INPUT_CONTROL,
      output_control: {
        ...DEFAULT_OUTPUT_CONTROL,
        rerank_strategy: 'pareto_hybrid',
        objectives: {
          ...DEFAULT_OUTPUT_CONTROL.objectives,
          popularity_debias_eta: 0.8,
          bandit_exploration_alpha: 0.35,
          calibration_gamma: 0.3,
        },
        constraints: {
          ...DEFAULT_OUTPUT_CONTROL.constraints,
          max_items_per_author: 1,
          min_long_tail_share: 0.45,
        },
      },
    },
  },
  {
    preset_id: 'recovery_and_wellbeing',
    name: 'Wellbeing & Recovery Guardian',
    description:
      'Steers input axis weights toward sleep recovery, mindfulness calm, and stress resilience while doubling wellbeing lift in output scoring.',
    policy: {
      preset_id: 'recovery_and_wellbeing',
      input_control: {
        ...DEFAULT_INPUT_CONTROL,
        dimension_weights: {
          sleep_recovery: 1.85,
          mindfulness_calm: 1.65,
          stress_resilience: 1.6,
          gamified_drive: 0.55,
        },
      },
      output_control: {
        ...DEFAULT_OUTPUT_CONTROL,
        rerank_strategy: 'calibrated_kl',
        objectives: {
          ...DEFAULT_OUTPUT_CONTROL.objectives,
          wellbeing_multiplier: 1.85,
          calibration_gamma: 0.45,
          bandit_exploration_alpha: 0.1,
        },
      },
    },
  },
];

export function getPresetPolicy(presetId?: string): PolicyPresetDefinition {
  return (
    POLICY_PRESETS.find((p) => p.preset_id === presetId) || POLICY_PRESETS[0]
  );
}

/**
 * Validates, merges, and safely clamps partial Input & Output control overrides
 * against a base policy (or preset), producing an explicit audit trace.
 */
export function resolveAndValidateControlPolicy(params?: {
  preset_id?: string;
  base?: UnifiedControlPolicy;
  input_control?: DeepPartialInputControl;
  output_control?: DeepPartialOutputControl;
}): {
  policy: UnifiedControlPolicy;
  audit: ControlPolicyAudit;
} {
  const clampedFields: string[] = [];
  const preset = params?.preset_id ? getPresetPolicy(params.preset_id) : undefined;
  const base: UnifiedControlPolicy = preset
    ? preset.policy
    : params?.base || POLICY_PRESETS[0].policy;

  const icIn = params?.input_control || {};
  const ocIn = params?.output_control || {};

  const safeClamp = (field: string, val: number | undefined, fallback: number, min: number, max: number): number => {
    if (val === undefined || typeof val !== 'number' || Number.isNaN(val)) return fallback;
    if (val < min || val > max) clampedFields.push(`${field}: ${val} -> [${min}, ${max}]`);
    return clamp(val, min, max);
  };

  // Validate per-dimension steering weights
  const dimWeights: Partial<Record<MentalDimensionKey, number>> = {
    ...(base.input_control.dimension_weights || {}),
  };
  if (icIn.dimension_weights) {
    for (const key of DIMENSION_KEYS) {
      const raw = icIn.dimension_weights[key];
      if (typeof raw === 'number' && !Number.isNaN(raw)) {
        dimWeights[key] = safeClamp(`input.dimension_weights.${key}`, raw, 1.0, 0, 3.0);
      }
    }
  }

  const inputControl: InputControlPolicy = {
    dimension_weights: dimWeights,
    signal_fusion: {
      telemetry_weight: safeClamp(
        'input.signal_fusion.telemetry_weight',
        icIn.signal_fusion?.telemetry_weight,
        base.input_control.signal_fusion.telemetry_weight,
        0,
        2.5
      ),
      posts_weight: safeClamp(
        'input.signal_fusion.posts_weight',
        icIn.signal_fusion?.posts_weight,
        base.input_control.signal_fusion.posts_weight,
        0,
        2.5
      ),
      activities_weight: safeClamp(
        'input.signal_fusion.activities_weight',
        icIn.signal_fusion?.activities_weight,
        base.input_control.signal_fusion.activities_weight,
        0,
        2.5
      ),
      bio_weight: safeClamp(
        'input.signal_fusion.bio_weight',
        icIn.signal_fusion?.bio_weight,
        base.input_control.signal_fusion.bio_weight,
        0,
        2.5
      ),
      session_intent_weight: safeClamp(
        'input.signal_fusion.session_intent_weight',
        icIn.signal_fusion?.session_intent_weight,
        base.input_control.signal_fusion.session_intent_weight,
        0,
        2.5
      ),
    },
    temporal_decay: {
      session_half_life_min: safeClamp(
        'input.temporal_decay.session_half_life_min',
        icIn.temporal_decay?.session_half_life_min,
        base.input_control.temporal_decay.session_half_life_min,
        5,
        1440
      ),
      negative_feedback_half_life_days: safeClamp(
        'input.temporal_decay.negative_feedback_half_life_days',
        icIn.temporal_decay?.negative_feedback_half_life_days,
        base.input_control.temporal_decay.negative_feedback_half_life_days,
        0.5,
        90
      ),
    },
    candidate_filters: {
      ...base.input_control.candidate_filters,
      ...(icIn.candidate_filters || {}),
      min_engagement: safeClamp(
        'input.candidate_filters.min_engagement',
        icIn.candidate_filters?.min_engagement,
        base.input_control.candidate_filters.min_engagement ?? 0,
        0,
        100_000
      ),
    },
    cold_start_mode: icIn.cold_start_mode || base.input_control.cold_start_mode,
  };

  const validStrategies: RerankStrategy[] = ['pareto_hybrid', 'dpp', 'calibrated_kl', 'mmr'];
  const rerankStrategy: RerankStrategy =
    ocIn.rerank_strategy && validStrategies.includes(ocIn.rerank_strategy)
      ? ocIn.rerank_strategy
      : base.output_control.rerank_strategy;

  const rawCore = safeClamp(
    'output.constraints.exploration_split.core',
    ocIn.constraints?.exploration_split?.core,
    base.output_control.constraints.exploration_split.core,
    0.1,
    1.0
  );
  const rawRel = safeClamp(
    'output.constraints.exploration_split.related',
    ocIn.constraints?.exploration_split?.related,
    base.output_control.constraints.exploration_split.related,
    0.0,
    0.8
  );
  const rawExp = safeClamp(
    'output.constraints.exploration_split.exploration',
    ocIn.constraints?.exploration_split?.exploration,
    base.output_control.constraints.exploration_split.exploration,
    0.0,
    0.6
  );
  const splitSum = rawCore + rawRel + rawExp || 1;

  const outputControl: OutputControlPolicy = {
    rerank_strategy: rerankStrategy,
    objectives: {
      relevance_lambda: safeClamp(
        'output.objectives.relevance_lambda',
        ocIn.objectives?.relevance_lambda,
        base.output_control.objectives.relevance_lambda,
        0.2,
        0.98
      ),
      dpp_quality_beta: safeClamp(
        'output.objectives.dpp_quality_beta',
        ocIn.objectives?.dpp_quality_beta,
        base.output_control.objectives.dpp_quality_beta,
        0.5,
        6.0
      ),
      calibration_gamma: safeClamp(
        'output.objectives.calibration_gamma',
        ocIn.objectives?.calibration_gamma,
        base.output_control.objectives.calibration_gamma,
        0.0,
        0.85
      ),
      popularity_debias_eta: safeClamp(
        'output.objectives.popularity_debias_eta',
        ocIn.objectives?.popularity_debias_eta,
        base.output_control.objectives.popularity_debias_eta,
        0.0,
        1.0
      ),
      bandit_exploration_alpha: safeClamp(
        'output.objectives.bandit_exploration_alpha',
        ocIn.objectives?.bandit_exploration_alpha,
        base.output_control.objectives.bandit_exploration_alpha,
        0.0,
        1.5
      ),
      wellbeing_multiplier: safeClamp(
        'output.objectives.wellbeing_multiplier',
        ocIn.objectives?.wellbeing_multiplier,
        base.output_control.objectives.wellbeing_multiplier,
        0.0,
        2.0
      ),
      freshness_multiplier: safeClamp(
        'output.objectives.freshness_multiplier',
        ocIn.objectives?.freshness_multiplier,
        base.output_control.objectives.freshness_multiplier,
        0.0,
        2.0
      ),
    },
    constraints: {
      limit: Math.round(
        safeClamp(
          'output.constraints.limit',
          ocIn.constraints?.limit,
          base.output_control.constraints.limit,
          1,
          200
        )
      ),
      min_score_threshold: safeClamp(
        'output.constraints.min_score_threshold',
        ocIn.constraints?.min_score_threshold,
        base.output_control.constraints.min_score_threshold,
        0.0,
        0.95
      ),
      max_items_per_author: Math.round(
        safeClamp(
          'output.constraints.max_items_per_author',
          ocIn.constraints?.max_items_per_author,
          base.output_control.constraints.max_items_per_author,
          1,
          50
        )
      ),
      min_long_tail_share: safeClamp(
        'output.constraints.min_long_tail_share',
        ocIn.constraints?.min_long_tail_share,
        base.output_control.constraints.min_long_tail_share,
        0.0,
        0.6
      ),
      creator_fatigue_penalty: safeClamp(
        'output.constraints.creator_fatigue_penalty',
        ocIn.constraints?.creator_fatigue_penalty,
        base.output_control.constraints.creator_fatigue_penalty,
        0.0,
        0.35
      ),
      exploration_split: {
        core: Number((rawCore / splitSum).toFixed(3)),
        related: Number((rawRel / splitSum).toFixed(3)),
        exploration: Number((rawExp / splitSum).toFixed(3)),
      },
    },
    privacy_mode: ocIn.privacy_mode || base.output_control.privacy_mode,
    response_contract: {
      ...base.output_control.response_contract,
      ...(ocIn.response_contract || {}),
    },
  };

  const activeFilters: string[] = [];
  const cf = inputControl.candidate_filters;
  if (cf.allowed_formats?.length) activeFilters.push(`allowed_formats=[${cf.allowed_formats.join(',')}]`);
  if (cf.excluded_formats?.length) activeFilters.push(`excluded_formats=[${cf.excluded_formats.join(',')}]`);
  if (cf.required_tags?.length) activeFilters.push(`required_tags=[${cf.required_tags.join(',')}]`);
  if (cf.excluded_tags?.length) activeFilters.push(`excluded_tags=[${cf.excluded_tags.join(',')}]`);
  if (cf.excluded_author_ids?.length) activeFilters.push(`excluded_authors=${cf.excluded_author_ids.length}`);
  if (typeof cf.max_age_days === 'number') activeFilters.push(`max_age_days<=${cf.max_age_days}`);
  if ((cf.min_engagement || 0) > 0) activeFilters.push(`min_engagement>=${cf.min_engagement}`);

  const resolved: UnifiedControlPolicy = {
    preset_id: preset?.preset_id || base.preset_id || 'custom',
    input_control: inputControl,
    output_control: outputControl,
  };

  return {
    policy: resolved,
    audit: {
      preset_applied: resolved.preset_id || 'custom',
      clamped_fields: clampedFields,
      active_dimension_overrides: dimWeights,
      active_input_filters: activeFilters,
      rerank_strategy: outputControl.rerank_strategy,
      privacy_mode: outputControl.privacy_mode,
      validated_at: new Date().toISOString(),
    },
  };
}
