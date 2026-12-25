/**
 * SynapseVec — 12-Dimensional Orthogonal Mental & Behavioral Space Taxonomy
 *
 * Defines the 12 latent axes spanning cognitive, physical, social, and hybrid
 * human wellness & behavioral dynamics, along with a curated semantic lexicon
 * for deterministic, zero-external-LLM projection of posts, bios, and activities.
 */

import { MentalDimensionKey, MentalDimensionMeta } from './types';

export const ENGINE_VERSION = 'synapsevec-1.0.0-mental12d';

export const MENTAL_DIMENSIONS: readonly MentalDimensionMeta[] = [
  {
    key: 'mindfulness_calm',
    index: 0,
    label: 'Mindfulness & Calm',
    shortLabel: 'Mindfulness',
    domain: 'cognitive',
    description: 'Contemplative practice, meditation, breath awareness, and inner stillness.',
  },
  {
    key: 'physical_vitality',
    index: 1,
    label: 'Physical Vitality',
    shortLabel: 'Vitality',
    domain: 'physical',
    description: 'Aerobic endurance, strength training, daily movement, and somatic energy.',
  },
  {
    key: 'social_harmony',
    index: 2,
    label: 'Social Empathy & Harmony',
    shortLabel: 'Social',
    domain: 'social',
    description: 'Peer bonding, circle participation, mutual support, and relational presence.',
  },
  {
    key: 'sleep_recovery',
    index: 3,
    label: 'Sleep & Recovery',
    shortLabel: 'Sleep',
    domain: 'cognitive',
    description: 'Circadian alignment, sleep hygiene, nervous-system restoration, and rest.',
  },
  {
    key: 'stress_resilience',
    index: 4,
    label: 'Stress Resilience',
    shortLabel: 'Resilience',
    domain: 'cognitive',
    description: 'Emotional regulation, adaptive coping, anxiety reduction, and composure.',
  },
  {
    key: 'focus_cognition',
    index: 5,
    label: 'Focus & Cognitive Growth',
    shortLabel: 'Focus',
    domain: 'cognitive',
    description: 'Deep work, structured learning, reading, analytical reasoning, and memory.',
  },
  {
    key: 'habit_consistency',
    index: 6,
    label: 'Habit & Cadence Discipline',
    shortLabel: 'Habits',
    domain: 'hybrid',
    description: 'Daily routine adherence, streak continuity, scheduling, and follow-through.',
  },
  {
    key: 'purpose_growth',
    index: 7,
    label: 'Personal Growth & Purpose',
    shortLabel: 'Growth',
    domain: 'hybrid',
    description: 'Goal setting, gratitude reflection, intrinsic motivation, and self-actualization.',
  },
  {
    key: 'tech_innovation',
    index: 8,
    label: 'Tech, AI & Systems Affinity',
    shortLabel: 'Tech & AI',
    domain: 'hybrid',
    description: 'Software engineering, machine learning, scientific tooling, and digital craft.',
  },
  {
    key: 'creative_expression',
    index: 9,
    label: 'Creative & Artistic Flow',
    shortLabel: 'Creative',
    domain: 'cognitive',
    description: 'Music, storytelling, photography, visual design, nature aesthetics, and reels.',
  },
  {
    key: 'gamified_drive',
    index: 10,
    label: 'Gamified Mastery & Drive',
    shortLabel: 'Gamified',
    domain: 'physical',
    description: 'Milestones, challenges, quest completion, collectibles, and competitive sprints.',
  },
  {
    key: 'altruism_support',
    index: 11,
    label: 'Altruism & Community Support',
    shortLabel: 'Altruism',
    domain: 'social',
    description: 'Mentoring, gifting recognition, encouragement, and pro-social contribution.',
  },
] as const;

export const DIMENSION_KEYS: readonly MentalDimensionKey[] = MENTAL_DIMENSIONS.map((d) => d.key);

export const DIMENSION_META_BY_KEY: Record<MentalDimensionKey, MentalDimensionMeta> =
  Object.fromEntries(MENTAL_DIMENSIONS.map((m) => [m.key, m])) as Record<
    MentalDimensionKey,
    MentalDimensionMeta
  >;

/**
 * Curated English psychometric & behavioral keyword lexicon per axis.
 * Used with token-aware matching and exponential saturation to prevent keyword stuffing.
 */
export const SEMANTIC_LEXICON: Record<MentalDimensionKey, readonly string[]> = {
  mindfulness_calm: [
    'meditation', 'meditate', 'mindfulness', 'mindful', 'calm', 'peace', 'zen',
    'breath', 'breathwork', 'breathing', 'yoga', 'relax', 'stillness', 'serene',
    'grounding', 'awareness', 'contemplation',
  ],
  physical_vitality: [
    'run', 'running', 'runner', 'marathon', '5k', '10k', 'tempo', 'workout', 'fitness',
    'gym', 'strength', 'sport', 'walk', 'walking', 'steps', 'exercise', 'cycling',
    'cardio', 'endurance', 'trail', 'mobility', 'stretch', 'zone2', 'athletic',
  ],
  social_harmony: [
    'friend', 'friends', 'community', 'together', 'circle', 'club', 'share', 'social',
    'team', 'group', 'partner', 'buddy', 'connect', 'conversation', 'meetup', 'cohort',
  ],
  sleep_recovery: [
    'sleep', 'slept', 'night', 'rest', 'restorative', 'dream', 'bedtime', 'recovery',
    'insomnia', 'circadian', 'nap', 'wind-down', 'rem', 'deep-sleep', 'fatigue',
  ],
  stress_resilience: [
    'stress', 'anxiety', 'relief', 'resilience', 'resilient', 'cope', 'balance',
    'burnout', 'decompress', 'unwind', 'calm-down', 'regulation', 'composure', 'steady',
  ],
  focus_cognition: [
    'book', 'read', 'reading', 'study', 'learn', 'learning', 'focus', 'deep-work',
    'brain', 'cognitive', 'knowledge', 'research', 'paper', 'analysis', 'psychology',
    'concentration', 'clarity', 'neuroscience',
  ],
  habit_consistency: [
    'daily', 'task', 'habit', 'habits', 'routine', 'streak', 'consistent', 'consistency',
    'morning', 'discipline', 'cadence', 'schedule', 'ritual', 'checklist', 'log',
  ],
  purpose_growth: [
    'grateful', 'gratitude', 'goal', 'goals', 'growth', 'purpose', 'motivation',
    'progress', 'milestone', 'journal', 'journaling', 'reflection', 'vision', 'improve',
  ],
  tech_innovation: [
    'dev', 'developer', 'engineer', 'engineering', 'code', 'coding', 'ai', 'ml',
    'llm', 'vector', 'algorithm', 'systems', 'typescript', 'python', 'open-source',
    'robotics', 'data', 'architecture', 'software', 'tech',
  ],
  creative_expression: [
    'music', 'art', 'video', 'reel', 'reels', 'photo', 'photography', 'nature',
    'design', 'aesthetic', 'acoustic', 'soundscape', 'writing', 'sketch', 'film', 'creative',
  ],
  gamified_drive: [
    'game', 'gamified', 'challenge', 'quest', 'mission', 'badge', 'level', 'rank',
    'leaderboard', 'sprint', 'reward', 'unlock', 'score', 'trophy', 'collectible',
  ],
  altruism_support: [
    'help', 'support', 'supportive', 'mentor', 'gift', 'kind', 'kindness', 'care',
    'encourage', 'gratitude', 'volunteer', 'uplift', 'give', 'thank', 'accountability',
  ],
};
