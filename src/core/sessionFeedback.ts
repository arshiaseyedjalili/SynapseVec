/**
 * SynapseVec — Time-Decayed Session Intent & Soft Negative Feedback Engine
 *
 * Models short-term behavioral intent with an exponential 45-minute half-life
 * and negative feedback with a 7-day soft decay so a single "Not Interested"
 * gently shifts latent preferences without permanently erasing a topic.
 */

import { DIMENSION_KEYS } from './dimensions';
import { clamp, createZeroVector } from './metrics';
import {
  ActivityRecord,
  BehavioralEvent,
  MentalSpaceVector,
  PostItem,
} from './types';

export interface SessionFeedbackState {
  session_boosts: MentalSpaceVector;
  dimension_penalties: MentalSpaceVector;
  liked_post_ids: Set<string>;
  disliked_post_ids: Set<string>;
  hidden_post_ids: Set<string>;
  penalized_author_ids: Set<string>;
  boosted_author_ids: Set<string>;
  completed_activity_ids: Set<string>;
  repeated_skip_streak: number;
  low_sleep_alert: boolean;
  latest_mood_score: number | null;
}

export function deriveSessionFeedbackState(
  userId: string,
  events: BehavioralEvent[],
  postsById: Map<string, PostItem>,
  postEmbeddings: Map<string, MentalSpaceVector>,
  activitiesById: Map<string, ActivityRecord>,
  activityEmbeddings: Map<string, MentalSpaceVector>,
  nowMs = Date.now(),
  decayConfig?: { session_half_life_min?: number; negative_feedback_half_life_days?: number }
): SessionFeedbackState {
  const sessionBoosts = createZeroVector();
  const dimensionPenalties = createZeroVector();
  const likedPostIds = new Set<string>();
  const dislikedPostIds = new Set<string>();
  const hiddenPostIds = new Set<string>();
  const penalizedAuthorIds = new Set<string>();
  const boostedAuthorIds = new Set<string>();
  const completedActivityIds = new Set<string>();

  let repeatedSkipStreak = 0;
  let lowSleepAlert = false;
  let latestMoodScore: number | null = null;

  const userEvents = events
    .filter((e) => e.user_id === userId)
    .sort((a, b) => (Date.parse(a.timestamp) || 0) - (Date.parse(b.timestamp) || 0));

  for (const ev of userEvents) {
    const evTime = Date.parse(ev.timestamp) || nowMs;
    const ageMin = Math.max(0, (nowMs - evTime) / 60_000);
    const sessionHalfLifeMin = Math.max(5, decayConfig?.session_half_life_min ?? 45);
    const negHalfLifeMin = Math.max(720, (decayConfig?.negative_feedback_half_life_days ?? 7) * 1440);
    // Controllable exponential decay half-lives
    const sessionDecay = Math.exp(-Math.LN2 * ageMin / sessionHalfLifeMin);
    const negativeDecay = Math.exp(-Math.LN2 * ageMin / negHalfLifeMin);

    const post = ev.entity_type === 'post' ? postsById.get(ev.entity_id) : undefined;
    const postEmb = ev.entity_type === 'post' ? postEmbeddings.get(ev.entity_id) : undefined;
    const actEmb = ev.entity_type === 'activity' ? activityEmbeddings.get(ev.entity_id) : undefined;

    switch (ev.event_type) {
      case 'LIKED_POST':
      case 'SHARED_POST':
      case 'COMMENTED_POST':
      case 'COMPLETED_REEL': {
        likedPostIds.add(ev.entity_id);
        if (post?.author_id) boostedAuthorIds.add(post.author_id);
        if (postEmb) {
          for (const k of DIMENSION_KEYS) {
            sessionBoosts[k] = clamp(sessionBoosts[k] + postEmb[k] * 0.22 * sessionDecay, 0, 0.45);
          }
        }
        break;
      }
      case 'VIEWED_POST': {
        if (postEmb) {
          for (const k of DIMENSION_KEYS) {
            sessionBoosts[k] = clamp(sessionBoosts[k] + postEmb[k] * 0.1 * sessionDecay, 0, 0.45);
          }
        }
        break;
      }
      case 'COMPLETED_ACTIVITY': {
        completedActivityIds.add(ev.entity_id);
        repeatedSkipStreak = 0;
        if (actEmb) {
          for (const k of DIMENSION_KEYS) {
            sessionBoosts[k] = clamp(sessionBoosts[k] + actEmb[k] * 0.26 * sessionDecay, 0, 0.45);
          }
        } else {
          sessionBoosts.physical_vitality = clamp(
            sessionBoosts.physical_vitality + 0.26 * sessionDecay,
            0,
            0.45
          );
          sessionBoosts.habit_consistency = clamp(
            sessionBoosts.habit_consistency + 0.2 * sessionDecay,
            0,
            0.45
          );
        }
        break;
      }
      case 'SKIPPED_ACTIVITY': {
        repeatedSkipStreak += 1;
        sessionBoosts.stress_resilience = clamp(
          sessionBoosts.stress_resilience + 0.2 * sessionDecay,
          0,
          0.45
        );
        sessionBoosts.mindfulness_calm = clamp(
          sessionBoosts.mindfulness_calm + 0.16 * sessionDecay,
          0,
          0.45
        );
        break;
      }
      case 'COMPLETED_MEDITATION':
      case 'COMPLETED_BREATHWORK': {
        repeatedSkipStreak = 0;
        sessionBoosts.mindfulness_calm = clamp(
          sessionBoosts.mindfulness_calm + 0.3 * sessionDecay,
          0,
          0.45
        );
        sessionBoosts.stress_resilience = clamp(
          sessionBoosts.stress_resilience + 0.24 * sessionDecay,
          0,
          0.45
        );
        sessionBoosts.sleep_recovery = clamp(
          sessionBoosts.sleep_recovery + 0.16 * sessionDecay,
          0,
          0.45
        );
        break;
      }
      case 'COMPLETED_JOURNALING': {
        sessionBoosts.purpose_growth = clamp(
          sessionBoosts.purpose_growth + 0.26 * sessionDecay,
          0,
          0.45
        );
        sessionBoosts.stress_resilience = clamp(
          sessionBoosts.stress_resilience + 0.18 * sessionDecay,
          0,
          0.45
        );
        break;
      }
      case 'LOGGED_SLEEP': {
        const hrs = ev.metadata?.sleep_hours;
        if (typeof hrs === 'number' && Number.isFinite(hrs)) lowSleepAlert = hrs < 5.5;
        if (typeof hrs === 'number' && hrs < 5.5) {
          sessionBoosts.sleep_recovery = clamp(
            sessionBoosts.sleep_recovery + 0.36 * sessionDecay,
            0,
            0.45
          );
          sessionBoosts.mindfulness_calm = clamp(
            sessionBoosts.mindfulness_calm + 0.24 * sessionDecay,
            0,
            0.45
          );
        }
        break;
      }
      case 'MOOD_CHECKIN': {
        const mood = ev.metadata?.mood_score ?? 3;
        latestMoodScore = mood;
        if (mood <= 2) {
          sessionBoosts.mindfulness_calm = clamp(
            sessionBoosts.mindfulness_calm + 0.34 * sessionDecay,
            0,
            0.45
          );
          sessionBoosts.stress_resilience = clamp(
            sessionBoosts.stress_resilience + 0.34 * sessionDecay,
            0,
            0.45
          );
          sessionBoosts.altruism_support = clamp(
            sessionBoosts.altruism_support + 0.18 * sessionDecay,
            0,
            0.45
          );
        } else if (mood >= 4) {
          sessionBoosts.physical_vitality = clamp(
            sessionBoosts.physical_vitality + 0.22 * sessionDecay,
            0,
            0.45
          );
          sessionBoosts.social_harmony = clamp(
            sessionBoosts.social_harmony + 0.2 * sessionDecay,
            0,
            0.45
          );
        }
        break;
      }
      case 'NOT_INTERESTED': {
        dislikedPostIds.add(ev.entity_id);
        if (postEmb) {
          for (const k of DIMENSION_KEYS) {
            if (postEmb[k] > 0.5) {
              dimensionPenalties[k] = clamp(
                dimensionPenalties[k] + postEmb[k] * 0.14 * negativeDecay,
                0,
                0.35
              );
            }
          }
        }
        break;
      }
      case 'HIDDEN_POST':
      case 'REPORTED_POST': {
        hiddenPostIds.add(ev.entity_id);
        dislikedPostIds.add(ev.entity_id);
        if (post?.author_id) penalizedAuthorIds.add(post.author_id);
        if (postEmb) {
          const weight = ev.event_type === 'REPORTED_POST' ? 0.28 : 0.18;
          for (const k of DIMENSION_KEYS) {
            if (postEmb[k] > 0.45) {
              dimensionPenalties[k] = clamp(
                dimensionPenalties[k] + postEmb[k] * weight * negativeDecay,
                0,
                0.45
              );
            }
          }
        }
        break;
      }
      default:
        break;
    }

    // Keep activitiesById referenced cleanly if caller needs activity lookup later
    void activitiesById;
  }

  return {
    session_boosts: sessionBoosts,
    dimension_penalties: dimensionPenalties,
    liked_post_ids: likedPostIds,
    disliked_post_ids: dislikedPostIds,
    hidden_post_ids: hiddenPostIds,
    penalized_author_ids: penalizedAuthorIds,
    boosted_author_ids: boostedAuthorIds,
    completed_activity_ids: completedActivityIds,
    repeated_skip_streak: repeatedSkipStreak,
    low_sleep_alert: lowSleepAlert,
    latest_mood_score: latestMoodScore,
  };
}
