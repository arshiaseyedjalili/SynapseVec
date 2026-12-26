/**
 * SynapseVec — Local synthetic demo REST API & Swiss Scientific Monograph Workbench Server
 */

import express, { ErrorRequestHandler } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  DIMENSION_KEYS,
  ENGINE_VERSION,
  MENTAL_DIMENSIONS,
} from '../core/dimensions';
import {
  DEFAULT_INPUT_CONTROL,
  DEFAULT_OUTPUT_CONTROL,
  POLICY_PRESETS,
  resolveAndValidateControlPolicy,
  UnifiedControlPolicy,
} from '../core/controlPolicy';
import {
  classifyMentalArchetype,
  encodeActivity,
  encodePost,
  encodeTextQuery,
  encodeUserMentalSpace,
  getVectorCacheMetrics,
} from '../core/encoder';
import { runOfflineBenchmark } from '../core/evaluator';
import {
  computePairwiseSimilarityMatrix,
  getTopDimensions,
} from '../core/metrics';
import {
  clusterMentalSpace,
  compareEntities,
  detectSimilarActivities,
  detectSimilarPeople,
  detectSimilarPosts,
  recommendControlled,
  sharedContextualBandit,
} from '../core/similarityEngine';
import { BehavioralEvent, MentalSpaceVector } from '../core/types';
import { createSampleDataset, SAMPLE_RELEVANCE } from '../data/sampleDataset';
import { publicFixtureDataset } from './publicFixture';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 4012);
export const app = express();
app.disable('x-powered-by');
app.use((req, res, next) => {
  // Loopback service: prevent accidental access through DNS-rebinding hostnames or foreign origins.
  const allowed = new Set(['localhost', '127.0.0.1']);
  const host = req.get('host')?.split(':')[0]?.toLowerCase();
  if (!host || !allowed.has(host)) { res.status(403).json({ ok: false, error: 'Local demo only' }); return; }
  const origin = req.get('origin');
  if (origin && origin !== `http://${req.get('host')}`) { res.status(403).json({ ok: false, error: 'Foreign origin' }); return; }
  if (['POST', 'PUT'].includes(req.method) && !req.is('application/json')) {
    res.status(415).json({ ok: false, error: 'JSON body required' }); return;
  }
  next();
});
app.use(express.json({ limit: '64kb' }));

// In-memory live dataset & mutable global default Input/Output Control Policy
const dataset = publicFixtureDataset(createSampleDataset());
let activeGlobalPolicy: UnifiedControlPolicy = {
  preset_id: 'pareto_research_default',
  input_control: DEFAULT_INPUT_CONTROL,
  output_control: DEFAULT_OUTPUT_CONTROL,
};

class RequestError extends Error {
  constructor(public status: number, message: string) { super(message); }
}
function findUserOrDefault(userId?: unknown) {
  if (userId === undefined) return dataset.users[0];
  if (typeof userId !== 'string' || !userId.trim()) throw new RequestError(400, 'Invalid user id');
  const user = dataset.users.find(u => u.id === userId || u.handle.toLowerCase() === userId.toLowerCase());
  if (!user) throw new RequestError(404, 'User not found');
  return user;
}
function numericQuery(value: unknown, fallback: number, min: number, max: number, integer = true) {
  if (value === undefined) return fallback;
  if (typeof value !== 'string' || !value.trim()) throw new RequestError(400, 'Invalid numeric query');
  const n = Number(value);
  if (!Number.isFinite(n) || n < min || n > max || (integer && !Number.isInteger(n))) throw new RequestError(400, 'Numeric query out of range');
  return n;
}
function record(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new RequestError(400, 'Object required');
  return value as Record<string, unknown>;
}
function choice(value: unknown, allowed: readonly string[], label: string) {
  if (typeof value !== 'string' || !allowed.includes(value)) throw new RequestError(400, 'Invalid ' + label);
}
function inputText(value: unknown) {
  if (typeof value !== 'string' || value.length > 10000) throw new RequestError(400, 'Text must be a string of at most 10000 characters');
  return value.trim();
}
function validatePolicy(body: Record<string, unknown>) {
  if (body.preset_id !== undefined) choice(body.preset_id, POLICY_PRESETS.map(p => p.preset_id), 'preset');
  if (body.input_control !== undefined) {
    const ic = record(body.input_control);
    if (ic.cold_start_mode !== undefined) choice(ic.cold_start_mode, ['strict_zero', 'uniform_prior', 'deterministic_fnv1a'], 'cold start mode');
    if (ic.candidate_filters !== undefined) {
      const cf = record(ic.candidate_filters);
      for (const key of ['allowed_formats', 'excluded_formats', 'required_tags', 'excluded_tags', 'excluded_author_ids']) {
        const val = cf[key];
        if (val !== undefined && (!Array.isArray(val) || val.length > 200 || !val.every(x => typeof x === 'string'))) throw new RequestError(400, 'Invalid candidate filter ' + key);
        if (Array.isArray(val) && key.endsWith('formats')) for (const format of val) choice(format, ['post', 'reel', 'task_log', 'reflection', 'audio'], 'post format');
      }
      for (const key of ['only_approved', 'exclude_already_followed']) {
        if (cf[key] !== undefined && typeof cf[key] !== 'boolean') throw new RequestError(400, 'Invalid boolean filter ' + key);
      }
      if (cf.max_age_days !== undefined && cf.max_age_days !== null &&
        (typeof cf.max_age_days !== 'number' || !Number.isFinite(cf.max_age_days) || cf.max_age_days < 0))
        throw new RequestError(400, 'Invalid max_age_days');
    }
    for (const key of ['dimension_weights', 'signal_fusion', 'temporal_decay']) {
      if (ic[key] !== undefined) for (const val of Object.values(record(ic[key]))) {
        if (typeof val !== 'number' || !Number.isFinite(val)) throw new RequestError(400, 'Invalid numeric control ' + key);
      }
    }
  }
  if (body.output_control !== undefined) {
    const oc = record(body.output_control);
    if (oc.privacy_mode !== undefined) choice(oc.privacy_mode, ['strict_firewall', 'anonymize_all'], 'privacy mode');
    if (oc.rerank_strategy !== undefined) choice(oc.rerank_strategy, ['pareto_hybrid', 'dpp', 'calibrated_kl', 'mmr'], 'ranking strategy');
    if (oc.response_contract !== undefined) for (const val of Object.values(record(oc.response_contract))) {
      if (typeof val !== 'boolean') throw new RequestError(400, 'Invalid response contract');
    }
    if (oc.objectives !== undefined) for (const val of Object.values(record(oc.objectives))) {
      if (typeof val !== 'number' || !Number.isFinite(val)) throw new RequestError(400, 'Invalid objective');
    }
    if (oc.constraints !== undefined) for (const [key, val] of Object.entries(record(oc.constraints))) {
      const values = key === 'exploration_split' ? Object.values(record(val)) : [val];
      if (!values.every(x => typeof x === 'number' && Number.isFinite(x))) throw new RequestError(400, 'Invalid constraint ' + key);
    }
  }
}

// Serve static Swiss Scientific Monograph Interactive Workbench & SVG assets
const publicDir = path.resolve(__dirname, '../../public');
const assetsDir = path.resolve(__dirname, '../../assets');
app.use('/assets', express.static(assetsDir));
app.use(express.static(publicDir));

// 1. Health & Taxonomy Metadata
app.get('/health', (_req, res) => {
  res.json({
    ok: true,
    engine: 'SynapseVec',
    version: ENGINE_VERSION,
    dimensions_count: DIMENSION_KEYS.length,
    cache: getVectorCacheMetrics(),
    dataset_counts: {
      users: dataset.users.length,
      posts: dataset.posts.length,
      activities: dataset.activities.length,
      edges: dataset.edges.length,
      events: dataset.events.length,
    },
  });
});

app.get('/v1/dimensions', (_req, res) => {
  res.json({ ok: true, count: MENTAL_DIMENSIONS.length, dimensions: MENTAL_DIMENSIONS });
});

app.get('/v1/dataset', (_req, res) => {
  const safeUsers = dataset.users.map((u) => {
    const vec = encodeUserMentalSpace(
      u,
      dataset.posts.filter((p) => p.author_id === u.id)
    );
    const arch = classifyMentalArchetype(u, vec);
    return {
      id: u.id,
      handle: u.handle,
      display_name: u.display_name,
      bio: u.bio,
      region: u.region,
      is_private: u.is_private,
      followers_count: u.followers_count,
      following_count: u.following_count,
      telemetry: u.telemetry,
      archetype: arch.archetype,
      mental_vector: vec,
      top_dimensions: getTopDimensions(vec, 3),
    };
  });
  res.json({
    ok: true,
    engine_version: ENGINE_VERSION,
    dimensions: MENTAL_DIMENSIONS,
    users: safeUsers,
    posts: dataset.posts,
    activities: dataset.activities,
    events_count: dataset.events.length,
  });
});

// 2. Encoding Endpoints (Text, User, Post, Activity -> 12D Vector)
app.post('/v1/encode/text', (req, res) => {
  const text = inputText(record(req.body).text);
  const vector = encodeTextQuery(text);
  res.json({
    ok: true,
    text,
    vector,
    top_dimensions: getTopDimensions(vector, 4),
    cache: getVectorCacheMetrics(),
  });
});

app.get('/v1/encode/user/:userId', (req, res) => {
  const user = findUserOrDefault(req.params.userId);
  const userPosts = dataset.posts.filter((p) => p.author_id === user.id);
  const vector = encodeUserMentalSpace(user, userPosts);
  res.json({
    ok: true,
    user_id: user.id,
    display_name: user.display_name,
    archetype: classifyMentalArchetype(user, vector),
    vector,
    top_dimensions: getTopDimensions(vector, 4),
  });
});

// 3. Side-by-Side 12D Similarity Comparison & Cross-Entity Matrix
app.post('/v1/similarity/compare', (req, res) => {
  const { user_a_id, user_b_id, text_a, text_b } = req.body || {};
  if (text_a !== undefined) inputText(text_a);
  if (text_b !== undefined) inputText(text_b);
  if (user_a_id !== undefined) findUserOrDefault(user_a_id);
  if (user_b_id !== undefined) findUserOrDefault(user_b_id);
  const resolveEntity = (
    uid?: string,
    txt?: string,
    fallbackIdx = 0
  ): { id: string; label: string; vector: MentalSpaceVector } => {
    if (typeof txt === 'string' && txt.trim()) {
      return { id: 'custom_text', label: txt.slice(0, 40), vector: encodeTextQuery(txt) };
    }
    const u = uid ? findUserOrDefault(uid) : dataset.users[fallbackIdx];
    return {
      id: u.id,
      label: u.display_name,
      vector: encodeUserMentalSpace(
        u,
        dataset.posts.filter((p) => p.author_id === u.id)
      ),
    };
  };

  const a = resolveEntity(user_a_id, text_a, 0);
  const b = resolveEntity(user_b_id, text_b, 1);
  const comparison = compareEntities(a, b, 4);
  res.json({ ok: true, label_a: a.label, label_b: b.label, vector_a: a.vector, vector_b: b.vector, comparison });
});

app.get('/v1/similarity/matrix', (_req, res) => {
  const entities: Array<{
    id: string;
    label: string;
    type: 'user' | 'post' | 'activity';
    vector: MentalSpaceVector;
  }> = [
    ...dataset.users.slice(0, 4).map((u) => ({
      id: u.id,
      label: `U:${u.display_name.split(' ')[0]}`,
      type: 'user' as const,
      vector: encodeUserMentalSpace(
        u,
        dataset.posts.filter((p) => p.author_id === u.id)
      ),
    })),
    ...dataset.posts.slice(0, 3).map((p) => ({
      id: p.id,
      label: `P:${p.id.replace('post_', '#')}`,
      type: 'post' as const,
      vector: encodePost(p),
    })),
    ...dataset.activities.slice(0, 3).map((a) => ({
      id: a.id,
      label: `A:${a.category.slice(0, 6)}`,
      type: 'activity' as const,
      vector: encodeActivity(a),
    })),
  ];

  res.json({ ok: true, matrix: computePairwiseSimilarityMatrix(entities) });
});

// 4. Unified Similarity Detection Services (Posts, People, Activities)
app.get('/v1/detect/posts', (req, res) => {
  const user = findUserOrDefault(req.query.user_id as string);
  const limit = numericQuery(req.query.limit, 10, 1, 200);
  const mmrLambda = numericQuery(req.query.mmr_lambda, 0.74, 0.3, 0.98, false);
  const result = detectSimilarPosts(user, dataset, { limit, mmrLambda });
  res.json({ ok: true, user_id: user.id, ...result });
});

app.get('/v1/detect/people', (req, res) => {
  const user = findUserOrDefault(req.query.user_id as string);
  const limit = numericQuery(req.query.limit, 6, 1, 50);
  if (req.query.exclude_following !== undefined) choice(req.query.exclude_following, ['true', 'false'], 'exclude_following');
  const excludeFollowing = req.query.exclude_following !== 'false';
  const result = detectSimilarPeople(user, dataset, {
    limit,
    excludeAlreadyFollowing: excludeFollowing,
  });
  res.json({ ok: true, user_id: user.id, ...result });
});

app.get('/v1/detect/activities', (req, res) => {
  const user = findUserOrDefault(req.query.user_id as string);
  const limit = numericQuery(req.query.limit, 6, 1, 50);
  const result = detectSimilarActivities(user, dataset, { limit });
  res.json({ ok: true, user_id: user.id, ...result });
});

// 5. Real-Time Event Ingestion (Demonstrates Live 12D Vector Adaptation)
app.post('/v1/events', (req, res) => {
  const body = req.body || {};
  const user = findUserOrDefault(body.user_id);
  const eventType = body.event_type;
  const entityType = body.entity_type;
  const entityId = body.entity_id;
  if (typeof entityId !== 'string' || !entityId || entityId.length > 128) throw new RequestError(400, 'Invalid entity id');
  const eventTypesByEntity: Record<string, string[]> = {
    post: ['VIEWED_POST','LIKED_POST','SHARED_POST','COMMENTED_POST','COMPLETED_REEL','NOT_INTERESTED','HIDDEN_POST','REPORTED_POST'],
    activity: ['COMPLETED_ACTIVITY','SKIPPED_ACTIVITY','COMPLETED_MEDITATION','COMPLETED_BREATHWORK','COMPLETED_JOURNALING'],
    sleep: ['LOGGED_SLEEP'], mood: ['MOOD_CHECKIN']
  };
  if (typeof entityType !== 'string' || !Object.hasOwn(eventTypesByEntity, entityType)) throw new RequestError(400, 'Invalid entity type');
  choice(eventType, eventTypesByEntity[entityType], 'event type');
  if ((entityType === 'post' && !dataset.posts.some(p => p.id === entityId)) ||
      (entityType === 'activity' && !dataset.activities.some(a => a.id === entityId))) throw new RequestError(404, 'Entity not found');
  const metadata = body.metadata === undefined ? {} : record(body.metadata);
  const validMetadata: BehavioralEvent['metadata'] = {};
  for (const [key, val] of Object.entries(metadata)) {
    if (key === 'skip_reason') {
      if (typeof val !== 'string' || val.length > 500) throw new RequestError(400, 'Invalid skip_reason');
      validMetadata.skip_reason = val;
    } else if (key === 'sleep_hours' || key === 'mood_score' || key === 'completion_rate') {
      const bounds = key === 'sleep_hours' ? [0, 24] : key === 'mood_score' ? [1, 5] : [0, 1];
      if (typeof val !== 'number' || !Number.isFinite(val) || val < bounds[0] || val > bounds[1]) throw new RequestError(400, 'Invalid metadata ' + key);
      validMetadata[key] = val;
    } else throw new RequestError(400, 'Unknown metadata field');
  }
  const ev: BehavioralEvent = {
    event_id: `ev_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    user_id: user.id,
    event_type: eventType,
    entity_type: entityType as BehavioralEvent['entity_type'],
    entity_id: entityId,
    timestamp: new Date().toISOString(),
    metadata: validMetadata,
  };
  dataset.events.push(ev);
  const updatedPosts = detectSimilarPosts(user, dataset, { limit: 6 });
  res.json({
    ok: true,
    event: ev,
    updated_user_vector: updatedPosts.user_vector,
    top_post_matches: updatedPosts.items.slice(0, 4),
  });
});

// 6. Controllable Input & Output Governance Plane + Frontier Steerable Engine
app.get('/v1/control/presets', (_req, res) => {
  res.json({ ok: true, count: POLICY_PRESETS.length, presets: POLICY_PRESETS });
});

app.get('/v1/control/policy', (_req, res) => {
  res.json({ ok: true, policy: activeGlobalPolicy });
});

app.put('/v1/control/policy', (req, res) => {
  validatePolicy(record(req.body));
  const { preset_id, input_control, output_control } = req.body || {};
  const { policy, audit } = resolveAndValidateControlPolicy({
    preset_id,
    base: activeGlobalPolicy,
    input_control,
    output_control,
  });
  activeGlobalPolicy = policy;
  res.json({ ok: true, policy: activeGlobalPolicy, audit });
});

app.post('/v1/recommend/controlled', (req, res) => {
  const body = req.body || {};
  const user = findUserOrDefault(body.user_id);
  validatePolicy(record(req.body));
  if (body.target !== undefined) choice(body.target, ['posts','people','activities','all'], 'target');
  const result = recommendControlled(user, dataset, {
    target: body.target || 'all',
    preset_id: body.preset_id,
    base_policy: activeGlobalPolicy,
    input_control: body.input_control,
    output_control: body.output_control,
  });
  res.json({ ok: true, ...result });
});

// 7. Online Contextual Bandit (12D LinUCB) Feedback & Diagnostics
app.get('/v1/bandit/state', (_req, res) => {
  res.json({ ok: true, bandit: sharedContextualBandit.getDiagnostics() });
});

app.post('/v1/bandit/feedback', (req, res) => {
  const { entity_type, entity_id, text, reward } = req.body || {};
  if (typeof reward !== 'number' || !Number.isFinite(reward) || reward < 0 || reward > 1) throw new RequestError(400, 'Reward must be in [0,1]');
  const r = reward;
  let vec: MentalSpaceVector;
  if (text !== undefined) {
    const clean = inputText(text);
    if (!clean) throw new RequestError(400, 'Text required');
    vec = encodeTextQuery(clean);
  } else if (entity_type === 'activity') {
    const act = dataset.activities.find((a) => a.id === entity_id);
    if (!act) throw new RequestError(404, 'Activity not found');
    vec = encodeActivity(act);
  } else {
    choice(entity_type, ['post'], 'entity type');
    const post = dataset.posts.find((p) => p.id === entity_id);
    if (!post) throw new RequestError(404, 'Post not found');
    vec = encodePost(post);
  }
  sharedContextualBandit.recordReward(vec, r);
  res.json({
    ok: true,
    recorded_reward: r,
    bandit: sharedContextualBandit.getDiagnostics(),
  });
});

// 8. 12D Mental Space Clustering & Offline Frontier Benchmarks
app.get('/v1/clusters', (req, res) => {
  const k = numericQuery(req.query.k, 3, 2, 6);
  const entities = dataset.users.map((u) => ({
    id: u.id,
    vector: encodeUserMentalSpace(
      u,
      dataset.posts.filter((p) => p.author_id === u.id)
    ),
  }));
  res.json({ ok: true, k, clusters: clusterMentalSpace(entities, k) });
});

app.get('/v1/benchmark', (_req, res) => {
  res.json({ ok: true, report: runOfflineBenchmark(dataset, { relevance: SAMPLE_RELEVANCE, relevanceSource: "synthetic_manual_demo" }) });
});

const requestErrorHandler: ErrorRequestHandler = (err, _req, res, _next) => {
  const status = err instanceof RequestError ? err.status : err?.status === 400 ? 400 : err?.status === 413 ? 413 : 500;
  res.status(status).json({ ok: false, error: err instanceof RequestError ? err.message : status === 400 ? 'Malformed JSON' : status === 413 ? 'Payload too large' : 'Internal server error' });
};
app.use(requestErrorHandler);

export function startDemoServer(port = PORT) {
  return app.listen(port, '127.0.0.1', () => {
    console.log(`SynapseVec local synthetic demo listening on loopback`);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) startDemoServer();
