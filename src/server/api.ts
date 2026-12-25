/**
 * SynapseVec — Production REST API & Swiss Scientific Monograph Workbench Server
 */

import express from 'express';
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
import { createSampleDataset } from '../data/sampleDataset';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 4012);
const app = express();
app.use(express.json({ limit: '2mb' }));

// In-memory live dataset & mutable global default Input/Output Control Policy
const dataset = createSampleDataset();
let activeGlobalPolicy: UnifiedControlPolicy = {
  preset_id: 'pareto_research_default',
  input_control: DEFAULT_INPUT_CONTROL,
  output_control: DEFAULT_OUTPUT_CONTROL,
};

function findUserOrDefault(userId?: string) {
  if (!userId) return dataset.users[0];
  return (
    dataset.users.find(
      (u) => u.id === userId || u.handle.toLowerCase() === userId.toLowerCase()
    ) || dataset.users[0]
  );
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
  const text = String(req.body?.text || '').trim();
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
  const limit = Number(req.query.limit) || 10;
  const mmrLambda = req.query.mmr_lambda ? Number(req.query.mmr_lambda) : 0.74;
  const result = detectSimilarPosts(user, dataset, { limit, mmrLambda });
  res.json({ ok: true, user_id: user.id, ...result });
});

app.get('/v1/detect/people', (req, res) => {
  const user = findUserOrDefault(req.query.user_id as string);
  const limit = Number(req.query.limit) || 6;
  const excludeFollowing = req.query.exclude_following !== 'false';
  const result = detectSimilarPeople(user, dataset, {
    limit,
    excludeAlreadyFollowing: excludeFollowing,
  });
  res.json({ ok: true, user_id: user.id, ...result });
});

app.get('/v1/detect/activities', (req, res) => {
  const user = findUserOrDefault(req.query.user_id as string);
  const limit = Number(req.query.limit) || 6;
  const result = detectSimilarActivities(user, dataset, { limit });
  res.json({ ok: true, user_id: user.id, ...result });
});

// 5. Real-Time Event Ingestion (Demonstrates Live 12D Vector Adaptation)
app.post('/v1/events', (req, res) => {
  const body = req.body || {};
  const user = findUserOrDefault(body.user_id);
  const ev: BehavioralEvent = {
    event_id: `ev_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    user_id: user.id,
    event_type: body.event_type || 'LIKED_POST',
    entity_type: body.entity_type || 'post',
    entity_id: String(body.entity_id || 'post_101'),
    timestamp: new Date().toISOString(),
    metadata: body.metadata,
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
  const r = typeof reward === 'number' ? reward : 1.0;
  let vec: MentalSpaceVector;
  if (typeof text === 'string' && text.trim()) {
    vec = encodeTextQuery(text);
  } else if (entity_type === 'activity') {
    const act = dataset.activities.find((a) => a.id === entity_id) || dataset.activities[0];
    vec = encodeActivity(act);
  } else {
    const post = dataset.posts.find((p) => p.id === entity_id) || dataset.posts[0];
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
  const k = Math.max(2, Math.min(6, Number(req.query.k) || 3));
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
  res.json({ ok: true, report: runOfflineBenchmark(dataset) });
});

app.listen(PORT, () => {
  console.log(`SynapseVec 12D Mental Space Engine running at http://localhost:${PORT}`);
});
