import test from 'node:test';
import assert from 'node:assert/strict';
import { runCli } from '../src/cli/synapsevec';
import {
  angularSimilarity,
  clearVectorCache,
  clusterMentalSpace,
  compareEntities,
  computeDebiasedPropensityWeight,
  computeExposureGini,
  computePairwiseSimilarityMatrix,
  computeSnipsEstimator,
  computeSteckCalibrationKL,
  ContextualLinUCBBandit,
  cosineSimilarity,
  createSampleDataset,
  createZeroVector,
  detectSimilarActivities,
  detectSimilarPeople,
  detectSimilarPosts,
  DIMENSION_KEYS,
  encodeActivity,
  encodePost,
  encodeTextQuery,
  encodeUserMentalSpace,
  euclideanSimilarity,
  getVectorCacheMetrics,
  l2Norm,
  l2Normalize,
  recommendControlled,
  resolveAndValidateControlPolicy,
  runOfflineBenchmark,
  evaluateRankedRelevance,
  deriveSessionFeedbackState,
} from '../src/index';

test('1. 12D Vector Bounds, L2 Hypersphere Normalization & Geometric Metrics', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;
  const marcus = ds.users.find((u) => u.id === 'usr_marcus')!;
  const sara = ds.users.find((u) => u.id === 'usr_sara')!;

  const vElena = encodeUserMentalSpace(elena, ds.posts.filter((p) => p.author_id === elena.id));
  const vMarcus = encodeUserMentalSpace(marcus, ds.posts.filter((p) => p.author_id === marcus.id));
  const vSara = encodeUserMentalSpace(sara, ds.posts.filter((p) => p.author_id === sara.id));

  for (const k of DIMENSION_KEYS) {
    assert.ok(vElena[k] >= 0 && vElena[k] <= 1, `Axis ${k} out of [0,1]: ${vElena[k]}`);
  }

  // Unit hypersphere projection invariant
  const unit = l2Normalize(vElena);
  assert.ok(Math.abs(l2Norm(unit) - 1) < 1e-2, `Expected unit L2 norm ~1, got ${l2Norm(unit)}`);

  // Self-similarity invariants
  assert.equal(cosineSimilarity(vElena, vElena), 1);
  assert.equal(angularSimilarity(vElena, vElena), 1);
  assert.equal(euclideanSimilarity(vElena, vElena), 1);

  // Zero-vector safety
  const zero = createZeroVector();
  assert.equal(cosineSimilarity(vElena, zero), 0);
  assert.equal(angularSimilarity(vElena, zero), 0);

  // Two systems-engineer endurance runners (Elena & Marcus) must be closer than Elena & Sara (calm/sleep specialist)
  const simElenaMarcus = cosineSimilarity(vElena, vMarcus);
  const simElenaSara = cosineSimilarity(vElena, vSara);
  assert.ok(
    simElenaMarcus > simElenaSara,
    `Expected Elena-Marcus (${simElenaMarcus}) > Elena-Sara (${simElenaSara})`
  );
});

test('2. Deterministic Cold-Start Stability & Content-Addressable L1 Vector Cache', () => {
  clearVectorCache(true);
  const ds = createSampleDataset();
  const liam = ds.users.find((u) => u.id === 'usr_liam')!;

  const v1 = encodeUserMentalSpace(liam);
  const v2 = encodeUserMentalSpace(liam);
  assert.deepEqual(v1, v2, 'Cold-start encoding must be 100% deterministic');

  const q1 = encodeTextQuery('Morning 5k running habit and calm breathwork');
  const q2 = encodeTextQuery('Morning 5k running habit and calm breathwork');
  assert.deepEqual(q1, q2);
  assert.ok(q1.physical_vitality > 0.35 && q1.mindfulness_calm > 0.35);

  const post = ds.posts[0];
  encodePost(post);
  encodePost(post);
  encodeActivity(ds.activities[0]);
  encodeActivity(ds.activities[0]);

  const metrics = getVectorCacheMetrics();
  assert.ok(metrics.user_hits >= 1);
  assert.ok(metrics.query_hits >= 1);
  assert.ok(metrics.post_hits >= 1);
  assert.ok(metrics.activity_hits >= 1);
  assert.ok(metrics.hit_ratio_percent >= 50);
});

test('3. Cross-Entity Pairwise Cosine Matrix Symmetry & Diagonal Identity', () => {
  const ds = createSampleDataset();
  const entities = [
    { id: ds.users[0].id, label: 'Elena', type: 'user' as const, vector: encodeUserMentalSpace(ds.users[0]) },
    { id: ds.posts[0].id, label: 'Post101', type: 'post' as const, vector: encodePost(ds.posts[0]) },
    { id: ds.activities[0].id, label: 'Run5K', type: 'activity' as const, vector: encodeActivity(ds.activities[0]) },
  ];
  const mat = computePairwiseSimilarityMatrix(entities);
  assert.equal(mat.matrix.length, 3);
  for (let i = 0; i < 3; i++) {
    assert.equal(mat.matrix[i][i], 1);
    for (let j = 0; j < 3; j++) {
      assert.equal(mat.matrix[i][j], mat.matrix[j][i], 'Similarity matrix must be symmetric');
    }
  }
});

test('4. Multi-Objective Post Detection, Greedy MMR Diversity & 70/20/10 Policy Split', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;

  const res = detectSimilarPosts(elena, ds, { limit: 10, mmrLambda: 0.72 });
  assert.equal(res.items.length, 10);
  assert.equal(
    res.policy_split.core_70 + res.policy_split.related_20 + res.policy_split.exploration_10,
    10
  );

  for (const item of res.items) {
    assert.ok(item.score > 0 && item.score <= 1);
    assert.ok(item.shared_dimensions.length >= 1);
    assert.ok(item.explanation.length > 20);
  }
});

test('5. Time-Decayed Negative Feedback (NOT_INTERESTED downranks; HIDDEN_POST removes)', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;
  const baseline = detectSimilarPosts(elena, ds, { limit: 10 });
  const topPostId = baseline.items[0].post.id;

  // NOT_INTERESTED softens score without deleting the post
  const withDislike = {
    ...ds,
    events: [
      ...ds.events,
      {
        event_id: 'ev_neg_1',
        user_id: elena.id,
        event_type: 'NOT_INTERESTED' as const,
        entity_type: 'post' as const,
        entity_id: topPostId,
        timestamp: new Date().toISOString(),
      },
    ],
  };
  const afterDislike = detectSimilarPosts(elena, withDislike, { limit: 10 });
  const penalized = afterDislike.items.find((i) => i.post.id === topPostId)!;
  assert.ok(penalized.breakdown.negative_feedback_penalty >= 0.5);
  assert.ok(penalized.score < baseline.items[0].score);

  // HIDDEN_POST removes item completely
  const withHide = {
    ...ds,
    events: [
      ...ds.events,
      {
        event_id: 'ev_hide_1',
        user_id: elena.id,
        event_type: 'HIDDEN_POST' as const,
        entity_type: 'post' as const,
        entity_id: topPostId,
        timestamp: new Date().toISOString(),
      },
    ],
  };
  const afterHide = detectSimilarPosts(elena, withHide, { limit: 10 });
  assert.equal(
    afterHide.items.some((i) => i.post.id === topPostId),
    false
  );
});

test('6. Privacy-Verified Peer Affinity Detection Masks Private Profiles with Zero PII Leakage', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;

  const peers = detectSimilarPeople(elena, ds, {
    limit: 10,
    excludeAlreadyFollowing: false,
  });

  // Marcus should be high affinity with mutual connections (Sara & Devon)
  const marcusMatch = peers.items.find((p) => p.candidate_id === 'usr_marcus');
  assert.ok(marcusMatch);
  assert.ok(marcusMatch!.mutual_connections_count >= 2);
  assert.ok(marcusMatch!.compatibility_percent >= 70);

  // Private user Nadia MUST be masked with zero PII leakage
  const privMatch = peers.items.find((p) => p.candidate_id === 'private_peer_usr_nadia_priv');
  assert.ok(privMatch, 'Private user should be returned under masked handle');
  assert.equal(privMatch!.is_private, true);
  assert.equal(privMatch!.introduction_mode, 'mutual_consent_request');
  assert.equal(privMatch!.privacy_verified, true);

  const serialized = JSON.stringify(peers.items);
  assert.equal(serialized.includes('Nadia PrivateSurname'), false);
  assert.equal(serialized.includes('nadia.secret@private.example'), false);
  assert.equal(serialized.includes('+41-79-000-1122'), false);
  assert.equal(serialized.includes('46.2044,6.1432'), false);
});

test('7. Balance-Aware Activity Detector Adapts to Repeated Skips & Sleep Deprivation', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;

  const fatiguedDs = {
    ...ds,
    events: [
      ...ds.events,
      {
        event_id: 'ev_sleep_low',
        user_id: elena.id,
        event_type: 'LOGGED_SLEEP' as const,
        entity_type: 'sleep' as const,
        entity_id: 'sleep_last_night',
        timestamp: new Date().toISOString(),
        metadata: { sleep_hours: 4.0 },
      },
      {
        event_id: 'ev_skip_1',
        user_id: elena.id,
        event_type: 'SKIPPED_ACTIVITY' as const,
        entity_type: 'activity' as const,
        entity_id: 'act_run_5k',
        timestamp: new Date().toISOString(),
      },
      {
        event_id: 'ev_skip_2',
        user_id: elena.id,
        event_type: 'SKIPPED_ACTIVITY' as const,
        entity_type: 'activity' as const,
        entity_id: 'act_strength_quest',
        timestamp: new Date().toISOString(),
      },
    ],
  };

  const actRes = detectSimilarActivities(elena, fatiguedDs, { limit: 5 });
  assert.equal(actRes.fatigue_or_recovery_mode, true);
  assert.equal(
    actRes.items[0].activity.intensity,
    'low',
    'Recovery mode must prioritize low-intensity restorative activities over high-intensity runs'
  );
});

test('8. Side-by-Side Entity Attribution, Deterministic 12D Clustering & Offline Benchmarks', () => {
  const ds = createSampleDataset();
  const vA = encodeUserMentalSpace(ds.users[0]);
  const vB = encodeUserMentalSpace(ds.users[2]);
  const cmp = compareEntities({ id: ds.users[0].id, vector: vA }, { id: ds.users[2].id, vector: vB }, 3);
  assert.equal(cmp.all_axes.length, 12);
  assert.equal(cmp.shared_top_axes.length, 3);
  assert.equal(cmp.divergent_axes.length, 3);

  const entities = ds.users.map((u) => ({ id: u.id, vector: encodeUserMentalSpace(u) }));
  const clustersA = clusterMentalSpace(entities, 3);
  const clustersB = clusterMentalSpace(entities, 3);
  assert.deepEqual(clustersA, clustersB, 'k-Means++ clustering must be 100% deterministic');
  assert.equal(clustersA.length, 3);
  assert.equal(
    clustersA.reduce((sum, c) => sum + c.member_ids.length, 0),
    ds.users.length
  );

  const report = runOfflineBenchmark(ds);
  assert.equal(report.privacy_leaks_detected, 0);
  assert.equal(report.ndcg_at_5, null);
  assert.equal(report.mrr, null);
  assert.equal(report.snips_counterfactual_utility, null);
  assert.equal(report.judged_users, 0);
  assert.ok(report.intra_list_diversity_ild > 0);
  assert.ok(report.strategy_comparison && Object.keys(report.strategy_comparison).length === 4);
});

test('9. Input Control Governance: Axis Steering, Pre-Ranking Filters, Cold-Start & Policy Clamping Audit', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;

  // 1. Out-of-range control parameters must be safely clamped and logged in audit trace
  const { policy, audit } = resolveAndValidateControlPolicy({
    input_control: {
      dimension_weights: { sleep_recovery: 9.5 },
      temporal_decay: { session_half_life_min: 1 },
    },
    output_control: {
      objectives: { popularity_debias_eta: 5.0 },
    },
  });
  assert.equal(policy.input_control.dimension_weights.sleep_recovery, 3.0);
  assert.equal(policy.input_control.temporal_decay.session_half_life_min, 5);
  assert.equal(policy.output_control.objectives.popularity_debias_eta, 1.0);
  assert.ok(audit.clamped_fields.length >= 3);

  // 2. Input format & tag gates filter candidate pool deterministically before ranking
  const gated = recommendControlled(elena, ds, {
    target: 'posts',
    input_control: {
      dimension_weights: { sleep_recovery: 2.0, mindfulness_calm: 1.8, physical_vitality: 0.2 },
      candidate_filters: {
        allowed_formats: ['reflection', 'audio'],
      },
    },
  });
  assert.ok(gated.input_filtering_summary.filtered_out_posts_count > 0);
  for (const item of gated.posts || []) {
    assert.ok(item.post.format === 'reflection' || item.post.format === 'audio');
  }
  assert.ok(
    (gated.user_vector?.sleep_recovery || 0) >= (gated.user_vector?.physical_vitality || 0),
    'Input axis steering must reshape active user vector as requested'
  );
});

test('10. Output Control Governance: DPP, Steck KL Calibration, Author Caps, Anonymize-All & Payload Shaping', () => {
  const ds = createSampleDataset();
  const elena = ds.users.find((u) => u.id === 'usr_elena')!;

  // 1. Fast Greedy MAP DPP with strict max 1 item per author
  const dppRes = recommendControlled(elena, ds, {
    target: 'posts',
    output_control: {
      rerank_strategy: 'dpp',
      constraints: { limit: 5, max_items_per_author: 1 },
    },
  });
  const authors = (dppRes.posts || []).map((p) => p.post.author_id);
  assert.equal(new Set(authors).size, authors.length, 'max_items_per_author=1 must be strictly enforced');
  assert.equal(dppRes.pareto_metrics?.exposure_gini, 0);
  assert.ok((dppRes.pareto_metrics?.dpp_log_det_volume ?? -999) > -50);

  // 2. Steck KL Calibration produces finite non-negative divergence
  const calRes = recommendControlled(elena, ds, {
    target: 'posts',
    preset_id: 'steck_strict_calibration',
  });
  const kl = computeSteckCalibrationKL(
    calRes.user_vector!,
    (calRes.posts || []).map((p) => p.post_vector!)
  );
  assert.ok(kl >= 0 && kl < 1.0);

  // 3. Output anonymize_all + lean response contract strips vectors & explanations cleanly
  const leanAnon = recommendControlled(elena, ds, {
    target: 'people',
    output_control: {
      privacy_mode: 'anonymize_all',
      response_contract: {
        include_vectors: false,
        include_explanations: false,
        include_score_breakdown: false,
      },
    },
  });
  assert.equal(leanAnon.user_vector, undefined);
  for (const p of leanAnon.people || []) {
    assert.equal(p.is_private, true);
    assert.equal(p.introduction_mode, 'mutual_consent_request');
    assert.equal(p.mental_vector, undefined);
    assert.equal(p.explanation, undefined);
    assert.ok(p.display_name.includes('Anonymized'));
  }
});

test('11. Counterfactual Popularity Debiasing (IPS), SNIPS Estimator & Exposure Gini Fairness', () => {
  const headWeight = computeDebiasedPropensityWeight(200, 40, 0.8);
  const tailWeight = computeDebiasedPropensityWeight(8, 40, 0.8);
  assert.ok(tailWeight > headWeight, 'IPS debiasing must upweight long-tail items relative to head items');
  assert.equal(computeDebiasedPropensityWeight(200, 40, 0), 1.0);

  const snips = computeSnipsEstimator([
    { reward: 0.9, propensity: 0.8 },
    { reward: 0.7, propensity: 0.2 },
  ]);
  assert.ok(snips > 0.7 && snips < 0.85);

  assert.equal(computeExposureGini(['a', 'b', 'c', 'd']), 0);
  assert.ok(computeExposureGini(['a', 'a', 'a', 'a', 'b']) > 0.2);
});

test('12. Online 12D Contextual Bandit (LinUCB) Exact Sherman-Morrison Updates', () => {
  const bandit = new ContextualLinUCBBandit(1.0);
  const runVec = encodeTextQuery('Morning 5K tempo run endurance workout');
  const calmVec = encodeTextQuery('Evening meditation breathwork sleep recovery');

  const beforeRun = bandit.scoreContext(runVec, 0.5);
  const traceBefore = bandit.getDiagnostics().posterior_trace_uncertainty;

  // Feed positive rewards for running context
  bandit.recordReward(runVec, 1.0);
  bandit.recordReward(runVec, 0.95);
  bandit.recordReward(calmVec, 0.1);

  const afterRun = bandit.scoreContext(runVec, 0.5);
  const afterCalm = bandit.scoreContext(calmVec, 0.5);
  const traceAfter = bandit.getDiagnostics().posterior_trace_uncertainty;

  assert.ok(
    afterRun.uncertainty_std < beforeRun.uncertainty_std,
    'Epistemic uncertainty must shrink after observing feedback in the same direction'
  );
  assert.ok(
    traceAfter < traceBefore,
    'Posterior covariance trace must monotonically decrease with observations'
  );
  assert.ok(
    afterRun.expected_reward > afterCalm.expected_reward,
    'LinUCB expected reward must rank positively rewarded context above low-reward context'
  );
});

test('13. Specialized CLI (`synapsevec`) Executes Recommend, Encode, Compare & Benchmark Cleanly', async () => {
  const origLog = console.log;
  const captured: string[] = [];
  console.log = (...args: unknown[]) => captured.push(args.map(String).join(' '));
  try {
    const code1 = await runCli([
      'recommend',
      '--user',
      'usr_elena',
      '--strategy',
      'dpp',
      '--steer',
      'sleep_recovery=1.8',
      '--max-author',
      '1',
      '--json',
    ]);
    assert.equal(code1, 0);
    const parsedRec = JSON.parse(captured.join('\n'));
    assert.equal(parsedRec.control_audit.rerank_strategy, 'dpp');
    assert.equal(parsedRec.pareto_metrics.exposure_gini, 0);

    captured.length = 0;
    const code2 = await runCli(['encode-text', 'Morning 5K run and meditation', '--json']);
    assert.equal(code2, 0);
    const parsedEnc = JSON.parse(captured.join('\n'));
    assert.ok(parsedEnc.vector.physical_vitality > 0.3);

    captured.length = 0;
    const code3 = await runCli(['benchmark', '--json']);
    assert.equal(code3, 0);
    const parsedBench = JSON.parse(captured.join('\n'));
    assert.equal(parsedBench.privacy_leaks_detected, 0);
  } finally {
    console.log = origLog;
  }
});

test('Explicit relevance measures missed items and no judged positives honestly', () => {
  const judges = { a: 2, b: 1, c: 0 };
  assert.deepEqual(evaluateRankedRelevance(['a','b'], judges), { ndcg: 1, mrr: 1 });
  assert.deepEqual(evaluateRankedRelevance(['c'], judges), { ndcg: 0, mrr: 0 });
  assert.ok(evaluateRankedRelevance(['b'], judges)!.ndcg < 0.4);
  assert.equal(evaluateRankedRelevance(['a'], { a: 0 }), null);
  assert.ok(evaluateRankedRelevance(['a','a'], judges)!.ndcg < 1);
  const ds = createSampleDataset();
  const report = runOfflineBenchmark(ds, { relevance: { usr_elena: { post_101: 2 } }, relevanceSource: 'unit_fixture' });
  assert.equal(report.judged_users, 1);
  assert.equal(report.relevance_source, 'unit_fixture');
  assert.equal(report.snips_counterfactual_utility, null);
});

test('Configured exponential half-lives really halve session and negative signals', () => {
  const ds = createSampleDataset();
  const user = ds.users[0];
  const post = ds.posts[0];
  const vec = createZeroVector();
  vec.physical_vitality = 0.8;
  const now = 1_700_000_000_000;
  const derive = (hours: number, eventType: 'LIKED_POST' | 'NOT_INTERESTED') =>
    deriveSessionFeedbackState(user.id, [{
      event_id: 'e', user_id: user.id, event_type: eventType, entity_type: 'post',
      entity_id: post.id, timestamp: new Date(now - hours * 3600000).toISOString()
    }], new Map([[post.id, post]]), new Map([[post.id, vec]]), new Map(), new Map(),
    now, { session_half_life_min: 60, negative_feedback_half_life_days: 1 });
  assert.ok(Math.abs(derive(1,'LIKED_POST').session_boosts.physical_vitality / derive(0,'LIKED_POST').session_boosts.physical_vitality - 0.5) < 1e-10);
  assert.ok(Math.abs(derive(24,'NOT_INTERESTED').dimension_penalties.physical_vitality / derive(0,'NOT_INTERESTED').dimension_penalties.physical_vitality - 0.5) < 1e-10);
});

test('Local demo API rejects private identifiers and malformed mutation inputs', async () => {
  const { app } = await import('../src/server/api');
  const server = app.listen(0, '127.0.0.1');
  await new Promise<void>((resolve, reject) => {
    server.once('listening', resolve);
    server.once('error', reject);
  });
  const addr = server.address();
  assert.ok(addr && typeof addr !== 'string');
  const base = `http://127.0.0.1:${addr.port}`;
  const post = (url: string, data: unknown, method = 'POST') => fetch(base+url, { method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(data) });
  try {
    const dataset = await (await fetch(base+'/v1/dataset')).json() as {users: {is_private: boolean}[], posts: {author_id: string}[]};
    assert.ok(dataset.users.length > 0);
    assert.ok(dataset.users.every(u => !u.is_private));
    assert.ok(dataset.posts.every(p => p.author_id !== 'usr_nadia_priv'));
    assert.equal((await fetch(base+'/v1/encode/user/usr_nadia_priv')).status, 404);
    assert.equal((await fetch(base+'/v1/encode/user/unknown')).status, 404);
    assert.equal((await fetch(base+'/v1/detect/posts?limit=nope')).status, 400);
    assert.equal((await post('/v1/recommend/controlled',{input_control:{candidate_filters:{required_tags:'bad'}}})).status, 400);
    assert.equal((await post('/v1/control/policy',{output_control:{privacy_mode:'bad'}},'PUT')).status, 400);
    assert.equal((await post('/v1/events',{user_id:'usr_elena',event_type:'BOGUS',entity_type:'post',entity_id:'post_101'})).status, 400);
    assert.equal((await post('/v1/bandit/feedback',{entity_id:'post_106',entity_type:'post',reward:1})).status, 404);
    assert.equal((await post('/v1/bandit/feedback',{entity_id:'post_101',entity_type:'post',reward:2})).status, 400);
    assert.equal((await fetch(base+'/v1/dataset',{headers:{origin:'https://example.org'}})).status, 403);
    const valid = await post('/v1/recommend/controlled',{user_id:'usr_elena',target:'all'});
    assert.equal(valid.status, 200);
    const serialized = await valid.text();
    assert.ok(!serialized.includes('usr_nadia_priv'));
    assert.ok(!serialized.includes('nadia.secret@private.example'));
  } finally { await new Promise<void>((resolve, reject) => server.close(err => err ? reject(err) : resolve())); }
});

test('zero vectors give finite cosine and angular scores in either position', () => {
  const zero = createZeroVector();
  const unit = { ...zero, [DIMENSION_KEYS[0]]: 1 };

  for (const similarity of [cosineSimilarity, angularSimilarity]) {
    assert.equal(similarity(unit, unit), 1);
    assert.equal(similarity(zero, unit), 0);
    assert.equal(similarity(unit, zero), 0);
    assert.equal(similarity(zero, createZeroVector()), 0);
  }
});
