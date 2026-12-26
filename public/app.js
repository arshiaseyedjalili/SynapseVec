// SynapseVec — Interactive Swiss Scientific Monograph Studio (v2.0 Controllable RecSys)

let datasetState = null;
let presetsList = [];
let lastControlPayload = null;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[ch]);
}

async function fetchJson(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function getShortAxisLabel(dimKey, fallback) {
  const found = datasetState?.dimensions?.find((d) => d.key === dimKey);
  return found ? found.shortLabel : fallback;
}

function renderRadarSvg(dimensions, vecA, vecB) {
  const w = 520;
  const h = 410;
  const cx = 260;
  const cy = 205;
  const r = 148;

  const parts = [];
  for (const ring of [0.25, 0.5, 0.75, 1.0]) {
    const pts = dimensions
      .map((_, i) => {
        const ang = ((-90 + i * 30) * Math.PI) / 180;
        return `${(cx + r * ring * Math.cos(ang)).toFixed(1)},${(cy + r * ring * Math.sin(ang)).toFixed(1)}`;
      })
      .join(' ');
    parts.push(
      `<polygon points="${pts}" fill="${ring === 1 ? 'rgba(248,250,252,0.85)' : 'none'}" stroke="#CBD5E1" stroke-width="1"/>`
    );
  }

  dimensions.forEach((d, i) => {
    const ang = ((-90 + i * 30) * Math.PI) / 180;
    const x2 = cx + r * Math.cos(ang);
    const y2 = cy + r * Math.sin(ang);
    parts.push(`<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#CBD5E1" stroke-width="1"/>`);
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    let anchor = 'middle';
    let lx = cx + (r + 22) * cosA;
    if (cosA > 0.25) {
      anchor = 'start';
      lx = cx + (r + 12) * cosA;
    } else if (cosA < -0.25) {
      anchor = 'end';
      lx = cx + (r + 12) * cosA;
    }
    const ly = cy + (r + 19) * sinA + 4;
    parts.push(
      `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" fill="#334155" font-size="11.5" font-weight="600" text-anchor="${anchor}" font-family="IBM Plex Mono, Consolas, monospace">${escapeHtml(d.shortLabel)}</text>`
    );
  });

  const polyPts = (vec) =>
    dimensions
      .map((d, i) => {
        const ang = ((-90 + i * 30) * Math.PI) / 180;
        const val = vec[d.key] || 0;
        return `${(cx + r * val * Math.cos(ang)).toFixed(1)},${(cy + r * val * Math.sin(ang)).toFixed(1)}`;
      })
      .join(' ');

  parts.push(
    `<polygon points="${polyPts(vecB)}" fill="rgba(5,150,105,0.14)" stroke="#059669" stroke-width="2" stroke-linejoin="round"/>`
  );
  parts.push(
    `<polygon points="${polyPts(vecA)}" fill="rgba(37,99,235,0.16)" stroke="#2563EB" stroke-width="2.4" stroke-linejoin="round"/>`
  );

  dimensions.forEach((d, i) => {
    const ang = ((-90 + i * 30) * Math.PI) / 180;
    const val = vecA[d.key] || 0;
    const px = cx + r * val * Math.cos(ang);
    const py = cy + r * val * Math.sin(ang);
    parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.4" fill="#2563EB"/>`);
  });

  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="max-width:100%;height:auto">${parts.join('')}</svg>`;
}

async function refreshComparison() {
  const userA = document.getElementById('userASelect').value;
  const userB = document.getElementById('userBSelect').value;
  const res = await fetchJson('/v1/similarity/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_a_id: userA, user_b_id: userB }),
  });
  const m = res.comparison.metrics;
  document.getElementById('cosineReadout').textContent = `cos(u, v) = ${m.cosine.toFixed(4)}`;
  document.getElementById('kpiCosine').textContent = m.cosine.toFixed(4);
  document.getElementById('kpiAngular').textContent = m.angular.toFixed(4);
  document.getElementById('kpiEuclidean').textContent = m.euclidean.toFixed(4);

  document.getElementById('radarContainer').innerHTML = renderRadarSvg(
    datasetState.dimensions,
    res.vector_a,
    res.vector_b
  );

  const sortedAxes = [...res.comparison.all_axes].sort((a, b) => b.joint_synergy - a.joint_synergy);
  document.getElementById('axisAttributionList').innerHTML = sortedAxes
    .slice(0, 7)
    .map(
      (ax) => `
      <div class="bar-line">
        <span>${escapeHtml(getShortAxisLabel(ax.dimension, ax.label))}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round(ax.joint_synergy * 100)}%;background:#2563EB"></div></div>
        <span>${ax.joint_synergy.toFixed(2)}</span>
      </div>`
    )
    .join('');
}

async function runTextProbe() {
  const text = document.getElementById('textProbeInput').value;
  const res = await fetchJson('/v1/encode/text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  document.getElementById('textProbeOutput').innerHTML = res.top_dimensions
    .map(
      (item) => `
      <div class="bar-line">
        <span>${escapeHtml(item.meta.shortLabel)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round(item.score * 100)}%;background:#059669"></div></div>
        <span>${item.score.toFixed(2)}</span>
      </div>`
    )
    .join('');
}

async function refreshMatrix() {
  const res = await fetchJson('/v1/similarity/matrix');
  const m = res.matrix;
  document.getElementById('matrixMeta').textContent = `Mean off-diagonal cos = ${m.mean_off_diagonal_cosine.toFixed(3)} · ${m.computed_ms}ms`;

  const header = `<tr><th>Entity</th>${m.entity_labels.map((l) => `<th>${escapeHtml(l)}</th>`).join('')}</tr>`;
  const rows = m.matrix
    .map((row, rIdx) => {
      const cells = row
        .map((v) => {
          const alpha = Math.max(0.08, Math.min(0.88, 0.08 + (v - 0.52) * 1.45));
          const fg = v >= 0.85 ? '#FFFFFF' : '#0F172A';
          return `<td style="background:rgba(37,99,235,${alpha.toFixed(2)});color:${fg}">${v.toFixed(2)}</td>`;
        })
        .join('');
      return `<tr><th>${escapeHtml(m.entity_labels[rIdx])}</th>${cells}</tr>`;
    })
    .join('');

  document.getElementById('matrixTableWrap').innerHTML = `<table class="matrix-table"><thead>${header}</thead><tbody>${rows}</tbody></table>`;
}

function buildControlledPayload() {
  const userId = document.getElementById('detectorUserSelect').value;
  const formatFilter = document.getElementById('formatFilterSelect').value;
  const wVit = Number(document.getElementById('wVitalitySlider').value);
  const wMind = Number(document.getElementById('wMindSlider').value);
  const wTech = Number(document.getElementById('wTechSlider').value);
  const strategy = document.getElementById('strategySelect').value;
  const privacy = document.getElementById('privacySelect').value;
  const maxPerAuthor = Number(document.getElementById('authorCapSelect').value);
  const gamma = Number(document.getElementById('gammaSlider').value);
  const eta = Number(document.getElementById('etaSlider').value);
  const alpha = Number(document.getElementById('alphaSlider').value);

  document.getElementById('wVitalityVal').textContent = wVit.toFixed(1);
  document.getElementById('wMindVal').textContent = wMind.toFixed(1);
  document.getElementById('wTechVal').textContent = wTech.toFixed(1);
  document.getElementById('gammaVal').textContent = gamma.toFixed(2);
  document.getElementById('etaVal').textContent = eta.toFixed(2);
  document.getElementById('alphaVal').textContent = alpha.toFixed(2);

  return {
    user_id: userId,
    target: 'all',
    input_control: {
      dimension_weights: {
        physical_vitality: wVit,
        mindfulness_calm: wMind,
        tech_innovation: wTech,
      },
      candidate_filters: {
        ...(formatFilter ? { allowed_formats: [formatFilter] } : {}),
        exclude_already_followed: false,
      },
    },
    output_control: {
      rerank_strategy: strategy,
      privacy_mode: privacy,
      objectives: {
        calibration_gamma: gamma,
        popularity_debias_eta: eta,
        bandit_exploration_alpha: alpha,
      },
      constraints: {
        limit: 6,
        max_items_per_author: maxPerAuthor,
      },
    },
  };
}

async function refreshDetector() {
  lastControlPayload = buildControlledPayload();
  const res = await fetchJson('/v1/recommend/controlled', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(lastControlPayload),
  });

  const f = res.input_filtering_summary;
  document.getElementById('inputFilterMeta').textContent =
    `${f.eligible_posts_after_input_filters}/${f.raw_posts_count} eligible (${f.filtered_out_posts_count} gated)`;

  const pm = res.pareto_metrics;
  if (pm) {
    document.getElementById('paretoMetricsStrip').innerHTML = [
      { l: 'Steck KL Calibration', v: pm.calibration_kl_divergence.toFixed(4), c: 'cobalt' },
      { l: 'DPP Log-Det Volume', v: pm.dpp_log_det_volume.toFixed(2), c: 'mint' },
      { l: 'ILD Diversity', v: pm.intra_list_diversity_ild.toFixed(3), c: '' },
      { l: 'Exposure Gini', v: pm.exposure_gini.toFixed(3), c: 'amber' },
      { l: 'Long-Tail Share', v: `${Math.round(pm.long_tail_share * 100)}%`, c: 'mint' },
    ]
      .map((x) => `<div class="pareto-cell"><span>${x.l}</span><strong class="${x.c}">${x.v}</strong></div>`)
      .join('');
  }

  const sp = res.policy_split || { core_70: 0, related_20: 0, exploration_10: 0 };
  document.getElementById('policySplitMeta').textContent =
    `Strategy: ${pm?.strategy_used || 'pareto_hybrid'} · Core ${sp.core_70} · Related ${sp.related_20} · Explore ${sp.exploration_10}`;

  document.getElementById('postMatchesList').innerHTML = (res.posts || [])
    .map(
      (it) => `
      <div class="match-item">
        <div class="match-top">
          <div class="match-title">#${it.rank} · ${escapeHtml(it.post.author_handle)} (${escapeHtml(it.post.format)})</div>
          <span class="match-score">Score ${it.score.toFixed(3)}</span>
        </div>
        <div class="match-desc">${escapeHtml(it.post.caption)}</div>
        <div class="bar-line"><span>Mental Cosine</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round((it.breakdown?.semantic_cosine || 0) * 100)}%;background:#2563EB"></div></div><span>${(it.breakdown?.semantic_cosine || 0).toFixed(2)}</span></div>
        <div class="tag-row">
          <span class="tag-chip">${escapeHtml(it.exploration_tier)}</span>
          <span class="tag-chip">Popularity weight=${it.breakdown?.propensity_weight ?? 1}</span>
          <span class="tag-chip">LinUCB +${it.breakdown?.bandit_ucb_bonus ?? 0}</span>
          ${it.breakdown?.is_long_tail ? '<span class="tag-chip" style="color:#059669;border-color:#A7F3D0">Long-Tail</span>' : ''}
        </div>
      </div>`
    )
    .join('') || '<div class="mono-sub">No posts matched the active Input Control filters.</div>';

  document.getElementById('peerMatchesList').innerHTML = (res.people || [])
    .slice(0, 5)
    .map(
      (p) => `
      <div class="match-item">
        <div class="match-top">
          <div class="match-title">#${p.rank} · ${escapeHtml(p.display_name)} (${escapeHtml(p.handle)})</div>
          <span class="match-score mint-bg">${p.compatibility_percent}% match</span>
        </div>
        <div class="match-desc">${escapeHtml(p.explanation || '')}</div>
        <div class="tag-row">
          <span class="tag-chip">cos=${(p.breakdown?.mental_space_cosine || 0).toFixed(3)}</span>
          <span class="tag-chip">mutuals=${p.mutual_connections_count}</span>
          ${p.is_private ? '<span class="tag-chip privacy">Anonymized display</span>' : '<span class="tag-chip">Direct Connect</span>'}
        </div>
      </div>`
    )
    .join('');

  const acts = res.activities || [];
  document.getElementById('activityModeMeta').textContent = acts[0]?.fatigue_adjusted
    ? 'Recovery-First Mode Active (recent low sleep / repeated skip detected)'
    : 'Holistic Balance Mode Active';

  document.getElementById('activityMatchesList').innerHTML = acts
    .slice(0, 4)
    .map(
      (a) => `
      <div class="match-item">
        <div class="match-top">
          <div class="match-title">#${a.rank} · ${escapeHtml(a.activity.title)} (${a.activity.duration_min}m)</div>
          <span class="match-score">${a.score.toFixed(3)}</span>
        </div>
        <div class="match-desc">${escapeHtml(a.explanation || '')}</div>
      </div>`
    )
    .join('');
}

function applyPresetToControls(presetId) {
  const preset = presetsList.find((p) => p.preset_id === presetId);
  if (!preset) return;
  const ic = preset.policy.input_control;
  const oc = preset.policy.output_control;
  document.getElementById('wVitalitySlider').value = ic.dimension_weights.physical_vitality ?? 1.0;
  document.getElementById('wMindSlider').value = ic.dimension_weights.mindfulness_calm ?? 1.0;
  document.getElementById('wTechSlider').value = ic.dimension_weights.tech_innovation ?? 1.0;
  document.getElementById('strategySelect').value = oc.rerank_strategy;
  document.getElementById('privacySelect').value = oc.privacy_mode;
  document.getElementById('authorCapSelect').value = String(oc.constraints.max_items_per_author);
  document.getElementById('gammaSlider').value = oc.objectives.calibration_gamma;
  document.getElementById('etaSlider').value = oc.objectives.popularity_debias_eta;
  document.getElementById('alphaSlider').value = oc.objectives.bandit_exploration_alpha;
  refreshDetector();
}

async function refreshBenchmarks() {
  const [benchRes, clusterRes] = await Promise.all([
    fetchJson('/v1/benchmark'),
    fetchJson('/v1/clusters?k=3'),
  ]);
  const r = benchRes.report;
  const tiles = [
    { lbl: 'Synthetic-label NDCG@5', val: r.ndcg_at_5?.toFixed(3) ?? 'N/A', cls: 'cobalt' },
    { lbl: 'SNIPS (logged data needed)', val: r.snips_counterfactual_utility?.toFixed(3) ?? 'N/A', cls: 'mint' },
    { lbl: 'Steck KL Calibration', val: (r.calibration_kl_divergence ?? 0).toFixed(4), cls: 'cobalt' },
    { lbl: 'Selected-author Gini', val: (r.exposure_gini ?? 0).toFixed(3), cls: 'mint' },
    { lbl: 'Peer fixture PII matches', val: r.privacy_audited_profiles ? String(r.privacy_leaks_detected) : 'N/A', cls: 'mint' },
    { lbl: 'P95 Inference Latency', val: `${r.latency_p95_ms} ms`, cls: 'amber' },
  ];
  document.getElementById('benchmarkGrid').innerHTML = tiles
    .map((t) => `<div class="bench-tile"><div class="lbl">${escapeHtml(t.lbl)}</div><div class="val ${t.cls}">${escapeHtml(t.val)}</div></div>`)
    .join('');

  if (r.strategy_comparison) {
    const rows = Object.entries(r.strategy_comparison)
      .map(
        ([name, s]) => `
        <tr>
          <th style="text-align:left">${escapeHtml(name)}</th>
          <td>${s.ndcg_at_5?.toFixed(3) ?? "N/A"}</td>
          <td>${s.ild.toFixed(3)}</td>
          <td>${s.calibration_kl.toFixed(4)}</td>
          <td>${s.exposure_gini.toFixed(3)}</td>
          <td>${s.dpp_log_det.toFixed(2)}</td>
        </tr>`
      )
      .join('');
    document.getElementById('strategyCompareWrap').innerHTML = `
      <table class="matrix-table" style="margin-top:8px;">
        <thead><tr><th>Strategy</th><th>NDCG@5</th><th>ILD ↑</th><th>Steck KL ↓</th><th>Gini ↓</th><th>DPP LogDet ↑</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  document.getElementById('clustersList').innerHTML = clusterRes.clusters
    .map(
      (c) => `
      <div class="match-item">
        <div class="match-top">
          <div class="match-title">Cluster #${c.cluster_id} · ${escapeHtml(c.archetype_label)}</div>
          <span class="match-score mint-bg">Cohesion ${c.cohesion_cosine.toFixed(3)}</span>
        </div>
        <div class="match-desc">Members (${c.member_ids.length}): ${escapeHtml(c.member_ids.join(', '))}</div>
        <div class="tag-row">${c.dominant_dimensions.map((d) => `<span class="tag-chip">${escapeHtml(d)}</span>`).join('')}</div>
      </div>`
    )
    .join('');
}

async function simulateEvent(eventType, entityType, entityId, metadata) {
  const userId = document.getElementById('detectorUserSelect').value;
  await fetchJson('/v1/events', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_id: userId, event_type: eventType, entity_type: entityType, entity_id: entityId, metadata }),
  });
  await refreshDetector();
}

async function init() {
  const [ds, presetRes] = await Promise.all([
    fetchJson('/v1/dataset'),
    fetchJson('/v1/control/presets'),
  ]);
  datasetState = ds;
  presetsList = presetRes.presets || [];
  document.getElementById('statusPill').textContent = `v2.0 Frontier · ${ds.users.length}U · ${ds.posts.length}P`;

  const opts = ds.users
    .map((u) => `<option value="${escapeHtml(u.id)}">${escapeHtml(u.display_name)} (${escapeHtml(u.handle)})</option>`)
    .join('');

  const selA = document.getElementById('userASelect');
  const selB = document.getElementById('userBSelect');
  const selD = document.getElementById('detectorUserSelect');
  selA.innerHTML = opts;
  selB.innerHTML = opts;
  selD.innerHTML = opts;
  selA.value = ds.users[0].id;
  selB.value = ds.users[1].id;
  selD.value = ds.users[0].id;

  const presetSel = document.getElementById('presetSelect');
  presetSel.innerHTML = presetsList
    .map((p) => `<option value="${escapeHtml(p.preset_id)}">${escapeHtml(p.name)}</option>`)
    .join('');
  presetSel.addEventListener('change', () => applyPresetToControls(presetSel.value));

  selA.addEventListener('change', refreshComparison);
  selB.addEventListener('change', refreshComparison);
  document.getElementById('textProbeBtn').addEventListener('click', runTextProbe);

  for (const id of [
    'detectorUserSelect',
    'formatFilterSelect',
    'wVitalitySlider',
    'wMindSlider',
    'wTechSlider',
    'strategySelect',
    'privacySelect',
    'authorCapSelect',
    'gammaSlider',
    'etaSlider',
    'alphaSlider',
  ]) {
    document.getElementById(id).addEventListener('input', refreshDetector);
    document.getElementById(id).addEventListener('change', refreshDetector);
  }

  document.getElementById('copyPolicyBtn').addEventListener('click', async () => {
    const jsonStr = JSON.stringify(lastControlPayload, null, 2);
    try {
      await navigator.clipboard.writeText(jsonStr);
      const btn = document.getElementById('copyPolicyBtn');
      btn.textContent = 'Copied Policy JSON ✓';
      setTimeout(() => (btn.textContent = 'Copy API JSON'), 1800);
    } catch {
      console.log(jsonStr);
    }
  });

  document.getElementById('rerunBenchBtn').addEventListener('click', refreshBenchmarks);
  document.getElementById('simSleepBtn').addEventListener('click', () =>
    simulateEvent('LOGGED_SLEEP', 'sleep', 'sleep_live', { sleep_hours: 4.0 })
  );
  document.getElementById('simRunBtn').addEventListener('click', () =>
    simulateEvent('COMPLETED_ACTIVITY', 'activity', 'act_run_5k')
  );

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });

  await Promise.all([refreshComparison(), runTextProbe(), refreshMatrix(), refreshDetector(), refreshBenchmarks()]);

  // Optional deep-link tab selection (?tab=detector | ?tab=matrix | ?tab=benchmarks)
  const tabParam = new URLSearchParams(window.location.search).get('tab');
  if (tabParam) {
    const targetBtn = [...document.querySelectorAll('.tab-btn')].find(btn => btn.dataset.tab === tabParam);
    if (targetBtn) targetBtn.click();
  }
}

init().catch(err => {
  const status = document.getElementById('statusPill');
  if (status) status.textContent = 'Demo failed to initialize';
  console.error(err);
});
