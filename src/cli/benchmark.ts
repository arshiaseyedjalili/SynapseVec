/**
 * SynapseVec — CLI Scientific Benchmark Runner
 * Executes offline NDCG@5, MRR, ILD diversity, privacy firewall, and P50/P95 latency suite.
 */

import { clearVectorCache } from '../core/encoder';
import { runOfflineBenchmark } from '../core/evaluator';
import { clusterMentalSpace } from '../core/similarityEngine';
import { encodeUserMentalSpace } from '../core/encoder';
import { createSampleDataset, SAMPLE_RELEVANCE } from '../data/sampleDataset';

clearVectorCache(true);
const dataset = createSampleDataset();

// Warmup pass for realistic L1 cache steady-state measurement
runOfflineBenchmark(dataset, { relevance: SAMPLE_RELEVANCE, relevanceSource: "synthetic_manual_demo" });
const report = runOfflineBenchmark(dataset, { relevance: SAMPLE_RELEVANCE, relevanceSource: "synthetic_manual_demo" });

const clusters = clusterMentalSpace(
  dataset.users.map((u) => ({
    id: u.id,
    vector: encodeUserMentalSpace(
      u,
      dataset.posts.filter((p) => p.author_id === u.id)
    ),
  })),
  3
);

console.log('\n=== SynapseVec 12D Mental Space — Scientific Benchmark Report ===');
console.log(JSON.stringify({ report, clusters }, null, 2));

if (report.privacy_leaks_detected > 0) {
  console.error('CRITICAL: Privacy firewall audit detected PII leakage!');
  process.exit(1);
}
if (report.ndcg_at_5 === null || report.ndcg_at_5 < 0 || report.ndcg_at_5 > 1) {
  console.error('Benchmark regression: explicit judgment metric outside [0,1] or unavailable');
  process.exit(1);
}
