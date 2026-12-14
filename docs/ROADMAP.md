# Shortlist roadmap

Milestones from docs/SPEC.md split into one step per day, 2026-12-14 to 2027-01-08. A run does the earliest unticked step dated today or earlier, keeps the tests green, ticks it here, and pushes to `main`. See docs/RULES.md.

`[Run locally]` steps: write the scripts and instructions, test them on a small sample, and stop there.

- [x] 2026-12-14 · M1 · Python package layout, CI (ruff + pytest), README, design notes, and dataset download with checksum verification and extraction
- [ ] 2026-12-15 · M1 · Loading and cleaning with polars, positive-interaction threshold, synthetic MovieLens-shaped fixture
- [ ] 2026-12-16 · M1 · Time-based train/validation/test splits and held-out cold-start users, with leak tests
- [ ] 2026-12-17 · M1 · Evaluation harness: Recall@K, NDCG@K, MRR, coverage, popularity bias, tested against hand-computed values
- [ ] 2026-12-18 · M2 · Feature tables (watch histories, genres/tags/year, popularity from training data only), with leak tests
- [ ] 2026-12-19 · M2 · Most-popular and item-to-item co-occurrence baselines
- [ ] 2026-12-20 · M2 · ALS matrix factorization written from scratch
- [ ] 2026-12-21 · M2 · Baseline evaluation runner; record numbers from a real run
- [ ] 2026-12-22 · M3 · Two-tower model: item tower and user tower with attention pooling
- [ ] 2026-12-23 · M3 · Training loop with in-batch sampled softmax and logQ correction
- [ ] 2026-12-24 · M3 · Training data pipeline and comparison against ALS on Recall@100
- [ ] 2026-12-25 · M4 · FAISS index export (IVF or HNSW), recall lost vs exact search
- [ ] 2026-12-26 · M4 · Retrieval latency benchmark
- [ ] 2026-12-27 · M5 · Ranking features per (user, candidate) pair
- [ ] 2026-12-28 · M5 · LightGBM LambdaRank baseline
- [ ] 2026-12-29 · M5 · DCN-v2 ranking network and training
- [ ] 2026-12-30 · M5 · NDCG@10 comparison of the rankers over retrieved candidates
- [ ] 2026-12-31 · M6 · Cold start for new users from a few ratings
- [ ] 2027-01-01 · M6 · Cold start for new movies from content features
- [ ] 2027-01-02 · M6 · Diversity re-rank across genres and its effect on the metrics
- [ ] 2027-01-03 · M7 · In-process feature store and FastAPI `/recommend?user_id=` with per-stage timing
- [ ] 2027-01-04 · M7 · `/recommend/anonymous` and the demo page
- [ ] 2027-01-05 · M7 · Load test reporting p50 and p99, end to end and per stage
- [ ] 2027-01-06 · M8 · `pipelines/` one-command rebuild; tested on a sample ([Run locally] for full MovieLens 32M)
- [ ] 2027-01-07 · M8 · Final results script that writes bench/RESULTS.md from the harness output
- [ ] 2027-01-08 · -- · Final pass: README design write-up and polish
