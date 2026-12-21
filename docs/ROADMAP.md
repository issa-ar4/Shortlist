# Shortlist roadmap

Milestones from docs/SPEC.md split into 26 steps, each sized for one run. A run does the next unticked step, keeps the tests green, ticks it here, and pushes to `main`. See docs/RULES.md.

`[Run locally]` steps: write the scripts and instructions, test them on a small sample, and stop there.

- [x] Step 1 · M1 · Python package layout, CI (ruff + pytest), README, design notes, and dataset download with checksum verification and extraction
- [x] Step 2 · M1 · Loading and cleaning with polars, positive-interaction threshold, synthetic MovieLens-shaped fixture
- [x] Step 3 · M1 · Time-based train/validation/test splits and held-out cold-start users, with leak tests
- [x] Step 4 · M1 · Evaluation harness: Recall@K, NDCG@K, MRR, coverage, popularity bias, tested against hand-computed values
- [x] Step 5 · M2 · Feature tables (watch histories, genres/tags/year, popularity from training data only), with leak tests
- [x] Step 6 · M2 · Most-popular and item-to-item co-occurrence baselines
- [x] Step 7 · M2 · ALS matrix factorization written from scratch
- [ ] Step 8 · M2 · Baseline evaluation runner; record numbers from a real run
- [ ] Step 9 · M3 · Two-tower model: item tower and user tower with attention pooling
- [ ] Step 10 · M3 · Training loop with in-batch sampled softmax and logQ correction
- [ ] Step 11 · M3 · Training data pipeline and comparison against ALS on Recall@100
- [ ] Step 12 · M4 · FAISS index export (IVF or HNSW), recall lost vs exact search
- [ ] Step 13 · M4 · Retrieval latency benchmark
- [ ] Step 14 · M5 · Ranking features per (user, candidate) pair
- [ ] Step 15 · M5 · LightGBM LambdaRank baseline
- [ ] Step 16 · M5 · DCN-v2 ranking network and training
- [ ] Step 17 · M5 · NDCG@10 comparison of the rankers over retrieved candidates
- [ ] Step 18 · M6 · Cold start for new users from a few ratings
- [ ] Step 19 · M6 · Cold start for new movies from content features
- [ ] Step 20 · M6 · Diversity re-rank across genres and its effect on the metrics
- [ ] Step 21 · M7 · In-process feature store and FastAPI `/recommend?user_id=` with per-stage timing
- [ ] Step 22 · M7 · `/recommend/anonymous` and the demo page
- [ ] Step 23 · M7 · Load test reporting p50 and p99, end to end and per stage
- [ ] Step 24 · M8 · `pipelines/` one-command rebuild; tested on a sample ([Run locally] for full MovieLens 32M)
- [ ] Step 25 · M8 · Final results script that writes bench/RESULTS.md from the harness output
- [ ] Step 26 · -- · Final pass: README design write-up and polish
