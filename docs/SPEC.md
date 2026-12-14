# Shortlist spec

Copied from Issa's "Build specs for four resume projects" doc (2026-12-14).

## Two-stage recommendation system (Python)

Shortlist is a movie recommender built the way large platforms build theirs. Stage one (retrieval) narrows tens of thousands of movies down to a few hundred candidates for a user in milliseconds. Stage two (ranking) scores those candidates with a richer model and returns the top 10. It's served as an API, with a small demo page where you rate a few movies and get recommendations.

**Stack.** Python 3.12, PyTorch, polars for data prep, FAISS for nearest-neighbour search, LightGBM for one ranking baseline, FastAPI for serving, and Redis or an in-process store for features.

**Build from scratch.** The data splits and evaluation harness, the baselines including ALS matrix factorization, the two-tower model and its training loop, the ranking network, the feature pipeline and the serving logic. FAISS and LightGBM are fine as tools. Don't use recommender frameworks such as RecBole, TorchRec's built-in models or the `implicit` library.

**Data.** MovieLens 32M from GroupLens: ratings, tags, genres and release years. Treat ratings of 4 or higher as positive interactions. Split by time: train on everything before a cutoff date and validate and test on later interactions, so the model never sees the future. Hold out a set of users entirely for cold-start tests.

## Architecture

- `data/`: download with checksum, cleaning, the time-based splits, and feature tables (user watch histories, item genres, tags and year, and popularity counts computed only from training-period data).
- `eval/`: Recall@K, NDCG@K, MRR, catalogue coverage and popularity bias, with the same harness for every model.
- `baselines/`: most popular, item-to-item co-occurrence, and ALS matrix factorization.
- `retrieval/`: the two-tower model. The user tower pools recent watch history (attention pooling or a small GRU) plus user features. The item tower combines an item ID embedding with genres, tags and year. Train with sampled softmax over in-batch negatives with logQ correction. Export item embeddings to a FAISS index (IVF or HNSW) and report Recall@100 and Recall@500.
- `ranking/`: features for each (user, candidate) pair: retrieval score, item stats, the user's genre affinity and recency. Models: a LightGBM LambdaRank baseline, then a DCN-v2 network. Report NDCG@10 over the retrieved candidates.
- `serving/`: FastAPI endpoints `/recommend?user_id=` and `/recommend/anonymous`, which takes a list of rated movies. Each request runs feature lookup, retrieval, ranking and simple rules (no already-watched movies, a diversity re-rank across genres), and logs the time spent in each stage. Includes the demo HTML page.
- `pipelines/`: one command that rebuilds everything: data, training, index and evaluation.

## Milestones

1. Foundations: repo layout, CI, data download, the time-based splits, and the evaluation harness, with tests proving no test-period data leaks into training.
2. Baselines: most popular, co-occurrence and ALS, with their evaluation numbers.
3. Two-tower retrieval: the model, training loop and logQ correction. Aim to beat ALS on Recall@100, and document why if it doesn't.
4. Approximate search: the FAISS index, how much recall is lost compared with exact search, and retrieval latency.
5. Ranking: the features, the LightGBM baseline and DCN-v2, compared on NDCG@10.
6. Cold start and diversity: recommendations for new users from a few ratings, and for new movies from content features alone. Measure what the diversity re-rank does to the metrics.
7. Serving: the API and demo page, plus a load test reporting p50 and p99 latency end to end and per stage.
8. Final results: every model on the same test set, with training times and model sizes, in `bench/RESULTS.md`. The README explains the design choices.

**Done means.** One command rebuilds everything. Every number in `bench/RESULTS.md` comes from the evaluation harness. The two-stage system beats every baseline on the test set, and the API meets a stated p99 latency target.

**Out of scope.** Real-time online learning, real A/B testing, user accounts.
