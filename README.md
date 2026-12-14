# Shortlist

A two-stage movie recommender on MovieLens 32M, built the way large platforms build theirs: a two-tower retrieval model narrows tens of thousands of movies to a few hundred candidates, then a ranking model picks the top 10. The splits, evaluation, baselines, models and serving are written from scratch. The full spec is in [docs/SPEC.md](docs/SPEC.md); the step-by-step plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## What works today

- `shortlist.data.download`: downloads MovieLens 32M, checks its MD5 against the `.md5` file GroupLens publishes next to it (or a hash you pass with `--md5`), and unzips it safely. A rerun with a good archive on disk skips the download.

```sh
python -m shortlist.data.download --out data/raw
```

Splits, evaluation, baselines and models are not written yet.

## Running the tests

Requires Python 3.12. The tests use a tiny generated archive, so they never touch the network.

```sh
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

## Progress

- [ ] 1. Foundations: CI, data download, time-based splits, evaluation harness, leak tests
- [ ] 2. Baselines: most popular, co-occurrence, ALS
- [ ] 3. Two-tower retrieval with logQ correction
- [ ] 4. Approximate search with FAISS
- [ ] 5. Ranking: LightGBM LambdaRank and DCN-v2
- [ ] 6. Cold start and diversity
- [ ] 7. Serving: API, demo page, load test
- [ ] 8. Final results and one-command rebuild
