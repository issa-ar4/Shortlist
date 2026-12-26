# Shortlist

A two-stage movie recommender on MovieLens 32M, built the way large platforms build theirs: a two-tower retrieval model narrows tens of thousands of movies to a few hundred candidates, then a ranking model picks the top 10. The splits, evaluation, baselines, models and serving are written from scratch. The full spec is in [docs/SPEC.md](docs/SPEC.md); the step-by-step plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## What works today

- `shortlist.data.download`: downloads MovieLens 32M, checks its MD5 against the `.md5` file GroupLens publishes next to it (or a hash you pass with `--md5`), and unzips it safely. A rerun with a good archive on disk skips the download.

```sh
python -m shortlist.data.download --out data/raw
```

- `shortlist.data.load`: reads `ratings.csv`, `movies.csv` and `tags.csv` with polars into typed tables with UTC timestamps, pulls the release year out of each title, splits genres into lists, and cleans the data: repeated ratings keep the latest one, ratings off the half-star scale and ratings for unknown movies are dropped, and tags are trimmed and lower-cased. Ratings of 4 or more count as positive interactions.
- `shortlist.data.synthetic`: writes a small dataset in MovieLens's exact file format, with a few bad rows planted on purpose and users who prefer one genre, for tests and quick local runs.

```sh
python -m shortlist.data.synthetic --out data/synthetic
```

- `shortlist.data.splits`: splits ratings by time into train, validation and test, so models only ever learn from the past, and first sets aside a random share of users (5% by default) whose ratings stay out of all three for cold-start tests. Cutoffs can be dates you choose or picked from quantiles (80/10/10 by default). Every split is checked for leaks when it's made, and can be saved to and loaded from Parquet.

```python
from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time

ratings = load_movielens("data/synthetic").ratings
val_start, test_start = cutoffs_at_quantiles(ratings)
splits = split_by_time(ratings, SplitConfig(val_start, test_start))
splits.save("data/splits")
```

- `shortlist.data.features`: the feature tables every later model reads. Per user: the most recent movies they liked (up to 50, oldest first) with their times, plus rating counts and mean. Per movie: release year, genres, its most used tags, rating counts, mean rating and popularity. Anything learned from users' behaviour comes only from ratings and tags before the validation cutoff and never from cold-start users; a movie nobody has rated yet still gets its year, genres and zero counts. Tests check the tables by hand on a small example and show that adding any amount of future data changes nothing.

```python
from shortlist.data.features import features_from_splits

ml = load_movielens("data/synthetic")
features = features_from_splits(splits, ml.movies, ml.tags)
features.save("data/features")
```

- `shortlist.eval`: the evaluation harness every model will be scored with. It reports Recall@K, NDCG@K and MRR against each user's positive ratings in the evaluation window, plus two checks on what gets recommended overall: catalogue coverage and popularity bias (how popular the recommended movies are, and how many come from outside the most popular 20%). Popularity is measured on training data only. Each metric is tested against values worked out by hand.

```python
from shortlist.eval.harness import evaluate

report = evaluate(model, splits.train, splits.test, catalogue=movie_ids, ks=(10, 100))
print(report.table())
```

A model is any object with `recommend(user_ids, k)` that returns a ranked list of movie IDs per user.

- `shortlist.baselines`: the two simple recommenders every learned model has to beat. `MostPopular` recommends the movies the most training users liked. `ItemCooccurrence` recommends movies that the same people liked alongside the user's recent favourites, using cosine similarity over users, and falls back to popularity for anyone without history. Both skip movies the user already rated. On the synthetic data, co-occurrence gets about four times the Recall@10 of most popular.

```python
from shortlist.baselines import ItemCooccurrence

model = ItemCooccurrence().fit(splits.train)
print(evaluate(model, splits.train, splits.test, catalogue=movie_ids).table())
```

- `shortlist.baselines.ALS`: matrix factorization for implicit feedback, written from scratch with alternating least squares (Hu, Koren and Volinsky, 2008). Every user and movie gets a learned vector, and a user's score for a movie is their dot product. Each pass solves all users in batches, then all movies, and tests check those solves against the textbook formula, check the training loss never rises, and check it finds two planted taste groups. On the synthetic data it scores about the same Recall@10 as co-occurrence and four times most popular.

- `bench/run_baselines.py`: fits every baseline on the same time split and scores it with the harness, twice: fitted on train and scored on validation, then refitted on train plus validation and scored on test. With `--record` it appends the table to [bench/RESULTS.md](bench/RESULTS.md) with the date, machine and exact command. The synthetic numbers there come from a real run; the MovieLens 32M numbers need a local run, because the build machine can't reach GroupLens.

```sh
python bench/run_baselines.py --synthetic --record "Synthetic baselines"
python bench/run_baselines.py --data data/raw/ml-32m --record "MovieLens 32M baselines"
```

- `shortlist.retrieval`: the two-tower model. The item tower turns a movie's ID, genres, tags and release year into a 64-number vector. The user tower turns the user's last 50 liked movies into one vector with attention pooling, adds how many movies they've rated and liked and their average rating, and maps that into the same space. A score is the cosine similarity of the two vectors, so every movie's vector can be computed ahead of time and searched quickly. Both towers share one movie ID embedding. Tests check padding gets no attention, a user with no history still gets a vector, the order of the history matters, and every weight receives a gradient.

```python
from shortlist.retrieval import ItemInputs, TwoTower, UserInputs, Vocab

vocab = Vocab.from_tables(features)
model = TwoTower(vocab)
users = UserInputs.from_table(features.users, vocab, history_len=50)
scores = model(users, ItemInputs.from_table(features.items, vocab))  # [users, movies]
```

- `shortlist.retrieval.train`: the training loop. Each batch scores every user against every target movie in the batch, so the other users' targets serve as negatives at no extra cost. Because popular movies turn up as negatives far more often, every score is corrected by the log of how often that movie is a target (logQ correction), and a movie that is the target of two users in one batch isn't counted as a negative for either. Tests check the loss against a hand calculation, that the model learns planted taste groups, and that without the correction a movie 40% of users pick next is ranked below niche ones, while with it the model ranks it first.

```python
from shortlist.retrieval import TrainConfig, TrainingData, train

result = train(model, TrainingData(users, targets, items), TrainConfig(epochs=5))
```

- `shortlist.retrieval.pipeline`: training data and the model as a recommender. Every like becomes one example: the user as they were just before it (their earlier likes, how many movies they had rated and liked, their average rating up to then) paired with the movie they liked next. Nothing in an example comes from after it, which a test checks against every user's likes in order. Each user keeps at most their 200 most recent examples, so heavy raters don't drown out everyone else. `TwoTowerRecommender` has the same `fit` and `recommend` as the baselines, so the same harness scores it, and it never recommends a movie the user already rated.

```sh
python bench/run_baselines.py --synthetic --models popular,cooccurrence,als,two_tower
```

On the synthetic data the two-tower model beats ALS on Recall@100, 0.359 against 0.302 on the test set and 0.330 against 0.255 on validation, and edges out co-occurrence (0.351). It gives up some long-tail share for that. The full tables are in [bench/RESULTS.md](bench/RESULTS.md). The MovieLens 32M comparison is the run that counts and still has to be done on a local machine (see that file); milestones 2 and 3 get ticked once those numbers are in.

- `shortlist.retrieval.ann`: the item vectors in a FAISS index, so retrieval doesn't have to score every movie. There are three kinds: exact (`flat`), HNSW graphs and IVF clusters, each with its search-effort setting. Indexes save to disk with their movie ids and settings, and `TwoTowerRecommender.build_index` makes `recommend` search one. `bench/run_ann.py` measures what each setting gives up: the share of exact search's top 100 and top 500 it still finds, Recall@100 and Recall@500 through the harness, build time and size.

```sh
python bench/run_ann.py --synthetic --users 4000 --movies 20000
```

On a 20,000-movie synthetic catalogue, HNSW with `ef_search=256` keeps 98.7% of the exact top 100 and 93.4% of the top 500. IVF needs to probe 32 cells to keep 73% of the top 100. Lower settings lose far more. The full table is in [bench/RESULTS.md](bench/RESULTS.md).

The ranking model is not written yet.

## Running the tests

Requires Python 3.12. The tests use a tiny generated archive, so they never touch the network.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

## Progress

- [x] 1. Foundations: CI, data download, time-based splits, evaluation harness, leak tests
- [ ] 2. Baselines: most popular, co-occurrence, ALS
- [ ] 3. Two-tower retrieval with logQ correction
- [ ] 4. Approximate search with FAISS
- [ ] 5. Ranking: LightGBM LambdaRank and DCN-v2
- [ ] 6. Cold start and diversity
- [ ] 7. Serving: API, demo page, load test
- [ ] 8. Final results and one-command rebuild
