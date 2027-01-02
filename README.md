# Shortlist

A two-stage movie recommender on MovieLens 32M, built the way large platforms build theirs: a two-tower retrieval model narrows tens of thousands of movies to a few hundred candidates, then a ranking model picks the top 10. The splits, evaluation, baselines, models and serving are written from scratch. The full spec is in [docs/SPEC.md](docs/SPEC.md); the step-by-step plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Results on MovieLens 32M

Test set: 20,891 users' likes from 2020-11-05 on, with every model fitted on everything before that date.

| model | Recall@10 | Recall@100 | NDCG@10 | fit (s) |
|---|---|---|---|---|
| most popular | 0.0509 | 0.2439 | 0.2734 | 3.2 |
| co-occurrence | 0.0589 | 0.2732 | 0.2923 | 1684.8 |
| ALS | 0.0614 | 0.2821 | 0.2983 | 119.9 |
| two-tower, first version | 0.0247 | 0.1328 | 0.0741 | 3497.2 |
| two-tower, after the fix | 0.0575 | 0.2423 | 0.2822 | 4116.3 |

ALS is still the best model. The two-tower model's first version lost to all three baselines, mostly on new users: 13,536 of the 20,891 test users liked nothing before the cutoff, and the model had never trained on an empty history. The fix trains on each user's first like with an empty history, adds a learned per-movie score bias, and draws each training target from the user's next 10 likes rather than only the next one. Those settings were picked on the validation set, never on test.

After the fix the two-tower model nearly matches the popular list on Recall@100 (0.2423 against 0.2439) and beats it on Recall@10 (0.0575 against 0.0509), with ALS still ahead on both. Split by group on test, returning users get 0.2473 against ALS's 0.2516 (on validation it was ahead, 0.2395 against 0.2269), and new users get 0.2397 against the popular list's 0.2986. So new users are still where it loses, by much less than before. It also spreads its recommendations over far more of the catalogue: 19% of movies appear in someone's top 100, against 5% for ALS. Nothing hands new users a popularity list; whatever they get is the model's own answer.

These come from a local run on an Apple Silicon Mac with 24 GB of RAM. The full tables, with validation scores, machine and exact commands, are in [bench/RESULTS.md](bench/RESULTS.md). Every number below marked synthetic comes from small generated datasets, which check that the pipeline works and don't predict these results.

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

- `shortlist.baselines`: the two simple recommenders every learned model has to beat. `MostPopular` recommends the movies the most training users liked. `ItemCooccurrence` recommends movies that the same people liked alongside the user's recent favourites, using cosine similarity over users, and falls back to popularity for anyone without history. Both skip movies the user already rated. On the synthetic data, co-occurrence gets about four times the Recall@10 of most popular; on MovieLens 32M the gap is much smaller, 0.0589 against 0.0509.

```python
from shortlist.baselines import ItemCooccurrence

model = ItemCooccurrence().fit(splits.train)
print(evaluate(model, splits.train, splits.test, catalogue=movie_ids).table())
```

- `shortlist.baselines.ALS`: matrix factorization for implicit feedback, written from scratch with alternating least squares (Hu, Koren and Volinsky, 2008). Every user and movie gets a learned vector, and a user's score for a movie is their dot product. Each pass solves all users in batches, then all movies, and tests check those solves against the textbook formula, check the training loss never rises, and check it finds two planted taste groups. On the synthetic data it scores about the same Recall@10 as co-occurrence and over three times most popular. On MovieLens 32M it is the best model so far, with a Recall@10 of 0.0614 and a Recall@100 of 0.2821.

- `bench/run_baselines.py`: fits every baseline on the same time split and scores it with the harness, twice: fitted on train and scored on validation, then refitted on train plus validation and scored on test. With `--record` it appends the table to [bench/RESULTS.md](bench/RESULTS.md) with the date, machine and exact command. The file has both synthetic and MovieLens 32M runs, each labelled. The MovieLens ones have to be run locally, because the build machine can't reach GroupLens.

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
python bench/run_baselines.py --data data/raw/ml-32m --models als,two_tower --record "MovieLens 32M, two-tower vs ALS"
```

The MovieLens run took about two hours and peaked near 19 GB of memory; `--tt-max-examples 5000000` trains on fewer examples if that is too much. Every run also prints each model's scores on new and returning users separately.

`bench/tune_two_tower.py` chooses the two-tower settings. It fits five variants on the training period, each adding one change to the last, and scores them on validation only, beside the popular list and ALS. It trains on a sample of 2 million examples so the whole comparison should cost roughly as much as one fit on every example, then prints the command that refits the best variant on everything and scores it on test.

```sh
python bench/tune_two_tower.py --synthetic --late-users 0.3
python bench/tune_two_tower.py --data data/raw/ml-32m --record "Two-tower settings, MovieLens 32M validation"
```

On the synthetic data the two-tower model beats ALS on Recall@100, 0.359 against 0.302 on the test set and 0.330 against 0.255 on validation, and edges out co-occurrence (0.351). It gives up some long-tail share for that. None of that carried over to MovieLens 32M, the comparison that counts: there it scores 0.1328 on Recall@100 against 0.2821 for ALS on the test set, and 0.1371 against 0.2799 on validation.

- `shortlist.retrieval.ann`: the item vectors in a FAISS index, so retrieval doesn't have to score every movie. There are three kinds: exact (`flat`), HNSW graphs and IVF clusters, each with its search-effort setting. Indexes save to disk with their movie ids and settings, and `TwoTowerRecommender.build_index` makes `recommend` search one. `bench/run_ann.py` measures what each setting gives up: the share of exact search's top 100 and top 500 it still finds, Recall@100 and Recall@500 through the harness, build time and size.

```sh
python bench/run_ann.py --synthetic --users 4000 --movies 20000
python bench/run_ann.py --data data/raw/ml-32m --record "Approximate search, MovieLens 32M"
```

On the 87,585 MovieLens movies, HNSW with `ef_search=256` keeps 0.9992 of the exact top 100 and 0.9339 of the top 500. IVF with 32 cells probed keeps 0.9862 and 0.9436 in about half the space (22.35 MB against 44.12 MB). Either way Recall@100 and Recall@500 end up within 0.003 of exact search (0.1328 and 0.4403), so the index isn't what holds the two-tower model back. Lower settings lose far more. IVF did much worse on a 20,000-movie synthetic catalogue, where the same setting keeps only 73% of the top 100 and HNSW keeps 98.7%. The full table is in [bench/RESULTS.md](bench/RESULTS.md).

- `bench/run_latency.py`: how long retrieval takes. It times the user tower on one user, then each search method one query at a time (p50, p95, p99) and in batches of 256, and puts overlap@100 next to every speed so a fast method can't hide what it loses. Indexes are built on every core and searched on one thread, the single-request case.

```sh
python bench/run_latency.py                       # 87,585 generated vectors, MovieLens's catalogue size
python bench/run_latency.py --items 1000000 --queries 1000
```

Exact search is fine at MovieLens's size, about 1.6 ms per query, but at a million items it takes 41 ms. HNSW with `ef_search=256` answers in 0.76 ms there and keeps 97.6% of the exact top 100, and IVF with 32 cells probed answers in 0.45 ms and keeps 97.9%. Encoding the user takes another 0.27 ms. These use generated vectors, clustered so that approximate search behaves about as it does on the MovieLens vectors. `bench/run_ann.py --save-vectors` writes the real ones from a trained model, and `run_latency.py --vectors` times those. The commands for the MovieLens run are in [bench/RESULTS.md](bench/RESULTS.md).

- `shortlist.ranking`: the features the ranking stage scores, one row per (user, candidate) pair. Retrieval gives each user a few hundred candidates with their scores, and every pair gets 18 numbers: how retrieval scored and ranked it; the movie's rating counts, mean rating, popularity, age and number of genres; the user's rating counts, mean rating and days since they last rated and last liked something; how much of the user's liked movies share the candidate's genres, over all their likes and over their last 10; and the gap between the movie's mean rating and the user's. Everything is computed as of a cutoff, and a missing value stays NaN rather than a made-up number. Tests check every feature by hand on a small dataset, check that ratings after the cutoff change nothing, and check labels and candidate lists against the two-tower model's own recommendations.

```sh
python bench/ranking_data.py --synthetic --late-users 0.3
python bench/ranking_data.py --data data/raw/ml-32m --out data/ranking --record "Ranking features, MovieLens 32M"
```

`bench/ranking_data.py` builds the labelled pairs for the validation period: candidates from a two-tower model fitted on the training period, labelled 1 where the user liked the movie during validation. It reports candidate recall, the most any reranking of those candidates could find, and each feature's AUC within a user's candidates. On synthetic data, 200 candidates hold 54% of what users go on to like, and genre affinity tells liked candidates from the rest better than the retrieval score does (0.64 against 0.54). That suits the synthetic data, where every user favours one genre by construction. The MovieLens run is listed in [bench/RESULTS.md](bench/RESULTS.md).

- LambdaRank: `shortlist.ranking.LambdaRankRanker` trains LightGBM's lambdarank objective on those pairs, grouped by user, so the trees learn to put the movies a user will like at the top of that user's candidate list. Users are split by a hash of their id: 80% train, 10% decide when to stop adding trees (early stopping on NDCG@10), 10% are held out. `ndcg_at_k` measures NDCG@10 over each held-out user's candidates, for users with at least one liked candidate. Missing feature values stay NaN and LightGBM learns where they go. Tests check NDCG against sums worked out by hand, that the split puts every user in exactly one part whatever the row order, and, on generated pairs with a known signal, that the ranker beats both the retrieval order and the best single feature, puts the right feature first by gain, and gives the same scores twice from the same seed.

```sh
python bench/train_lambdarank.py --synthetic --late-users 0.3
python bench/ranking_data.py --data data/raw/ml-32m --out data/ranking
python bench/train_lambdarank.py --pairs data/ranking/validation_pairs.parquet --record "LambdaRank, MovieLens 32M"
```

It reports the held-out users' NDCG@10 for retrieval's own order, the single best feature and LambdaRank, and each feature's share of the trees' split gain. No numbers are recorded yet: LightGBM isn't installed on the build machine, so the tests that fit a model run in CI, and the runs above are a local step.

- DCN-v2: `shortlist.ranking.DCNRanker` is the deep ranker, written in PyTorch from the 2021 paper. Three cross layers, each computing `x0 * (W x + b) + x`, build products of the features up to the fourth degree, and an MLP of 128 and 64 units sits on top (the stacked form; the parallel form and low-rank cross layers are options). Features are standardised with the training users' statistics, and each feature with missing values gets a 0/1 column, so "unknown" isn't mistaken for "average". It trains listwise by default: a softmax over each user's candidates, with the loss on the movies the user liked, so like LambdaRank it learns the order within a user's list. It uses the same 80/10/10 split of users as LambdaRank and keeps the epoch with the best NDCG@10 on the early-stopping users. Tests check a cross layer by hand, feature scaling and missing flags, that the network beats the retrieval order and nearly matches the best single feature on generated pairs with a known signal, that the kept weights reproduce the best epoch's NDCG, the same predictions from the same seed, and that two cross layers find an interaction no weighted sum can: on pairs liked when two features share a sign, NDCG@10 is 0.78 with cross layers against 0.47 without.

```sh
python bench/train_dcn.py --pairs data/ranking/validation_pairs.parquet --record "DCN-v2, MovieLens 32M"
```

No ranking numbers are recorded yet. The synthetic dataset turned out to be no test of a ranker: within each user's 200 candidates, every order, retrieval's own included, scores an NDCG@10 of about 0.03, which is what a random order gets. Its users' later likes barely depend on anything the features can see, and with 60 to 300 held-out users the differences between orders are noise. A ranker run on it would report noise as a result, so the real comparison waits for the MovieLens pairs, the same local run as LambdaRank's.

- Ranker comparison on the test period: `bench/compare_rankers.py` trains LambdaRank and DCN-v2 on the validation period's pairs and judges them once on the test period, which nothing earlier has touched. For the test pairs the two-tower model is refitted on train and validation together, as it would be before going live, and features are computed as of the test cutoff. It reports two numbers per order: NDCG@10 over each user's candidates, which judges the ranker alone, and Recall@10 of all the user's test likes, which also counts the likes retrieval never returned and so is what a user would see. The best single feature is chosen on validation, not on test. LambdaRank is left out of the table, with a note, where LightGBM isn't installed. Tests check the end-to-end recall by hand, including likes retrieval missed and users who liked nothing, and run the whole comparison on a small synthetic set.

```sh
python bench/compare_rankers.py --data data/raw/ml-32m --record "Rankers on the test period, MovieLens 32M"
```

It needs the MovieLens data, like the other ranking runs, so it is listed in bench/RESULTS.md to run locally.

- Cold start for new users: `shortlist.eval.cold_start` replays each held-out cold-start user as if they had just signed up. A model gets their first 1, 3, 5 or 10 ratings and is judged on the movies they liked afterwards, the same later likes at every count, so a rise comes from the extra ratings and not an easier target. Every model answers through `recommend_from(ratings, k)` without retraining: popular skips what they rated, co-occurrence sums similarity to their likes, ALS folds them in with the same least-squares solve as one user's half of an ALS iteration, and the two-tower model feeds their likes to the user tower as a history. Tests check each of these against what a training user with the same ratings gets, and the ALS fold-in against the half step itself.

```sh
python bench/run_cold_start.py --data data/raw/ml-32m --record "Cold-start users, MovieLens 32M"
```

On synthetic data (10,000 users, 444 of them cold-start), the two-tower model does best at every count on Recall@100: Recall@100 rises from 0.107 with one rating to 0.197 with ten, against 0.068 for popular at every count. Co-occurrence and ALS land between them. The full table is in bench/RESULTS.md.

- Cold start for new movies: a movie nobody has rated has only its genres, tags and year. The two-tower model now encodes such a movie from that content alone, with the unknown id in place of its own, since its own id embedding was never trained and is just its random starting value (`unrated_movies="content"`, the default; `"id"` keeps the old behaviour, which every two-tower run recorded before this step used). `TowerConfig(id_dropout=...)` hides a share of training targets' ids so the item tower also learns to place movies from content, as it must at serving time. `shortlist.eval.new_movies` makes a set of movies new by removing every rating of them, either a random 10% or, on MovieLens, the ones first rated in the test period, then ranks all new movies for each user who liked one in the test period and compares the models with the random order and a genre-affinity heuristic. Tests check each piece by hand, that dropout only happens in training, and that unrated movies get the unknown id.

```sh
python bench/run_new_movies.py --data data/raw/ml-32m --mode first_rated_in_test --record "New movies, MovieLens 32M"
```

On synthetic data (10,000 users, 192 held-out movies) every content-aware scorer reaches about 0.2 Recall@10 against 0.05 for a random order, and the two-tower variants don't beat the genre heuristic. That is expected there, since the synthetic users' taste is a favourite genre and nothing else, so genre affinity is close to the best possible scorer; id dropout at 0.3 made no clear difference either. MovieLens, where tags and release years carry taste beyond genre, is the real test, and it runs locally like the other MovieLens runs.

## Running the tests

Requires Python 3.12. The tests use a tiny generated archive, so they never touch the network.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

On a Mac, `torch` and `faiss-cpu` each ship their own copy of the OpenMP library, and loading both crashes Python with "OMP: Error #15". Don't set `KMP_DUPLICATE_LIB_OK`, which can give wrong results. Point faiss at torch's copy instead, and again after any reinstall of faiss:

```sh
(cd "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" &&
  ln -sf ../../torch/lib/libomp.dylib faiss/.dylibs/libomp.dylib)
```

## Progress

- [x] 1. Foundations: CI, data download, time-based splits, evaluation harness, leak tests
- [x] 2. Baselines: most popular, co-occurrence, ALS
- [x] 3. Two-tower retrieval with logQ correction
- [x] 4. Approximate search with FAISS
- [x] 5. Ranking: LightGBM LambdaRank and DCN-v2
- [ ] 6. Cold start and diversity
- [ ] 7. Serving: API, demo page, load test
- [ ] 8. Final results and one-command rebuild
