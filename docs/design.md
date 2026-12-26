# Shortlist design notes

Plain-language reasons for the main decisions. Each entry is updated in the same commit as the change it explains.

## Getting the data (`data/download.py`)

**Verify before trusting.** MovieLens 32M is a few hundred megabytes. A cut-off download can still unzip partway and produce a quietly smaller dataset, which would skew every number downstream. So the archive streams to a `.part` file while its MD5 is computed, and it is only renamed into place once the hash matches. A mismatch deletes the partial file and stops.

**Where the expected hash comes from.** GroupLens serves an `.md5` file beside each archive, so by default the script reads it from there. A hash passed with `--md5` overrides that, for pinning a known-good value. MD5 is fine here: the goal is catching corruption, not defending against a forged file.

**Idempotent reruns.** If the archive is already on disk and its hash matches, nothing is downloaded. The one-command rebuild planned for the last milestone can then call this step every time at no cost.

**Safe unzip.** Each archive entry is checked to stay inside the output folder before it is written, so a malformed archive can't write elsewhere on disk.

**Tests stay offline.** The tests build a tiny MovieLens-shaped zip and serve it over a `file://` URL, which exercises the same streaming and hashing code without a network or the real 32M download.

## Loading and cleaning (`data/load.py`)

**polars, with an explicit schema.** MovieLens 32M has 32 million ratings. polars reads the CSV in parallel and keeps it in compact columns, and fixing the types up front (32-bit ids, 32-bit ratings) roughly halves memory against the defaults. Timestamps become UTC datetimes right away, because the time-based splits in the next step compare them against a cutoff date and a timezone mix-up there would leak future data.

**Every dropped row is counted.** Cleaning returns how many rows each rule removed. On the real data these counts should be tiny or zero; a large number is a sign the file or the parsing is wrong, and it's better to see it at load time than as a strange metric later.

**Repeated ratings keep the latest.** If someone rated a movie twice, the later rating is their current opinion. Ties on time keep the row that comes last in the file, so the result does not depend on sort stability.

**Positive means a rating of 4 or more.** The spec treats these as the interactions to predict. The threshold is a parameter, because "liked" is a modelling choice worth revisiting, but every model uses the same default so their numbers compare.

**Year from the title.** MovieLens has no year column; it is written in brackets at the end of the title, with a few titles missing it and TV series given as a range. The year is pulled out into its own nullable column, used later as an item feature, and the title is stored without it.

## Synthetic data (`data/synthetic.py`)

The build machine can't download from GroupLens, and tests should never need the network anyway. The generator writes the same three CSV files with the same columns and quirks (pipe-separated genres, "(no genres listed)", titles without a year), plants known bad rows so tests can check cleaning removes exactly those, and gives each user a favourite genre they rate highly. That signal matters later: a baseline or model that does no better than random on synthetic data has a bug. It is seeded and deterministic, so the same seed always writes byte-identical files.

## Splits (`data/splits.py`)

The split is by time, not at random. A random split puts ratings from 2023 in training and ratings from 2019 in test, so a model can learn tastes and popularity it could not have known at the time, and every metric comes out higher than it would in use. Here train is everything before `val_start`, validation is `[val_start, test_start)` and test is `[test_start, test_end)`. The windows are half-open, so a rating exactly on a cutoff belongs to the later set.

Cold-start users are chosen before the time cut, and all their ratings go into a separate `cold_start` table. A model trained on `train` has then never seen them at all, which is the situation for a real new user. The choice depends only on the set of user ids and the seed, so reordering or duplicating rows doesn't change who is picked.

Users who start rating after `val_start` are left in validation and test even though train has nothing on them, and so are movies released after the cutoff. Both happen in real use. The evaluation harness decides how to score them; dropping them here would hide the problem.

`split_by_time` calls `Splits.validate` before returning. It checks every rating against its window, checks that no cold-start user shows up in train, validation or test, and checks that no rating sits in two sets. The tests plant each kind of leak on purpose and make sure it is caught, and check that the four sets together hold exactly the input.

Splits keep every column, including the star rating, so the positive threshold is applied afterwards and cold-start tests can still use a new user's low ratings.

## Feature tables (`data/features.py`)

- **One place for features.** The two-tower model, the ranker and the server all read user and movie features from these two tables, so proving the tables are free of leaks covers every model that uses them.
- **Behaviour versus catalogue.** Anything learned from what users did (histories, counts, mean ratings, popularity, tags) uses only rows timestamped before the cutoff, which for training is the start of validation. Facts that come with the catalogue (year, genres) are known on day one and are used for every movie, so a movie released after the cutoff still has content features and zero counts, which is what cold-start recommendations for new movies will rely on.
- **Cold-start users leave no trace.** Their ratings never reach the training split, and their tags are dropped too, as are tags from anyone with no training ratings. Otherwise a held-out user's opinions would reach the model through a movie's tags.
- **Watch history.** The movies a user rated 4 or more, oldest first, cut to the most recent 50. Ties on time are ordered by movie id so the table is the same on every run. The times are kept beside the ids for recency features later.
- **Tags.** User-written tags are noisy, so only tags used by at least two different users enter the vocabulary, and each movie keeps its 10 most used. Popularity is the share of training users who rated the movie positively, the same measure the evaluation harness uses, and a test checks the two agree.
- **Leak tests.** `build_features` takes ratings and tags from any period and cuts them itself, then `check_no_leak` refuses tables with a time at or after the cutoff. The tests add future ratings, future tags and brand-new future users and require the tables to come out identical, check that features from the training split equal features from all ratings cut at the same time, and check that excluding a user removes their ratings and tags from every count.

## Evaluation (`eval/`)

- **One harness for every model.** Baselines, the two-tower model and the ranker will all be scored by `evaluate`, so their numbers are comparable. A model only has to implement `recommend(user_ids, k)`.
- **What counts as a hit.** A movie the user rated 4 or more in the evaluation window. Users with no such rating there are left out, since every metric would be undefined for them. Relevance is binary; a 5-star and a 4-star rating count the same.
- **Recall@K** divides by all of the user's relevant movies, not by `min(K, relevant)`. A heavy user can't reach 1.0 at K=10, which is the honest answer to the question retrieval will ask: how much of what the user wanted makes it into the candidate set.
- **NDCG@K** gives a hit at rank `r` a weight of `1/log2(r+1)` and divides by the best score possible at that K, so a perfect list scores 1 whatever the number of relevant movies. **MRR** is the average of `1/rank` of the first hit in the top K, or 0 if there's none.
- **Coverage and popularity bias.** A model that shows everyone the same blockbusters can still post decent recall. Three numbers catch that: coverage (the share of the catalogue that appears in anyone's top K), average recommendation popularity (the mean share of training users who liked each recommended movie), and long-tail share (the share of recommended slots filled by movies outside the most popular 20%).
- **No peeking.** Popularity comes from the training split only. The harness also refuses lists with a repeated movie, which would count one hit twice, and lists longer than asked for.

## Baselines (`baselines/`)

- **Most popular.** Movies ranked by how many training users rated them 4 or more, ties to the lower ID. It is the floor for every model and the fallback for users with no history. A movie the user already rated in training, at any score, is never recommended to them: they've seen it, so the slot is wasted.
- **Co-occurrence.** Two movies are similar when the same users liked both. Similarity is cosine over users, `both / sqrt(liked_i * liked_j)`; raw counts would make every movie's nearest neighbour a blockbuster. Each of a user's 50 most recent liked movies votes for its 100 most similar movies with that similarity, and the highest totals win. Slots that co-occurrence can't fill go to the most popular unseen movies.
- **Scale.** The movie-by-movie matrix for MovieLens 32M has about 87,000 squared entries, far too many to hold. It is computed a block of columns at a time as a sparse-times-dense product in PyTorch, and only each movie's top neighbours are kept, so memory grows with movies times neighbours. A test checks that the block size doesn't change the result. `min_likes` can leave very rarely liked movies out of the table, since their similarities rest on one or two people.
- **Repeatable.** Every ranking uses a stable sort, so ties always go to the lower movie ID and two runs give identical lists.
- **Tests.** Similarities and recommendations are worked out by hand on six users. On the synthetic data, where each user favours one genre, co-occurrence has to more than double most popular's Recall@10 through the real harness; in practice it is about four times higher, with far wider catalogue coverage. The real MovieLens numbers are recorded at step 8.

## ALS (`baselines/als.py`)

- **The model.** Implicit-feedback matrix factorization (Hu, Koren and Volinsky, 2008). Each user and movie gets a vector of `factors` numbers. The target for every (user, movie) pair is 1 if the user rated the movie 4 or more and 0 otherwise, and liked pairs are weighted `1 + alpha` against 1 for the rest. The loss is that weighted squared error over all pairs plus `regularization` times the squared length of every vector.
- **Why every pair counts.** With only the liked pairs, the best answer is to score everything 1. Counting the unrated pairs as weak zeros is what makes the model rank movies at all.
- **Alternating least squares.** With movie vectors fixed, each user's best vector is one k-by-k linear solve, and the other way round. A full iteration solves all users, then all movies, and neither half step can raise the loss; a test checks it falls on every iteration.
- **Keeping it affordable.** Nearly all pairs are unrated, but they contribute the same matrix `Y^T Y` to every user's system, computed once per half step. Only a user's liked movies add on top, so an iteration costs time proportional to the number of liked pairs times `factors` squared, not users times movies. The loss uses the same trick: the sum of every squared score comes from the two small Gram matrices, with the liked pairs corrected on top. Tests check both against the brute-force versions on a small example.
- **Batched solves.** Users (and then movies) are sorted by how many movies they liked and solved in batches as one batched `torch.linalg.solve`, padding each batch to its longest row. Sorting keeps the padding small. A test checks the batch size doesn't change the result.
- **Recommending.** Scores are the dot product of the user's vector with every movie's; already-rated movies are skipped and ties go to the lower ID. Users not seen in training get the most popular movies. The defaults (64 factors, alpha 10, regularization 0.05, 15 iterations) are starting points. The runner reports validation scores so they can be tuned without touching the test set.

## Baseline runner (`eval/runner.py`, `bench/run_baselines.py`)

- **Two passes.** Models are fitted on train and scored on validation, then refitted on train plus validation and scored on test. Validation is for choosing settings. Test is scored once with the final fit, and refitting first means the model has seen everything before the test window, as it would in production; a model fitted on train alone would miss a whole stretch of recent history.
- **Same split, same harness.** Every model gets the same cutoffs, the same catalogue and `evaluate`, and the popularity checks use the data that model was fitted on. Fit time and scoring time are measured separately, since serving cost and training cost matter for different reasons.
- **Recording.** `--record` appends a section to `bench/RESULTS.md` with the date, machine, exact command, data and split sizes, and the tables, all written by the script itself. Nothing is copied in by hand, so the file can't drift from what was actually run.
- **Synthetic first.** The build machine can't reach GroupLens, so the recorded numbers so far come from synthetic data, labelled as such. They check the pipeline end to end and that history-based models beat popularity; they say nothing about MovieLens itself.

## Two-tower model (`retrieval/`)

- **Why two towers.** A user's score for a movie is a dot product of a user vector and a movie vector that are computed separately. Movie vectors can be worked out once and put in a nearest-neighbour index, so finding a user's top few hundred out of tens of thousands of movies is one vector lookup, not a model run per movie. The cost is that the model can't look at a user and a movie together; that's the ranker's job in stage two.
- **Item tower.** The movie's ID embedding, the mean of its genre embeddings, the mean of its tag embeddings, and an embedding of its release year in five-year buckets, concatenated and passed through a two-layer MLP. The content features give a movie with few ratings something to go on besides its ID.
- **User tower and attention pooling.** The last 50 liked movies, newest last, are looked up in the movie ID embedding. Each gets a recency embedding for how many likes ago it was, and two learned queries attend over them, so one head can track a long-standing taste and another what the user liked lately. A learned "no history" slot is always in the softmax: a user with nothing liked yet gets that slot's vector instead of a softmax over nothing, and the model can learn how much to lean on it for users with short histories. The pooled vector plus log counts of ratings and likes and the centred mean rating goes through an MLP. A small GRU was the other option the spec allows; attention is cheaper on CPU, runs in parallel over the history and its weights can be inspected.
- **One shared movie embedding.** A movie the user liked and the same movie as a candidate start from the same vector, so every like trains it from both sides. Ratings are sparse enough that this matters.
- **Padding is index 0 everywhere.** Movies, genres, tags and year buckets all number from 1, and row 0 of every embedding is zero and gets no gradient. Histories are right-aligned so the newest movie is always the last column, which keeps the recency embedding meaning the same thing for every user. Tests check padding gets exactly zero attention and that the padding row is never trained.
- **Normalised outputs and a temperature.** Both towers end in an L2 normalisation, so a score is a cosine similarity, and it is divided by a temperature (0.05) before the softmax. Without normalisation, popular movies can win by growing long vectors rather than pointing the right way; the temperature lets the softmax be sharp despite cosines lying in [-1, 1].

## Training the two towers (`retrieval/train.py`)

- **In-batch negatives.** A full softmax would score every example against all 87,000 movies per step. Instead each batch scores every user against every target movie in the batch: a user's own target is the positive and the others are negatives. The movie vectors are already computed for the positives, so the negatives cost one `[batch, batch]` matrix multiply.
- **Why they need correcting.** In-batch negatives are not drawn uniformly. A movie is in the batch as often as it is somebody's target, so popular movies are used as negatives far more than rare ones, and the model learns to push them down more than the full softmax would. The logQ correction (Yi et al., RecSys 2019) subtracts log q from each movie's logit, where q is how likely that movie is to be in a batch; that makes the sampled softmax an unbiased estimate of the full one. A test plants one movie that 40% of users pick next: without the correction the model ranks it about third, behind niche movies, and with it first.
- **Where q comes from.** By default from counting how often each movie is a target in the training data, which is exact for a fixed dataset. The paper's streaming estimator is there too: it tracks the average number of steps between sightings of each movie and needs no counting pass, which suits data that keeps arriving. It measures the chance a movie appears in a batch at all, so once batches are large enough that most movies appear in most of them, its estimates bunch up near 1 and correct less; with a catalogue the size of MovieLens's and batches of a few hundred, that only affects the very head. Counts stay the default.
- **Accidental hits.** If two users in a batch have the same target, that movie would be a negative for each of them while also being their positive. Those entries are masked out of the softmax.
- **Repeatable runs.** Shuffling uses a generator seeded from the config and models are initialised from their own seed, so the same config gives the same losses, which a test checks. Gradients are clipped at norm 5 so an unlucky batch can't throw the embeddings off early on.

## Training examples and the comparison with ALS (`retrieval/pipeline.py`)

- **One example per like, looking only backwards.** Ratings are sorted by user and time. For each like, the example's user side is built from that user's earlier rows alone: the likes before it (most recent last, up to 50), and the number of ratings, number of likes and mean rating so far, all computed with running sums in Polars. The target is the movie liked next. This is the same question evaluation asks (given everything up to now, what will they like next?), so training and evaluation agree, and a user's later taste can't leak into an earlier example. A test walks every user's likes in order and checks each example's history and target against them.
- **The first like has no example by default.** With an empty history the only signal is the three counts, which teaches the model little beyond popularity. `min_history=0` keeps them.
- **Capping heavy raters.** MovieLens has users with thousands of likes. Keeping every example would let a few hundred of them set the gradients and would need tens of gigabytes for the history tensors on 32M ratings. Each user keeps their most recent 200 examples, and `max_examples` can sample the total down further with a fixed seed. Recent examples are kept because they are closest to the evaluation period.
- **Same interface as the baselines.** `TwoTowerRecommender.fit(ratings)` builds the feature tables from exactly the ratings it is given, with the cutoff just after the last one, so the runner's refit on train plus validation works the same as for ALS. `recommend` encodes each user from their full history in those ratings, scores every movie with one matrix product, and skips movies the user already rated. A user it has never seen is encoded from an empty history rather than handed off to a popularity list, so cold-start numbers measure the model itself.
- **The comparison.** The runner scores the two-tower model next to the baselines with the same splits and harness, on validation (fitted on train) and test (refitted on train plus validation). On the synthetic data it reaches Recall@100 of 0.359 on test against ALS's 0.302, and 0.330 against 0.255 on validation. Recall@10 is mixed (higher on test, lower on validation) and its long-tail share is lower than ALS's: it leans more on popular movies, which logQ correction limits but doesn't remove. Synthetic data has planted genre structure that content features pick up easily, so these numbers show the pipeline works end to end; whether the model beats ALS on real data is what the MovieLens run will show.

## Approximate search (`retrieval/ann.py`)

- **Why an index.** Scoring a user against every movie is one matrix product, which is fine at MovieLens's 87,000 movies but grows linearly with the catalogue. An approximate index looks at a small part of it. Both towers output unit vectors, so the dot product is the cosine similarity, and every index searches by inner product.
- **The two kinds.** HNSW builds a layered graph in which each vector links to `m` neighbours (32 here). A search walks it greedily from the top layer down, keeping the best `ef_search` candidates; more candidates find more of the true neighbours and cost more time. IVF clusters the vectors into `nlist` cells with k-means (about 4 times the square root of the catalogue size by default) and scans only the `nprobe` cells whose centres are closest to the query. HNSW takes about twice the memory of the raw vectors for its links. IVF adds almost nothing but needs training and loses more when a user's best movies sit in many cells.
- **Measuring the loss.** The direct measure is overlap@K: the share of exact search's top K movies that the index also returns, averaged over the test users' query vectors. It doesn't depend on whether the model is any good, so it isolates what the index gives up. Recall@100 and Recall@500 through the evaluation harness show what that costs end to end. On synthetic data recall is small and noisy enough that an index sometimes scores a little above exact search, by losing exact-top movies that happened to be misses. Overlap is the number to tune by; recall confirms the loss matters where overlap says it does.
- **Searching for k when movies get skipped.** `recommend` drops movies the user has already rated, so it asks the index for k plus the largest history in the batch, then filters. With HNSW this means `ef_search` has to be at least that large to fill the list well: the 16 and 64 settings lose most at K=500 for this reason.
- **What the synthetic numbers show.** On 20,000 movies and 2,784 test users, `hnsw ef_search=256` keeps 98.7% of the exact top 100 and 93.4% of the top 500. `ivf nprobe=32` keeps 72.8% and 59.4%, so on this data HNSW is the better choice at equal effort. Whether that holds on MovieLens is for the local run. How long each search takes is measured by the latency benchmark in the next step.
- **Saving.** An index saves as a `.faiss` file plus a `.json` file with the movie ids in row order and the settings. On load the search-time settings (`ef_search`, `nprobe`) are set again, since FAISS doesn't keep all of them in the file.
