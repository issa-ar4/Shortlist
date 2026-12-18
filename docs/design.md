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

## Evaluation (`eval/`)

- **One harness for every model.** Baselines, the two-tower model and the ranker will all be scored by `evaluate`, so their numbers are comparable. A model only has to implement `recommend(user_ids, k)`.
- **What counts as a hit.** A movie the user rated 4 or more in the evaluation window. Users with no such rating there are left out, since every metric would be undefined for them. Relevance is binary; a 5-star and a 4-star rating count the same.
- **Recall@K** divides by all of the user's relevant movies, not by `min(K, relevant)`. A heavy user can't reach 1.0 at K=10, which is the honest answer to the question retrieval will ask: how much of what the user wanted makes it into the candidate set.
- **NDCG@K** gives a hit at rank `r` a weight of `1/log2(r+1)` and divides by the best score possible at that K, so a perfect list scores 1 whatever the number of relevant movies. **MRR** is the average of `1/rank` of the first hit in the top K, or 0 if there's none.
- **Coverage and popularity bias.** A model that shows everyone the same blockbusters can still post decent recall. Three numbers catch that: coverage (the share of the catalogue that appears in anyone's top K), average recommendation popularity (the mean share of training users who liked each recommended movie), and long-tail share (the share of recommended slots filled by movies outside the most popular 20%).
- **No peeking.** Popularity comes from the training split only. The harness also refuses lists with a repeated movie, which would count one hit twice, and lists longer than asked for.
