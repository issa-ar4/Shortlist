# Results

Every number here was printed by a script in `bench/`. Newest runs go at the bottom.

## Synthetic data, 2,000 users and 1,000 movies

- Date: 2026-12-22 01:42 UTC
- Machine: os Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/run_baselines.py --synthetic --users 2000 --movies 1000 --record 'Synthetic data, 2,000 users and 1,000 movies'`
- Data: 2,000 users, 1,000 movies, 1,000 rated_movies, 66,382 ratings, 29,728 positives, 40 tags
- Splits: 50,420 train, 6,304 val, 6,325 test, 3,333 cold_start, 100 cold_users
- Cutoffs: validation from 2016-07-31, test from 2017-04-18
- Settings: seed 0, ALS 64 factors x 15 iterations, co-occurrence 100 neighbours

Test set, models refitted on train + validation:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0096 | 0.1347 | 0.0045 | 0.0326 | 0.0046 | 0.1150 | 0.0000 | 0.0 | 0.1 |
| cooccurrence | 0.0358 | 0.3513 | 0.0186 | 0.0900 | 0.0191 | 0.9910 | 0.8625 | 0.1 | 0.8 |
| als | 0.0330 | 0.3020 | 0.0186 | 0.0785 | 0.0203 | 0.9800 | 0.6017 | 4.4 | 0.2 |

Validation set, models fitted on train:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0150 | 0.1526 | 0.0084 | 0.0391 | 0.0085 | 0.1140 | 0.0000 | 0.0 | 0.1 |
| cooccurrence | 0.0353 | 0.3355 | 0.0195 | 0.0871 | 0.0203 | 0.9910 | 0.8673 | 0.1 | 0.8 |
| als | 0.0387 | 0.2550 | 0.0239 | 0.0733 | 0.0280 | 0.9820 | 0.5916 | 4.5 | 0.2 |

## MovieLens 32M baselines

Not run yet. The build machine can't download from GroupLens, so this run has to happen on a local machine (about 1 GB of disk for the archive and a few GB of RAM):

```sh
python -m shortlist.data.download --out data/raw
python bench/run_baselines.py --data data/raw/ml-32m --record "MovieLens 32M baselines"
python bench/run_baselines.py --data data/raw/ml-32m --models als,two_tower --record "MovieLens 32M, two-tower vs ALS"
python bench/run_ann.py --data data/raw/ml-32m --record "Approximate search, MovieLens 32M"
```

The two-tower run keeps at most 200 examples per user by default; if memory runs short, add `--tt-max-examples 5000000`.

The second command appends a section like the one above, and this note can then be deleted.
## Two-tower vs the baselines, synthetic data, 2,000 users and 1,000 movies

- Date: 2026-12-25 01:43 UTC
- Machine: os Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/run_baselines.py --synthetic --users 2000 --movies 1000 --models popular,cooccurrence,als,two_tower --record 'Two-tower vs the baselines, synthetic data, 2,000 users and 1,000 movies'`
- Data: 2,000 users, 1,000 movies, 1,000 rated_movies, 66,382 ratings, 29,728 positives, 40 tags
- Splits: 50,420 train, 6,304 val, 6,325 test, 3,333 cold_start, 100 cold_users
- Cutoffs: validation from 2016-07-31, test from 2017-04-18
- Settings: seed 0, ALS 64 factors x 15 iterations, co-occurrence 100 neighbours, two-tower 64 dims x 5 epochs, batch 512, lr 0.001, at most 200 examples per user

Test set, models refitted on train + validation:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0096 | 0.1347 | 0.0045 | 0.0326 | 0.0046 | 0.1150 | 0.0000 | 0.0 | 0.1 |
| cooccurrence | 0.0358 | 0.3513 | 0.0186 | 0.0900 | 0.0191 | 0.9910 | 0.8625 | 0.1 | 0.9 |
| als | 0.0330 | 0.3020 | 0.0186 | 0.0785 | 0.0203 | 0.9800 | 0.6017 | 5.6 | 0.3 |
| two_tower | 0.0399 | 0.3590 | 0.0224 | 0.0933 | 0.0230 | 0.9610 | 0.4585 | 5.9 | 0.2 |

Validation set, models fitted on train:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0150 | 0.1526 | 0.0084 | 0.0391 | 0.0085 | 0.1140 | 0.0000 | 0.0 | 0.1 |
| cooccurrence | 0.0353 | 0.3355 | 0.0195 | 0.0871 | 0.0203 | 0.9910 | 0.8673 | 0.1 | 1.0 |
| als | 0.0387 | 0.2550 | 0.0239 | 0.0733 | 0.0280 | 0.9820 | 0.5916 | 4.7 | 0.2 |
| two_tower | 0.0313 | 0.3298 | 0.0190 | 0.0856 | 0.0224 | 0.9450 | 0.3785 | 5.2 | 0.2 |

## Approximate search, synthetic data, 4,000 users and 20,000 movies

- Date: 2026-12-26 01:41 UTC
- Machine: os Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/run_ann.py --synthetic --users 4000 --movies 20000 --record 'Approximate search, synthetic data, 4,000 users and 20,000 movies'`
- Data: 4,000 users, 20,000 movies, 19,909 rated_movies, 139,471 ratings, 63,086 positives, 40 tags
- Index: 20,000 movie vectors of 64 numbers; 2,784 test users as queries
- Model: two-tower, 5 epochs, fitted on train + validation, seed 0

| index | overlap@100 | overlap@500 | recall@100 | recall@500 | build (s) | size (MB) |
|---|---|---|---|---|---|---|
| flat (exact) | 1.0000 | 1.0000 | 0.0167 | 0.0899 | 0.00 | 4.88 |
| hnsw m=32 ef_search=16 | 0.4999 | 0.3107 | 0.0188 | 0.0587 | 0.62 | 10.07 |
| hnsw m=32 ef_search=64 | 0.8278 | 0.6284 | 0.0182 | 0.0888 | 0.64 | 10.07 |
| hnsw m=32 ef_search=256 | 0.9870 | 0.9344 | 0.0174 | 0.0924 | 0.62 | 10.07 |
| ivf nlist=auto nprobe=1 | 0.0700 | 0.0363 | 0.0074 | 0.0074 | 0.22 | 5.16 |
| ivf nlist=auto nprobe=8 | 0.3589 | 0.2330 | 0.0211 | 0.0548 | 0.17 | 5.16 |
| ivf nlist=auto nprobe=32 | 0.7278 | 0.5935 | 0.0187 | 0.0930 | 0.16 | 5.16 |

