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

## MovieLens 32M baselines

- Date: 2026-12-26 10:02 UTC
- Machine: os macOS-26.5.2-arm64-arm-64bit; cpu arm, 8 threads; ram 24 GiB; python 3.12.1; torch 2.16.0; polars 2.2.0
- Command: `python bench/run_baselines.py --data data/raw/ml-32m --record 'MovieLens 32M baselines'`
- Data: 200,948 users, 87,585 movies, 84,432 rated_movies, 32,000,204 ratings, 15,938,231 positives, 2,000,051 tags
- Splits: 24,318,768 train, 3,041,107 val, 3,051,686 test, 1,588,643 cold_start, 10,047 cold_users
- Cutoffs: validation from 2018-10-03, test from 2020-11-05
- Settings: seed 0, ALS 64 factors x 15 iterations, co-occurrence 100 neighbours

Test set, models refitted on train + validation:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0509 | 0.2439 | 0.2734 | 0.2472 | 0.4639 | 0.0146 | 0.0000 | 3.2 | 2.1 |
| cooccurrence | 0.0589 | 0.2732 | 0.2923 | 0.2680 | 0.4950 | 0.1269 | 0.0071 | 1684.8 | 27.7 |
| als | 0.0614 | 0.2821 | 0.2983 | 0.2752 | 0.5018 | 0.0482 | 0.0000 | 119.9 | 28.7 |

Validation set, models fitted on train:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0584 | 0.2522 | 0.3017 | 0.2614 | 0.4996 | 0.0137 | 0.0000 | 2.9 | 2.1 |
| cooccurrence | 0.0638 | 0.2762 | 0.3151 | 0.2774 | 0.5225 | 0.1131 | 0.0070 | 1206.2 | 24.0 |
| als | 0.0651 | 0.2799 | 0.3162 | 0.2798 | 0.5241 | 0.0458 | 0.0000 | 105.4 | 19.7 |

## MovieLens 32M, two-tower vs ALS

- Date: 2026-12-26 12:00 UTC
- Machine: os macOS-26.5.2-arm64-arm-64bit; cpu arm, 8 threads; ram 24 GiB; python 3.12.1; torch 2.16.0; polars 2.2.0
- Command: `python bench/run_baselines.py --data data/raw/ml-32m --models als,two_tower --record 'MovieLens 32M, two-tower vs ALS'`
- Data: 200,948 users, 87,585 movies, 84,432 rated_movies, 32,000,204 ratings, 15,938,231 positives, 2,000,051 tags
- Splits: 24,318,768 train, 3,041,107 val, 3,051,686 test, 1,588,643 cold_start, 10,047 cold_users
- Cutoffs: validation from 2018-10-03, test from 2020-11-05
- Settings: seed 0, ALS 64 factors x 15 iterations, co-occurrence 100 neighbours, two-tower 64 dims x 5 epochs, batch 512, lr 0.001, at most 200 examples per user

Test set, models refitted on train + validation:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| als | 0.0614 | 0.2821 | 0.2983 | 0.2752 | 0.5018 | 0.0482 | 0.0000 | 123.3 | 28.2 |
| two_tower | 0.0247 | 0.1328 | 0.0741 | 0.1036 | 0.1353 | 0.1197 | 0.0042 | 3497.2 | 8.3 |

Validation set, models fitted on train:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| als | 0.0651 | 0.2799 | 0.3162 | 0.2798 | 0.5241 | 0.0458 | 0.0000 | 101.8 | 19.4 |
| two_tower | 0.0162 | 0.1371 | 0.0547 | 0.1076 | 0.1061 | 0.1172 | 0.0096 | 3272.0 | 8.3 |

## Approximate search, MovieLens 32M

- Date: 2026-12-26 13:06 UTC
- Machine: os macOS-26.5.2-arm64-arm-64bit; cpu arm, 8 threads; ram 24 GiB; python 3.12.1; torch 2.16.0; polars 2.2.0
- Command: `python bench/run_ann.py --data data/raw/ml-32m --record 'Approximate search, MovieLens 32M'`
- Data: 200,948 users, 87,585 movies, 84,432 rated_movies, 32,000,204 ratings, 15,938,231 positives, 2,000,051 tags
- Index: 87,585 movie vectors of 64 numbers; 20,891 test users as queries
- Model: two-tower, 5 epochs, fitted on train + validation, seed 0

| index | overlap@100 | overlap@500 | recall@100 | recall@500 | build (s) | size (MB) |
|---|---|---|---|---|---|---|
| flat (exact) | 1.0000 | 1.0000 | 0.1328 | 0.4403 | 0.00 | 21.38 |
| hnsw m=32 ef_search=16 | 0.5751 | 0.3262 | 0.0829 | 0.1069 | 2.28 | 44.12 |
| hnsw m=32 ef_search=64 | 0.9189 | 0.6745 | 0.1304 | 0.3251 | 2.28 | 44.12 |
| hnsw m=32 ef_search=256 | 0.9992 | 0.9339 | 0.1327 | 0.4375 | 2.28 | 44.12 |
| ivf nlist=auto nprobe=1 | 0.1564 | 0.1007 | 0.0395 | 0.0395 | 0.61 | 22.35 |
| ivf nlist=auto nprobe=8 | 0.8293 | 0.5885 | 0.1104 | 0.2475 | 0.61 | 22.35 |
| ivf nlist=auto nprobe=32 | 0.9862 | 0.9436 | 0.1323 | 0.4402 | 0.61 | 22.35 |

## Retrieval latency, 87,585 generated item vectors (MovieLens size)

- Date: 2026-12-27 01:46 UTC
- Machine: os Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0; faiss 1.16.1
- Command: `python bench/run_latency.py --record 'Retrieval latency, 87,585 generated item vectors (MovieLens size)'`
- Data: 87,585 item vectors of 64 numbers, 2,000 queries, top 100; generated: unit vectors in tight clusters around 256 centres, queries near items
- Threads: 1 for search, all cores for building. Single-query times cover the search alone; batched searches 256 queries per call
- User tower, one user with a 50-movie history: p50 0.270 ms, p99 1.051 ms

| method | p50 (ms) | p95 (ms) | p99 (ms) | batched (queries/s) | overlap@100 | build (s) |
|---|---|---|---|---|---|---|
| exact, torch matmul + topk | 1.576 | 2.000 | 2.600 | 1496 | 1.0000 | 0.00 |
| exact, faiss flat | 1.189 | 1.762 | 2.411 | 863 | 1.0000 | 0.02 |
| hnsw ef_search=64 | 0.231 | 0.410 | 1.291 | 3994 | 0.9517 | 13.09 |
| hnsw ef_search=256 | 1.033 | 1.351 | 1.888 | 1430 | 0.9907 | 13.48 |
| ivf nprobe=8 | 0.068 | 0.117 | 0.202 | 16558 | 0.8876 | 4.99 |
| ivf nprobe=32 | 0.141 | 0.219 | 0.344 | 8531 | 0.9505 | 3.81 |

## Retrieval latency, 1,000,000 generated item vectors

- Date: 2026-12-27 01:59 UTC
- Machine: os Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0; faiss 1.16.1
- Command: `python bench/run_latency.py --items 1000000 --queries 1000 --record 'Retrieval latency, 1,000,000 generated item vectors'`
- Data: 1,000,000 item vectors of 64 numbers, 1,000 queries, top 100; generated: unit vectors in tight clusters around 256 centres, queries near items
- Threads: 1 for search, all cores for building. Single-query times cover the search alone; batched searches 256 queries per call
- User tower, one user with a 50-movie history: p50 0.278 ms, p99 1.564 ms

| method | p50 (ms) | p95 (ms) | p99 (ms) | batched (queries/s) | overlap@100 | build (s) |
|---|---|---|---|---|---|---|
| exact, torch matmul + topk | 41.289 | 44.637 | 54.029 | 98 | 1.0000 | 0.00 |
| exact, faiss flat | 34.074 | 45.969 | 54.245 | 28 | 1.0000 | 0.23 |
| hnsw ef_search=64 | 0.481 | 0.736 | 0.952 | 2142 | 0.9218 | 195.47 |
| hnsw ef_search=256 | 0.762 | 1.020 | 1.210 | 1344 | 0.9759 | 198.34 |
| ivf nprobe=8 | 0.171 | 0.262 | 0.382 | 6541 | 0.7223 | 131.42 |
| ivf nprobe=32 | 0.449 | 0.696 | 1.379 | 2222 | 0.9787 | 92.81 |

## Retrieval latency, MovieLens 32M vectors

Not run yet. It needs the trained model's vectors, so it runs on a local machine after the two-tower model is trained:

```sh
python bench/run_ann.py --data data/raw/ml-32m --save-vectors data/ml32m-vectors.npz
python bench/run_latency.py --vectors data/ml32m-vectors.npz --record "Retrieval latency, MovieLens 32M vectors"
```

The first command records nothing unless given `--record`; it only has to write the vectors. This note can be deleted once the section is recorded.
## Two-tower settings, validation, synthetic data with late joiners

- Date: 2026-12-27 02:37 UTC
- Machine: os Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/tune_two_tower.py --synthetic --users 6000 --movies 1500 --late-users 0.3 --record 'Two-tower settings, validation, synthetic data with late joiners'`
- Data: 6,000 users, 1,500 movies, 1,500 rated_movies, 204,028 ratings, 91,717 positives, 40 tags
- Splits: 154,918 train, 19,326 val, 19,195 test, 10,589 cold_start, 300 cold_users
- Cutoffs: validation from 2017-08-16, test from 2017-11-14
- Fitted on train, scored on validation only. Two-tower: 5 epochs, 2,000,000 sampled examples, 64 dims, lr 0.001
- Validation users: 3,037, of whom 242 are new (no likes before the cutoff)

| model | recall@10 | recall@100 | ndcg@10 | new: recall@100 | returning: recall@100 | fit (s) |
|---|---|---|---|---|---|---|
| popular | 0.0114 | 0.0996 | 0.0061 | 0.1048 | 0.0991 | 0.0 |
| als | 0.0242 | 0.2008 | 0.0135 | 0.1048 | 0.2091 | 2.3 |
| two-tower, old | 0.0267 | 0.2470 | 0.0158 | 0.0921 | 0.2605 | 13.4 |
| two-tower, first likes | 0.0242 | 0.2547 | 0.0141 | 0.1014 | 0.2680 | 9.9 |
| two-tower, + item bias | 0.0222 | 0.2555 | 0.0135 | 0.1012 | 0.2688 | 11.3 |
| two-tower, + horizon 10 | 0.0244 | 0.2548 | 0.0147 | 0.0981 | 0.2683 | 10.5 |
| two-tower, + batch 2048 | 0.0228 | 0.2231 | 0.0141 | 0.0943 | 0.2343 | 15.5 |

Best on validation Recall@100: two-tower, + item bias. To refit it on all the examples and score it on test: `python bench/run_baselines.py --synthetic --users 6000 --movies 1500 --late-users 0.3 --models popular,als,two_tower --tt-min-history 0 --tt-item-bias`

## Two-tower settings, MovieLens 32M validation

- Date: 2026-12-27 12:19 UTC
- Machine: os macOS-26.5.2-arm64-arm-64bit; cpu arm, 8 threads; ram 24 GiB; python 3.12.1; torch 2.16.0; polars 2.2.0
- Command: `python bench/tune_two_tower.py --data data/raw/ml-32m --record 'Two-tower settings, MovieLens 32M validation'`
- Data: 200,948 users, 87,585 movies, 84,432 rated_movies, 32,000,204 ratings, 15,938,231 positives, 2,000,051 tags
- Splits: 24,318,768 train, 3,041,107 val, 3,051,686 test, 1,588,643 cold_start, 10,047 cold_users
- Cutoffs: validation from 2018-10-03, test from 2020-11-05
- Fitted on train, scored on validation only. Two-tower: 5 epochs, 2,000,000 sampled examples, 64 dims, lr 0.001
- Validation users: 21,595, of whom 15,377 are new (no likes before the cutoff)

| model | recall@10 | recall@100 | ndcg@10 | new: recall@100 | returning: recall@100 | fit (s) |
|---|---|---|---|---|---|---|
| popular | 0.0584 | 0.2522 | 0.3017 | 0.3014 | 0.1305 | 2.9 |
| als | 0.0651 | 0.2799 | 0.3162 | 0.3014 | 0.2269 | 99.1 |
| two-tower, old | 0.0136 | 0.0764 | 0.0415 | 0.0206 | 0.2144 | 650.3 |
| two-tower, first likes | 0.0526 | 0.2077 | 0.2538 | 0.2055 | 0.2133 | 734.4 |
| two-tower, + item bias | 0.0559 | 0.2180 | 0.2654 | 0.2190 | 0.2157 | 741.8 |
| two-tower, + horizon 10 | 0.0599 | 0.2551 | 0.2985 | 0.2647 | 0.2316 | 727.7 |
| two-tower, + batch 2048 | 0.0550 | 0.2307 | 0.2863 | 0.2340 | 0.2227 | 512.4 |

Best on validation Recall@100: two-tower, + horizon 10. To refit it on all the examples and score it on test: `python bench/run_baselines.py --data data/raw/ml-32m --models popular,als,two_tower --tt-min-history 0 --tt-item-bias --tt-horizon 10`

## MovieLens 32M, two-tower after the fix

- Date: 2026-12-27 14:34 UTC
- Machine: os macOS-26.5.2-arm64-arm-64bit; cpu arm, 8 threads; ram 24 GiB; python 3.12.1; torch 2.16.0; polars 2.2.0
- Command: `python bench/run_baselines.py --data data/raw/ml-32m --models popular,als,two_tower --tt-min-history 0 --tt-item-bias --tt-horizon 10 --record 'MovieLens 32M, two-tower after the fix'`
- Data: 200,948 users, 87,585 movies, 84,432 rated_movies, 32,000,204 ratings, 15,938,231 positives, 2,000,051 tags
- Splits: 24,318,768 train, 3,041,107 val, 3,051,686 test, 1,588,643 cold_start, 10,047 cold_users
- Cutoffs: validation from 2018-10-03, test from 2020-11-05
- Settings: seed 0, ALS 64 factors x 15 iterations, co-occurrence 100 neighbours, two-tower 64 dims x 5 epochs, batch 512, lr 0.001, at most 200 examples per user, first likes kept, targets from the next 10 likes, item bias on

Test set, models refitted on train + validation:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0509 | 0.2439 | 0.2734 | 0.2472 | 0.4639 | 0.0146 | 0.0000 | 2.5 | 2.4 |
| als | 0.0614 | 0.2821 | 0.2983 | 0.2752 | 0.5018 | 0.0482 | 0.0000 | 153.5 | 33.4 |
| two_tower | 0.0575 | 0.2423 | 0.2822 | 0.2399 | 0.4976 | 0.1917 | 0.0150 | 4116.3 | 10.1 |

Validation set, models fitted on train:

| model | recall@10 | recall@100 | ndcg@10 | ndcg@100 | mrr@10 | coverage@100 | long_tail_share@10 | fit (s) | eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| popular | 0.0584 | 0.2522 | 0.3017 | 0.2614 | 0.4996 | 0.0137 | 0.0000 | 2.9 | 3.0 |
| als | 0.0651 | 0.2799 | 0.3162 | 0.2798 | 0.5241 | 0.0458 | 0.0000 | 115.3 | 20.8 |
| two_tower | 0.0554 | 0.2402 | 0.2870 | 0.2445 | 0.5329 | 0.1594 | 0.0178 | 3625.3 | 10.1 |

By user group: new users liked nothing in the data the model was fitted on, returning users liked at least one movie.

Test:

| model | users | recall@10 | recall@100 | ndcg@10 | ndcg@100 |
|---|---|---|---|---|---|
| popular, returning | 7,355 | 0.0286 | 0.1433 | 0.0947 | 0.1041 |
| popular, new | 13,536 | 0.0629 | 0.2986 | 0.3705 | 0.3249 |
| als, returning | 7,355 | 0.0586 | 0.2516 | 0.1654 | 0.1836 |
| als, new | 13,536 | 0.0629 | 0.2986 | 0.3705 | 0.3249 |
| two_tower, returning | 7,355 | 0.0554 | 0.2473 | 0.1393 | 0.1705 |
| two_tower, new | 13,536 | 0.0587 | 0.2397 | 0.3599 | 0.2777 |

Validation:

| model | users | recall@10 | recall@100 | ndcg@10 | ndcg@100 |
|---|---|---|---|---|---|
| popular, returning | 6,218 | 0.0281 | 0.1305 | 0.0814 | 0.0939 |
| popular, new | 15,377 | 0.0707 | 0.3014 | 0.3908 | 0.3291 |
| als, returning | 6,218 | 0.0513 | 0.2269 | 0.1318 | 0.1580 |
| als, new | 15,377 | 0.0707 | 0.3014 | 0.3908 | 0.3291 |
| two_tower, returning | 6,218 | 0.0549 | 0.2395 | 0.1361 | 0.1641 |
| two_tower, new | 15,377 | 0.0556 | 0.2405 | 0.3481 | 0.2771 |

## Ranking features, synthetic data with late joiners

- Date: 2026-12-28 01:43 UTC
- Machine: os Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.60GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/ranking_data.py --synthetic --late-users 0.3 --record 'Ranking features, synthetic data with late joiners'`
- Data: 2,000 users, 1,000 movies, 1,000 rated_movies, 67,687 ratings, 30,248 positives, 40 tags
- Two-tower fitted on train (validation from 2017-08-08), first likes kept, item bias, targets from the next 10 likes, 5 epochs
- Pairs: 201,000 (200 candidates for each of 1,005 users), 1,386 liked during validation (0.69%)
- Candidate recall@200: 0.5380, the most any reranking of these candidates can find

| feature | AUC within a user's candidates | missing |
|---|---|---|
| retrieval_score | 0.538 | 0.0% |
| retrieval_rank | 0.462 | 0.0% |
| item_log_ratings | 0.496 | 0.0% |
| item_log_likes | 0.498 | 0.0% |
| item_mean_rating | 0.491 | 0.0% |
| item_popularity | 0.498 | 0.0% |
| item_age_years | 0.499 | 2.8% |
| item_genres | 0.500 | 0.0% |
| user_log_ratings | 0.500 | 0.0% |
| user_log_likes | 0.500 | 0.0% |
| user_mean_rating | 0.500 | 5.4% |
| user_days_since_rating | 0.500 | 5.4% |
| user_days_since_like | 0.500 | 6.8% |
| genre_affinity_mean | 0.637 | 0.0% |
| genre_affinity_max | 0.633 | 0.0% |
| recent_genre_affinity_mean | 0.635 | 0.0% |
| recent_genre_affinity_max | 0.632 | 0.0% |
| rating_gap | 0.492 | 5.4% |


## Ranking features, MovieLens 32M

Not run yet. It fits the two-tower model on the training period (about an hour on the Mac, like the validation fits above) and writes the labelled pairs for the next ranking steps:

```sh
python bench/ranking_data.py --data data/raw/ml-32m --out data/ranking --record "Ranking features, MovieLens 32M"
```

`--tt-max-examples 2000000` makes the fit much faster. This note can be deleted once the section is recorded.

## LambdaRank, DCN-v2 and the test-period comparison, MovieLens 32M

Not run yet. The ranking pairs come from a two-tower fit on MovieLens, which runs locally, and LightGBM isn't installed on the build machine. On a machine with the package installed (`pip install -e .`):

```sh
python bench/ranking_data.py --data data/raw/ml-32m --out data/ranking --record "Ranking features, MovieLens 32M"
python bench/train_lambdarank.py --pairs data/ranking/validation_pairs.parquet --record "LambdaRank, MovieLens 32M"
python bench/train_dcn.py --pairs data/ranking/validation_pairs.parquet --record "DCN-v2, MovieLens 32M"
python bench/compare_rankers.py --data data/raw/ml-32m --record "Rankers on the test period, MovieLens 32M"
python bench/run_cold_start.py --data data/raw/ml-32m --record "Cold-start users, MovieLens 32M"
python bench/run_new_movies.py --data data/raw/ml-32m --mode first_rated_in_test --record "New movies, MovieLens 32M"
```

The last one fits the two-tower model twice (on train, then on train and validation), so it takes about two hours; `--tt-max-examples 2000000` cuts that to minutes.

The synthetic pairs aren't recorded for either ranker on purpose: on them every order of a user's candidates, retrieval's included, scores about 0.03 NDCG@10, a random order's score, so a ranker's number there would be noise. This note can be deleted once the MovieLens sections are recorded.
## Cold-start users, synthetic data, 10,000 users and 2,000 movies

- Date: 2027-01-02 01:45 UTC
- Machine: os Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/run_cold_start.py --synthetic --users 10000 --movies 2000 --record 'Cold-start users, synthetic data, 10,000 users and 2,000 movies'`
- Data: 10,000 users, 2,000 movies, 2,000 rated_movies, 343,179 ratings, 154,781 positives, 40 tags
- Models fitted on train (before 2016-07-28). 444 cold-start users, none of them in train, with a like after their first 10 ratings; only their ratings before 2016-07-28 are used.

| model | ratings given | Recall@10 | Recall@100 | NDCG@10 | NDCG@100 |
|---|---|---|---|---|---|
| popular | 1 | 0.0066 | 0.0676 | 0.0073 | 0.0288 |
| popular | 3 | 0.0066 | 0.0676 | 0.0073 | 0.0288 |
| popular | 5 | 0.0066 | 0.0679 | 0.0073 | 0.0289 |
| popular | 10 | 0.0066 | 0.0680 | 0.0073 | 0.0290 |
| cooccurrence | 1 | 0.0084 | 0.0957 | 0.0090 | 0.0395 |
| cooccurrence | 3 | 0.0142 | 0.1116 | 0.0136 | 0.0489 |
| cooccurrence | 5 | 0.0201 | 0.1362 | 0.0188 | 0.0585 |
| cooccurrence | 10 | 0.0177 | 0.1447 | 0.0200 | 0.0637 |
| als | 1 | 0.0092 | 0.0895 | 0.0088 | 0.0380 |
| als | 3 | 0.0152 | 0.1088 | 0.0150 | 0.0490 |
| als | 5 | 0.0156 | 0.1297 | 0.0166 | 0.0556 |
| als | 10 | 0.0186 | 0.1467 | 0.0174 | 0.0623 |
| two_tower | 1 | 0.0117 | 0.1070 | 0.0130 | 0.0467 |
| two_tower | 3 | 0.0192 | 0.1603 | 0.0191 | 0.0680 |
| two_tower | 5 | 0.0228 | 0.1752 | 0.0217 | 0.0760 |
| two_tower | 10 | 0.0216 | 0.1973 | 0.0251 | 0.0860 |

## New movies, synthetic data, 10,000 users and 2,000 movies

- Date: 2027-01-02 01:49 UTC
- Machine: os Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; cpu Intel(R) Xeon(R) Processor @ 2.30GHz, 4 threads; ram 16 GiB; python 3.12.3; torch 2.16.0+cu132; polars 2.2.0
- Command: `python bench/run_new_movies.py --synthetic --users 10000 --movies 2000 --record 'New movies, synthetic data, 10,000 users and 2,000 movies'`
- Data: 10,000 users, 2,000 movies, 2,000 rated_movies, 343,179 ratings, 154,781 positives, 40 tags
- New movies: 192 (10% of movies held out at random, all their ratings removed). Models fitted on train and validation without them. 1,322 users with a history there liked one in the test period; each gets every new movie ranked.

| scorer | Recall@10 | Recall@50 | NDCG@10 | NDCG@50 |
|---|---|---|---|---|
| random order (expected) | 0.0521 | 0.2604 | n/a | n/a |
| genre affinity | 0.2060 | 0.9120 | 0.0945 | 0.2473 |
| two-tower, own untrained id | 0.2143 | 0.9368 | 0.0955 | 0.2521 |
| two-tower, content only | 0.2068 | 0.9411 | 0.0950 | 0.2542 |
| two-tower, content only, id dropout 0.3 | 0.1987 | 0.9454 | 0.0907 | 0.2530 |

