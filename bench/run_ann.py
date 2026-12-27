"""How much recall approximate search gives up, and record the numbers.

    python bench/run_ann.py --synthetic --users 4000 --movies 20000 --record "ANN, synthetic"
    python bench/run_ann.py --data data/raw/ml-32m --record "ANN, MovieLens 32M"

Trains the two-tower model once on train plus validation, exactly as the
baseline runner does for its test numbers, then puts the item vectors in an
exact index and in HNSW and IVF indexes at several settings. For each it
reports:

- overlap@K: the share of exact search's top K movies the index also
  returns, averaged over test users. The direct measure of what is lost.
- Recall@100 and Recall@500 on the test set through the evaluation harness,
  so the loss shows up in the number that matters.
- How long the index took to build and how large it is.

Query latency is measured separately, by the latency benchmark.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np
import polars as pl

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.harness import evaluate, ground_truth
from shortlist.eval.runner import RunConfig, append_results, build_model, machine
from shortlist.retrieval.ann import IndexConfig, ItemIndex, overlap_at_k

RESULTS = Path(__file__).with_name("RESULTS.md")

SETTINGS = [
    IndexConfig("flat"),
    IndexConfig("hnsw", ef_search=16),
    IndexConfig("hnsw", ef_search=64),
    IndexConfig("hnsw", ef_search=256),
    IndexConfig("ivf", nprobe=1),
    IndexConfig("ivf", nprobe=8),
    IndexConfig("ivf", nprobe=32),
]


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="folder with ratings.csv, movies.csv and tags.csv")
    src.add_argument("--synthetic", action="store_true", help="generate a synthetic dataset")
    p.add_argument("--users", type=int, default=4000)
    p.add_argument("--movies", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tt-epochs", type=int, default=5)
    p.add_argument("--tt-max-examples", type=int, default=None)
    p.add_argument("--record", metavar="TITLE", help="append the results to bench/RESULTS.md")
    p.add_argument(
        "--save-vectors",
        metavar="PATH",
        help="also save the item and test-user vectors (.npz) for bench/run_latency.py",
    )
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    return p.parse_args(argv)


def size_mb(index: ItemIndex) -> float:
    return len(faiss.serialize_index(index.index)) / 2**20


def run(
    data_dir: str | Path, config: RunConfig, log=print, save_vectors: str | None = None
) -> dict:
    ml = load_movielens(data_dir)
    val_start, test_start = cutoffs_at_quantiles(
        ml.ratings, config.val_quantile, config.test_quantile
    )
    splits = split_by_time(
        ml.ratings,
        SplitConfig(
            val_start, test_start, cold_start_fraction=config.cold_start_fraction, seed=config.seed
        ),
    )
    fit_on = pl.concat([splits.train, splits.val])
    catalogue = ml.movies["movieId"].to_list()
    if ml.movies.height < 500:
        raise SystemExit("the catalogue needs at least 500 movies to measure overlap@500")
    model = build_model("two_tower", config, ml, log)
    start = time.perf_counter()
    model.fit(fit_on)
    log(f"trained in {time.perf_counter() - start:.1f}s")
    users = sorted(ground_truth(splits.test))
    queries = model.user_vectors(users)
    if save_vectors:
        np.savez(save_vectors, items=model.item_vecs.numpy(), users=queries.numpy())
        log(f"saved vectors to {save_vectors}")
    exact = ItemIndex.build(model.item_vecs, model.movie_ids, IndexConfig("flat"))
    exact_rows = {k: exact.search(queries, k)[0] for k in (100, 500)}
    rows = []
    for cfg in SETTINGS:
        start = time.perf_counter()
        index = model.build_index(cfg)
        built = time.perf_counter() - start
        report = evaluate(model, fit_on, splits.test, catalogue, ks=(100, 500))
        approx = index.search(queries, 500)[0]
        rows.append(
            {
                "index": cfg.describe(),
                "overlap@100": overlap_at_k(approx[:, :100], exact_rows[100], 100),
                "overlap@500": overlap_at_k(approx, exact_rows[500], 500),
                "recall@100": report.get("recall", 100),
                "recall@500": report.get("recall", 500),
                "build (s)": built,
                "size (MB)": size_mb(index),
            }
        )
        log(f"{cfg.describe()}: overlap@100 {rows[-1]['overlap@100']:.4f}")
    return {
        "data": ml.summary(),
        "movies": len(model.movie_ids),
        "test_users": len(users),
        "rows": rows,
    }


def markdown(result: dict, title: str, command: str, config: RunConfig) -> str:
    cols = ["overlap@100", "overlap@500", "recall@100", "recall@500", "build (s)", "size (MB)"]
    lines = [
        f"## {title}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        "- Data: " + ", ".join(f"{v:,} {k}" for k, v in result["data"].items()),
        f"- Index: {result['movies']:,} movie vectors of {config.tt_dim} numbers; "
        f"{result['test_users']:,} test users as queries",
        f"- Model: two-tower, {config.tt_epochs} epochs, fitted on train + validation, "
        f"seed {config.seed}",
        "",
        "| index | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for r in result["rows"]:
        cells = [
            f"{r[c]:.4f}" if c.startswith(("overlap", "recall")) else f"{r[c]:.2f}" for c in cols
        ]
        lines.append(f"| {r['index']} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    a = parse(argv)
    config = RunConfig(
        seed=a.seed, tt_epochs=a.tt_epochs, tt_max_examples=a.tt_max_examples, models=("two_tower",)
    )
    command = shlex.join(["python", "bench/run_ann.py", *argv])
    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            write_synthetic(tmp, SyntheticSpec(users=a.users, movies=a.movies, seed=a.seed))
        result = run(data, config, save_vectors=a.save_vectors)
        section = markdown(result, a.record or "Approximate search", command, config)
    print(section)
    if a.record:
        append_results(a.results, section)
        print(f"appended to {a.results}")
    return section


if __name__ == "__main__":
    main()
