"""Compare the rankers on the test period: NDCG@10 over the candidates and Recall@10 end to end.

    python bench/compare_rankers.py --synthetic --late-users 0.3
    python bench/compare_rankers.py --data data/raw/ml-32m \
        --record "Rankers on the test period, MovieLens 32M"

The rankers learn from the validation period and are judged once on the
test period, which nothing before this step has touched:

1. The two-tower model, fitted on train with the settings validation picked,
   retrieves candidates for the validation users. Those pairs train
   LambdaRank and DCN-v2 (90% of users fit, 10% decide when to stop), and
   pick the best single feature.
2. The two-tower model is fitted again on train and validation together,
   as it would be in production, and retrieves candidates for every user
   with a like in the test period. Features are computed as of the test
   cutoff.
3. Each order of those candidates is scored: retrieval's own, the single
   feature chosen on validation, LambdaRank and DCN-v2.

NDCG@10 over the candidates judges the ranker alone. Recall@10 counts every
test like, including those retrieval missed, so it is what a user would see.
LambdaRank is skipped, and says so, where LightGBM isn't installed.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import torch

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.runner import append_results, machine
from shortlist.ranking import (
    FEATURES,
    DCNConfig,
    DCNRanker,
    LambdaRankConfig,
    LambdaRankRanker,
    labelled_pairs,
    ndcg_at_k,
    recall_at_k,
    split_users,
)
from shortlist.retrieval import ExampleConfig, TowerConfig, TrainConfig, TwoTowerRecommender

RESULTS = Path(__file__).with_name("RESULTS.md")
NOT_SINGLE = ("retrieval_score", "retrieval_rank")


def two_tower(ml, a: argparse.Namespace, log) -> TwoTowerRecommender:
    return TwoTowerRecommender(
        ml.movies,
        ml.tags,
        TowerConfig(item_bias=True, seed=a.seed),
        TrainConfig(epochs=a.tt_epochs, seed=a.seed),
        ExampleConfig(target_horizon=10, max_examples=a.tt_max_examples, seed=a.seed),
        log=log,
    )


def best_single_feature(pairs: pl.DataFrame) -> tuple[str, float]:
    scores = {f: ndcg_at_k(pairs, f) for f in FEATURES if f not in NOT_SINGLE}
    best = max(scores, key=lambda f: scores[f])
    return best, scores[best]


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def run(data_dir: str, a: argparse.Namespace, log) -> dict:
    ml = load_movielens(data_dir)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start, seed=a.seed))

    log("fitting retrieval on train, for the validation pairs")
    rec = two_tower(ml, a, log).fit(splits.train)
    val_pairs, val_recall = labelled_pairs(rec, splits.train, splits.val, a.candidates)
    fit, stop, _ = split_users(val_pairs, (0.9, 0.1, 0.0), seed=a.seed)
    feature, feature_val = best_single_feature(val_pairs)

    rankers: dict[str, object] = {}
    if lightgbm_available():
        log("training LambdaRank")
        rankers["LambdaRank"] = LambdaRankRanker(LambdaRankConfig(seed=a.seed)).fit(fit, stop)
    log("training DCN-v2")
    torch.set_num_threads(1)
    rankers["DCN-v2"] = DCNRanker(DCNConfig(epochs=a.dcn_epochs, seed=a.seed)).fit(fit, stop)

    log("fitting retrieval on train and validation, for the test pairs")
    history = pl.concat([splits.train, splits.val])
    rec = two_tower(ml, a, log).fit(history)
    test_pairs, test_recall = labelled_pairs(rec, history, splits.test, a.candidates)
    for name, ranker in rankers.items():
        test_pairs = test_pairs.with_columns(pl.Series(name, ranker.predict(test_pairs)))

    orders = [("retrieval order", -pl.col("retrieval_rank")), (f"{feature} alone", pl.col(feature))]
    orders += [(name, pl.col(name)) for name in rankers]
    rows = [
        (name, ndcg_at_k(test_pairs, expr), recall_at_k(test_pairs, expr, splits.test, 10))
        for name, expr in orders
    ]
    return {
        "summary": ml.summary(),
        "cutoffs": (val_start, test_start),
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "recalls": (val_recall, test_recall),
        "feature": (feature, feature_val),
        "rankers": rankers,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--users", type=int, default=2000, help="synthetic users")
    p.add_argument("--movies", type=int, default=1000, help="synthetic movies")
    p.add_argument("--late-users", type=float, default=0.0)
    p.add_argument("--candidates", type=int, default=200)
    p.add_argument("--tt-epochs", type=int, default=5)
    p.add_argument("--tt-max-examples", type=int, default=None)
    p.add_argument("--dcn-epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    command = shlex.join(["python", "bench/compare_rankers.py", *argv])
    log = lambda m: print(m, file=sys.stderr)  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            spec = SyntheticSpec(
                users=a.users, movies=a.movies, seed=a.seed, late_fraction=a.late_users
            )
            write_synthetic(tmp, spec)
        r = run(data, a, log)

    tp = r["test_pairs"]
    users = tp.filter(pl.col("label") > 0)["userId"].n_unique()
    feature, feature_val = r["feature"]
    skipped = (
        "" if "LambdaRank" in r["rankers"] else " LambdaRank skipped: LightGBM isn't installed."
    )
    lines = [
        f"## {a.record or 'Rankers on the test period'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        "- Data: " + ", ".join(f"{v:,} {k}" for k, v in r["summary"].items()),
        f"- Rankers trained on validation pairs ({r['val_pairs'].height:,}, validation from "
        f"{r['cutoffs'][0]:%Y-%m-%d}); {feature} chosen on validation as the best single feature "
        f"(NDCG@10 {feature_val:.4f} there).{skipped}",
        f"- Test pairs: retrieval refitted on train and validation, {a.candidates} candidates for "
        f"each of {tp['userId'].n_unique():,} users with a test like; {users:,} of them have one "
        f"among their candidates. Candidate recall@{a.candidates}: {r['recalls'][1]:.4f}",
        "",
        "| order | NDCG@10 over the candidates | Recall@10 of all test likes |",
        "|---|---|---|",
        *[f"| {name} | {n:.4f} | {rc:.4f} |" for name, n, rc in r["rows"]],
        "",
    ]
    section = "\n".join(lines)
    print(section)
    if a.record:
        append_results(a.results, section)
        print(f"appended to {a.results}")
    return section


if __name__ == "__main__":
    main()
