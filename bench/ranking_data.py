"""Build the ranking stage's training data and show what each feature tells apart.

    python bench/ranking_data.py --synthetic --late-users 0.3
    python bench/ranking_data.py --data data/raw/ml-32m --out data/ranking \
        --record "Ranking features, MovieLens 32M"

Fits the two-tower model on the training period with the settings validation
picked on MovieLens 32M (first likes kept, item bias, targets from the next
10 likes), retrieves the top ``--candidates`` unseen movies for every user
who likes something in the validation period, computes every ranking
feature for each pair as of the validation cutoff, and labels a pair 1 if
the user liked that movie during validation.

It prints:

- candidate recall: the share of each user's validation likes that made the
  candidate list, averaged over users, which is the most a ranker reranking
  these candidates can recover;
- for each feature, its AUC: the chance that a liked candidate has a higher
  value than an unliked one for the same user, averaged over users. 0.5 means
  the feature tells them apart no better than a coin; below 0.5 means a lower
  value goes with being liked. User features are the same for every one of a
  user's candidates, so they score exactly 0.5 here; they matter to a ranker
  only in combination, by changing how much the other features count.

``--out`` writes the labelled pairs as Parquet, which the ranking steps that
follow train on.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.runner import append_results, machine
from shortlist.ranking import (
    FEATURES,
    attach_labels,
    candidate_recall,
    ranking_features,
    retrieve_candidates,
)
from shortlist.retrieval import ExampleConfig, TowerConfig, TrainConfig, TwoTowerRecommender

RESULTS = Path(__file__).with_name("RESULTS.md")


def per_user_auc(frame: pl.DataFrame, feature: str) -> float:
    """Mean over users with both labels of the chance a liked candidate
    outscores an unliked one on ``feature`` (ties count half)."""
    aucs = []
    for _, g in frame.select("userId", feature, "label").group_by("userId"):
        x = g[feature].to_numpy()
        y = g["label"].to_numpy()
        keep = ~np.isnan(x)
        x, y = x[keep], y[keep]
        pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos == 0 or neg == 0:
            continue
        ranks = pl.Series(x).rank("average").to_numpy()
        aucs.append((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
    return float(np.mean(aucs)) if aucs else float("nan")


def build(data_dir: str, a: argparse.Namespace, log=print):
    ml = load_movielens(data_dir)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start, seed=a.seed))
    rec = TwoTowerRecommender(
        ml.movies,
        ml.tags,
        TowerConfig(item_bias=True, seed=a.seed),
        TrainConfig(epochs=a.tt_epochs, seed=a.seed),
        ExampleConfig(target_horizon=10, max_examples=a.tt_max_examples, seed=a.seed),
        log=log,
    ).fit(splits.train)
    users = sorted(set(splits.val.filter(pl.col("rating") >= 4.0)["userId"].to_list()))
    log(f"retrieving {a.candidates} candidates for {len(users):,} users")
    cands = retrieve_candidates(rec, users, a.candidates)
    cutoff = splits.train["ts"].max() + timedelta(microseconds=1)
    feats = attach_labels(ranking_features(cands, rec.tables, splits.train, cutoff), splits.val)
    return ml.summary(), (val_start, test_start), cands, feats, candidate_recall(cands, splits.val)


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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="folder to write the labelled pairs to, as Parquet")
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    command = shlex.join(["python", "bench/ranking_data.py", *argv])
    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            spec = SyntheticSpec(
                users=a.users, movies=a.movies, seed=a.seed, late_fraction=a.late_users
            )
            write_synthetic(tmp, spec)
        summary, cutoffs, cands, feats, recall = build(
            data, a, log=lambda m: print(m, file=sys.stderr)
        )
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        feats.write_parquet(out / "validation_pairs.parquet")
    users = feats["userId"].n_unique()
    rows = [(f, per_user_auc(feats, f), feats[f].is_nan().mean()) for f in FEATURES]
    lines = [
        f"## {a.record or 'Ranking features'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        "- Data: " + ", ".join(f"{v:,} {k}" for k, v in summary.items()),
        f"- Two-tower fitted on train (validation from {cutoffs[0]:%Y-%m-%d}), first likes kept, "
        f"item bias, targets from the next 10 likes, {a.tt_epochs} epochs"
        + (f", {a.tt_max_examples:,} sampled examples" if a.tt_max_examples else ""),
        f"- Pairs: {feats.height:,} ({a.candidates} candidates for each of {users:,} users), "
        f"{int(feats['label'].sum()):,} liked during validation ({feats['label'].mean():.2%})",
        f"- Candidate recall@{a.candidates}: {recall:.4f}, the most any reranking of these "
        "candidates can find",
        "",
        "| feature | AUC within a user's candidates | missing |",
        "|---|---|---|",
        *[f"| {f} | {auc:.3f} | {miss:.1%} |" for f, auc, miss in rows],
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
