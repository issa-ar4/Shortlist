"""Train the LightGBM LambdaRank ranker and measure NDCG@10 over the candidates.

    python bench/train_lambdarank.py --synthetic --late-users 0.3
    python bench/train_lambdarank.py --pairs data/ranking/validation_pairs.parquet \
        --record "LambdaRank, MovieLens 32M"

Reads the labelled (user, candidate) pairs that ``bench/ranking_data.py
--out`` writes, or builds them from synthetic data. Users are split by a
hash of their id: 80% train the trees, 10% decide when to stop adding them,
and 10% are held out. On the held-out users it reports NDCG@10 over each
user's candidates for:

- retrieval's own order, what the user would see with no ranker;
- the single best feature, ordering by it alone;
- the LambdaRank model.

Only users with at least one liked candidate count, since for the rest every
order scores the same. The test period isn't touched; the rankers are
compared on it once the DCN-v2 network exists.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from ranking_data import build  # noqa: E402

from shortlist.data.synthetic import SyntheticSpec, write_synthetic  # noqa: E402
from shortlist.eval.runner import append_results, machine  # noqa: E402
from shortlist.ranking import (  # noqa: E402
    FEATURES,
    LambdaRankConfig,
    LambdaRankRanker,
    ndcg_at_k,
    split_users,
    users_with_likes,
)

RESULTS = Path(__file__).with_name("RESULTS.md")


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pairs", help="validation_pairs.parquet from bench/ranking_data.py --out")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--users", type=int, default=2000, help="synthetic users")
    p.add_argument("--movies", type=int, default=1000, help="synthetic movies")
    p.add_argument("--late-users", type=float, default=0.0)
    p.add_argument("--candidates", type=int, default=200)
    p.add_argument("--tt-epochs", type=int, default=5)
    p.add_argument("--tt-max-examples", type=int, default=None)
    p.add_argument("--leaves", type=int, default=31)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-trees", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    command = shlex.join(["python", "bench/train_lambdarank.py", *argv])

    if a.pairs:
        pairs = pl.read_parquet(a.pairs)
        source = f"`{a.pairs}`"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            spec = SyntheticSpec(
                users=a.users, movies=a.movies, seed=a.seed, late_fraction=a.late_users
            )
            write_synthetic(tmp, spec)
            *_, pairs, _ = build(tmp, a, log=lambda m: print(m, file=sys.stderr))
        source = (
            f"synthetic, {a.users:,} users, {a.movies:,} movies, {a.late_users:.0%} late joiners; "
            f"{a.candidates} two-tower candidates per user"
        )

    train, stop, held = split_users(pairs, seed=a.seed)
    cfg = LambdaRankConfig(
        num_leaves=a.leaves, learning_rate=a.learning_rate, max_trees=a.max_trees, seed=a.seed
    )
    ranker = LambdaRankRanker(cfg).fit(train, stop)
    held = ranker.score(held)

    singles = {
        f: ndcg_at_k(held, f) for f in FEATURES if f not in ("retrieval_score", "retrieval_rank")
    }
    best = max(singles, key=lambda f: singles[f])
    rows = [
        ("retrieval order", ndcg_at_k(held, -pl.col("retrieval_rank"))),
        (f"best single feature ({best})", singles[best]),
        ("LambdaRank", ndcg_at_k(held, "lambdarank")),
    ]
    counted = [users_with_likes(part)["userId"].n_unique() for part in (train, stop, held)]
    top = list(ranker.importance().items())[:6]
    lines = [
        f"## {a.record or 'LambdaRank'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        f"- Pairs: {source}; {pairs.height:,} pairs, {pairs['label'].mean():.2%} liked",
        f"- Users with a liked candidate: {counted[0]:,} train, {counted[1]:,} for early "
        f"stopping, {counted[2]:,} held out (NDCG@10 below is over these)",
        f"- LightGBM lambdarank: {a.leaves} leaves, learning rate {a.learning_rate}, "
        f"{ranker.trees} trees kept by early stopping on NDCG@10, fit in {ranker.fit_seconds:.1f}s",
        "",
        "| order | NDCG@10 over the candidates |",
        "|---|---|",
        *[f"| {name} | {v:.4f} |" for name, v in rows],
        "",
        "Largest shares of split gain: " + ", ".join(f"{f} {s:.0%}" for f, s in top) + ".",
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
