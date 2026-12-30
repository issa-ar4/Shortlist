"""Train the DCN-v2 ranker and measure NDCG@10 over the candidates.

    python bench/train_dcn.py --synthetic --late-users 0.3
    python bench/train_dcn.py --pairs data/ranking/validation_pairs.parquet \
        --record "DCN-v2, MovieLens 32M"

Reads the labelled (user, candidate) pairs that ``bench/ranking_data.py
--out`` writes, or builds them from synthetic data. Users are split by a
hash of their id: 80% train the trees, 10% decide when to stop adding them,
and 10% are held out. On the held-out users it reports NDCG@10 over each
user's candidates for:

- retrieval's own order, what the user would see with no ranker;
- the single best feature, ordering by it alone;
- the DCN-v2 network.

Only users with at least one liked candidate count, since for the rest every
order scores the same. The test period isn't touched; the rankers are
compared on it in the next step, against LambdaRank on the same users.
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

sys.path.insert(0, str(Path(__file__).parent))
from ranking_data import build  # noqa: E402

from shortlist.data.synthetic import SyntheticSpec, write_synthetic  # noqa: E402
from shortlist.eval.runner import append_results, machine  # noqa: E402
from shortlist.ranking import (  # noqa: E402
    FEATURES,
    DCNConfig,
    DCNRanker,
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
    p.add_argument("--cross-layers", type=int, default=3)
    p.add_argument("--deep", default="128,64", help="MLP widths, comma-separated")
    p.add_argument("--structure", choices=["stacked", "parallel"], default="stacked")
    p.add_argument("--loss", choices=["listwise", "pointwise"], default="listwise")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    command = shlex.join(["python", "bench/train_dcn.py", *argv])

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
    torch.set_num_threads(1)
    cfg = DCNConfig(
        cross_layers=a.cross_layers,
        deep_layers=tuple(int(w) for w in a.deep.split(",") if w),
        structure=a.structure,
        loss=a.loss,
        epochs=a.epochs,
        seed=a.seed,
    )
    ranker = DCNRanker(cfg).fit(train, stop)
    held = ranker.score(held)

    singles = {
        f: ndcg_at_k(held, f) for f in FEATURES if f not in ("retrieval_score", "retrieval_rank")
    }
    best = max(singles, key=lambda f: singles[f])
    rows = [
        ("retrieval order", ndcg_at_k(held, -pl.col("retrieval_rank"))),
        (f"best single feature ({best})", singles[best]),
        ("DCN-v2", ndcg_at_k(held, "dcn")),
    ]
    counted = [users_with_likes(part)["userId"].n_unique() for part in (train, stop, held)]
    lines = [
        f"## {a.record or 'DCN-v2'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        f"- Pairs: {source}; {pairs.height:,} pairs, {pairs['label'].mean():.2%} liked",
        f"- Users with a liked candidate: {counted[0]:,} train, {counted[1]:,} for early "
        f"stopping, {counted[2]:,} held out (NDCG@10 below is over these)",
        f"- DCN-v2, {a.structure}: {a.cross_layers} cross layers, MLP {cfg.deep_layers}, "
        f"{a.loss} loss, {ranker.parameters:,} parameters; best of {len(ranker.history)} "
        f"epochs was {ranker.best_epoch} (early stopping on NDCG@10), fit in "
        f"{ranker.fit_seconds:.1f}s on 1 CPU thread",
        "",
        "| order | NDCG@10 over the candidates |",
        "|---|---|",
        *[f"| {name} | {v:.4f} |" for name, v in rows],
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
