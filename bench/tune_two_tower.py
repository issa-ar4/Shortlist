"""Pick two-tower training settings on the validation set, and record the comparison.

    python bench/tune_two_tower.py --data data/raw/ml-32m --record "Two-tower settings, validation"
    python bench/tune_two_tower.py --synthetic --late-users 0.3

Every variant is fitted on train and scored on validation, never on test, so
the choice can't be tuned to the numbers that get reported. The most-popular
list and ALS are scored alongside as the bar to clear. Each row is split into
new users (no likes before the validation cutoff) and returning users, since
the two-tower model lost to the popular list mostly on new users.

The variants build on each other, so each row shows what one change adds:

1. ``old``: the settings the MovieLens 32M numbers were recorded with, which
   drop each user's first like and so never train on an empty history.
2. ``first likes``: keep the first like as an example with an empty history.
3. ``+ item bias``: a learned per-movie score bias, so popularity has a
   direct way into the score instead of only through vector directions.
4. ``+ horizon 10``: each target drawn from the next 10 likes, closer to
   the evaluation, which asks for everything liked over the next period.
5. ``+ batch 2048``: four times as many in-batch negatives per step.

``--tt-max-examples`` (default 2,000,000) samples the training examples so
the five fits take roughly as long as one fit on every example. At the end it prints the
variant with the best validation Recall@100 and the command that refits it
on all the examples and scores it on test.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import torch

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.runner import ModelResult, RunConfig, append_results, machine, score_models

RESULTS = Path(__file__).with_name("RESULTS.md")


@dataclass(frozen=True)
class Variant:
    name: str
    min_history: int
    item_bias: bool
    horizon: int
    batch_size: int

    def flags(self) -> list[str]:
        out = ["--tt-min-history", str(self.min_history)]
        if self.item_bias:
            out.append("--tt-item-bias")
        if self.horizon != 1:
            out += ["--tt-horizon", str(self.horizon)]
        if self.batch_size != 512:
            out += ["--tt-batch-size", str(self.batch_size)]
        return out


VARIANTS = (
    Variant("old", 1, False, 1, 512),
    Variant("first likes", 0, False, 1, 512),
    Variant("+ item bias", 0, True, 1, 512),
    Variant("+ horizon 10", 0, True, 10, 512),
    Variant("+ batch 2048", 0, True, 10, 2048),
)


def run(data_dir: str, base: RunConfig, variants, reference: tuple[str, ...], log=print):
    torch.manual_seed(base.seed)
    ml = load_movielens(data_dir)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings, base.val_quantile, base.test_quantile)
    splits = split_by_time(
        ml.ratings,
        SplitConfig(
            val_start, test_start, cold_start_fraction=base.cold_start_fraction, seed=base.seed
        ),
    )
    catalogue = ml.movies["movieId"].to_list()
    rows: list[tuple[str, ModelResult]] = []
    if reference:
        for r in score_models(
            replace(base, models=reference), splits.train, splits.val, catalogue, log, ml
        ):
            rows.append((r.name, r))
    for v in variants:
        config = replace(
            base,
            models=("two_tower",),
            tt_min_history=v.min_history,
            tt_item_bias=v.item_bias,
            tt_horizon=v.horizon,
            tt_batch_size=v.batch_size,
        )
        log(f"two-tower, {v.name}:")
        (result,) = score_models(config, splits.train, splits.val, catalogue, log, ml)
        rows.append((f"two-tower, {v.name}", result))
    return ml.summary(), splits.summary(), (val_start, test_start), rows


def table(rows: list[tuple[str, ModelResult]]) -> str:
    lines = [
        "| model | recall@10 | recall@100 | ndcg@10 | new: recall@100 | "
        "returning: recall@100 | fit (s) |",
        "|---" * 7 + "|",
    ]
    for name, r in rows:
        g = r.report.groups

        def group(key: str, g=g) -> str:
            return f"{g[key].get('recall', 100):.4f}" if key in g else "n/a"

        lines.append(
            f"| {name} | {r.report.get('recall', 10):.4f} | {r.report.get('recall', 100):.4f} | "
            f"{r.report.get('ndcg', 10):.4f} | {group('new')} | {group('returning')} | "
            f"{r.fit_seconds:.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="folder with ratings.csv, movies.csv and tags.csv")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--users", type=int, default=2000, help="synthetic users")
    p.add_argument("--movies", type=int, default=1000, help="synthetic movies")
    p.add_argument("--late-users", type=float, default=0.0, help="synthetic late joiners")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tt-epochs", type=int, default=5)
    p.add_argument("--tt-max-examples", type=int, default=2_000_000)
    p.add_argument("--reference", default="popular,als", help="baselines to score alongside")
    p.add_argument("--only", help="comma-separated variant numbers to run, e.g. 1,2")
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    variants = VARIANTS
    if a.only:
        picks = [int(x) for x in a.only.split(",")]
        if any(not 1 <= i <= len(VARIANTS) for i in picks):
            raise SystemExit(f"--only takes numbers from 1 to {len(VARIANTS)}")
        variants = tuple(VARIANTS[i - 1] for i in picks)
    base = RunConfig(seed=a.seed, tt_epochs=a.tt_epochs, tt_max_examples=a.tt_max_examples)
    reference = tuple(m.strip() for m in a.reference.split(",") if m.strip())
    command = shlex.join(["python", "bench/tune_two_tower.py", *argv])
    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            spec = SyntheticSpec(
                users=a.users, movies=a.movies, seed=a.seed, late_fraction=a.late_users
            )
            write_synthetic(tmp, spec)
        data_summary, split_summary, cutoffs, rows = run(data, base, variants, reference)

    tuned = [(n, r) for n, r in rows if n.startswith("two-tower")]
    best_name, _ = max(tuned, key=lambda nr: nr[1].report.get("recall", 100))
    best = variants[[n for n, _ in tuned].index(best_name)]
    src_flags = (
        ["--data", a.data]
        if a.data
        else ["--synthetic", "--users", str(a.users), "--movies", str(a.movies)]
        + (["--late-users", str(a.late_users)] if a.late_users else [])
    )
    full = shlex.join(
        [
            "python",
            "bench/run_baselines.py",
            *src_flags,
            "--models",
            "popular,als,two_tower",
            *best.flags(),
        ]
    )
    new_users = rows[0][1].report.groups.get("new")
    section = "\n".join(
        [
            f"## {a.record or 'Two-tower settings, validation'}",
            "",
            f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
            "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
            f"- Command: `{command}`",
            "- Data: " + ", ".join(f"{v:,} {k}" for k, v in data_summary.items()),
            "- Splits: " + ", ".join(f"{v:,} {k}" for k, v in split_summary.items()),
            f"- Cutoffs: validation from {cutoffs[0]:%Y-%m-%d}, test from {cutoffs[1]:%Y-%m-%d}",
            f"- Fitted on train, scored on validation only. Two-tower: {a.tt_epochs} epochs, "
            f"{a.tt_max_examples:,} sampled examples, 64 dims, lr 0.001",
            (
                f"- Validation users: {rows[0][1].report.users:,}, of whom "
                f"{new_users.users:,} are new (no likes before the cutoff)"
                if new_users
                else "- Validation users: " + f"{rows[0][1].report.users:,}"
            ),
            "",
            table(rows),
            "",
            f"Best on validation Recall@100: {best_name}. To refit it on all the examples "
            f"and score it on test: `{full}`",
            "",
        ]
    )
    print(section)
    if a.record:
        append_results(a.results, section)
        print(f"appended to {a.results}")
    return section


if __name__ == "__main__":
    main()
