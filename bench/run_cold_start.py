"""Score the models on new users, known only by their first few ratings.

    python bench/run_cold_start.py --synthetic
    python bench/run_cold_start.py --data data/raw/ml-32m --record "Cold-start users, MovieLens 32M"

Every model is fitted on the training period, which holds none of the
cold-start users, and then handed each cold user's first 1, 3, 5 and 10
ratings. See ``shortlist/eval/cold_start.py`` for how they are judged.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.cold_start import cold_start_table, cold_users, evaluate_cold_start
from shortlist.eval.runner import MODEL_NAMES, RunConfig, append_results, build_model, machine

RESULTS = Path(__file__).with_name("RESULTS.md")


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--users", type=int, default=2000, help="synthetic users")
    p.add_argument("--movies", type=int, default=1000, help="synthetic movies")
    p.add_argument("--models", default=",".join(MODEL_NAMES), help=f"any of {MODEL_NAMES}")
    p.add_argument("--givens", default="1,3,5,10")
    p.add_argument("--tt-epochs", type=int, default=5)
    p.add_argument("--tt-max-examples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    command = shlex.join(["python", "bench/run_cold_start.py", *argv])
    givens = [int(g) for g in a.givens.split(",")]
    names = a.models.split(",")
    log = lambda m: print(m, file=sys.stderr)  # noqa: E731
    config = RunConfig(seed=a.seed, tt_epochs=a.tt_epochs, tt_max_examples=a.tt_max_examples)

    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            write_synthetic(tmp, SyntheticSpec(users=a.users, movies=a.movies, seed=a.seed))
        ml = load_movielens(data)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start, seed=a.seed))
    users = cold_users(splits.cold_start, givens, before=val_start)
    models = {}
    for name in names:
        log(f"fitting {name}")
        models[name] = build_model(name, config, ml, log).fit(splits.train)
    rows = evaluate_cold_start(models, users, givens, log=log)

    lines = [
        f"## {a.record or 'Cold-start users'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        "- Data: " + ", ".join(f"{v:,} {k}" for k, v in ml.summary().items()),
        f"- Models fitted on train (before {val_start:%Y-%m-%d}). {len(users):,} cold-start "
        f"users, none of them in train, with a like after their first {max(givens)} ratings; "
        f"only their ratings before {val_start:%Y-%m-%d} are used.",
        "",
        cold_start_table(rows),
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
