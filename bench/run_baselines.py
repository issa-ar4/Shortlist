"""Score the baselines on MovieLens (or synthetic data) and record the numbers.

    python bench/run_baselines.py --data data/raw/ml-32m --record "MovieLens 32M baselines"
    python bench/run_baselines.py --synthetic --users 2000 --movies 1000 --record "Synthetic"

Without ``--record`` it only prints. With it, the same table is appended to
``bench/RESULTS.md`` with the date, machine and the exact command.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from pathlib import Path

from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.runner import MODEL_NAMES, RunConfig, append_results, markdown, run

RESULTS = Path(__file__).with_name("RESULTS.md")


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="folder with ratings.csv, movies.csv and tags.csv")
    src.add_argument("--synthetic", action="store_true", help="generate a synthetic dataset")
    p.add_argument("--users", type=int, default=2000, help="synthetic users")
    p.add_argument("--movies", type=int, default=1000, help="synthetic movies")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models", default=",".join(MODEL_NAMES))
    p.add_argument("--als-factors", type=int, default=64)
    p.add_argument("--als-iterations", type=int, default=15)
    p.add_argument("--neighbors", type=int, default=100)
    p.add_argument("--record", metavar="TITLE", help="append the results to bench/RESULTS.md")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    a = parse(argv)
    config = RunConfig(
        seed=a.seed,
        als_factors=a.als_factors,
        als_iterations=a.als_iterations,
        neighbors=a.neighbors,
        models=tuple(m.strip() for m in a.models.split(",") if m.strip()),
    )
    title = a.record or "Baselines"
    command = shlex.join(["python", "bench/run_baselines.py", *argv])
    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            write_synthetic(tmp, SyntheticSpec(users=a.users, movies=a.movies, seed=a.seed))
        section = markdown(run(data, config), title, command)
    print(section)
    if a.record:
        append_results(a.results, section)
        print(f"appended to {a.results}")
    return section


if __name__ == "__main__":
    main()
