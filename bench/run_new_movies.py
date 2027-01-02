"""Score recommendations of new movies, known only by their genres, tags and year.

    python bench/run_new_movies.py --synthetic
    python bench/run_new_movies.py --data data/raw/ml-32m --mode first_rated_in_test \\
        --record "New movies, MovieLens 32M"

See ``shortlist/eval/new_movies.py`` for the setup. Three two-tower models
are compared with the random order and a genre-affinity heuristic: one that
encodes a new movie from its content alone (the default) with and without
id dropout in training, and one that keeps the new movie's own never-trained
id embedding, to show what content-only encoding is worth.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.new_movies import (
    NEW_MOVIE_MODES,
    GenreAffinity,
    evaluate_new_movies,
    new_movie_ids,
    new_movie_table,
    new_movie_task,
)
from shortlist.eval.runner import append_results, machine
from shortlist.retrieval import ExampleConfig, TowerConfig, TrainConfig, TwoTowerRecommender

RESULTS = Path(__file__).with_name("RESULTS.md")


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--users", type=int, default=2000, help="synthetic users")
    p.add_argument("--movies", type=int, default=1000, help="synthetic movies")
    p.add_argument("--mode", choices=NEW_MOVIE_MODES, default="held_out")
    p.add_argument("--fraction", type=float, default=0.1, help="share of movies held out")
    p.add_argument("--id-dropout", type=float, default=0.3)
    p.add_argument("--tt-epochs", type=int, default=5)
    p.add_argument("--tt-max-examples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    command = shlex.join(["python", "bench/run_new_movies.py", *argv])
    log = lambda m: print(m, file=sys.stderr)  # noqa: E731

    with tempfile.TemporaryDirectory() as tmp:
        data = a.data
        if a.synthetic:
            data = tmp
            write_synthetic(tmp, SyntheticSpec(users=a.users, movies=a.movies, seed=a.seed))
        ml = load_movielens(data)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start, seed=a.seed))
    new = new_movie_ids(ml.ratings, a.mode, test_start, a.fraction, a.seed)
    task = new_movie_task(pl.concat([splits.train, splits.val]), splits.test, new)

    def two_tower(dropout: float, unrated: str) -> TwoTowerRecommender:
        log(f"fitting two-tower, id dropout {dropout}, new movies by {unrated}")
        return TwoTowerRecommender(
            ml.movies,
            ml.tags,
            TowerConfig(item_bias=True, id_dropout=dropout, seed=a.seed),
            TrainConfig(epochs=a.tt_epochs, seed=a.seed),
            ExampleConfig(target_horizon=10, max_examples=a.tt_max_examples, seed=a.seed),
            log=log,
            unrated_movies=unrated,
        ).fit(task.history)

    genre = GenreAffinity(ml.movies).fit(task.history)
    models = {
        "two-tower, own untrained id": two_tower(0.0, "id"),
        "two-tower, content only": two_tower(0.0, "content"),
        f"two-tower, content only, id dropout {a.id_dropout}": two_tower(a.id_dropout, "content"),
    }
    scorers = {"genre affinity": genre.score}
    scorers |= {
        name: (lambda u, m, r=rec: r.score_movies(u, m).tolist()) for name, rec in models.items()
    }
    rows = evaluate_new_movies(scorers, task)

    how = (
        f"{a.fraction:.0%} of movies held out at random, all their ratings removed"
        if a.mode == "held_out"
        else f"movies first rated on or after {test_start:%Y-%m-%d}"
    )
    lines = [
        f"## {a.record or 'New movies'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        "- Data: " + ", ".join(f"{v:,} {k}" for k, v in ml.summary().items()),
        f"- New movies: {len(task.new_movies):,} ({how}). Models fitted on train and validation "
        f"without them. {rows[0].users:,} users with a history there liked one in the test "
        f"period; each gets every new movie ranked.",
        "",
        new_movie_table(rows),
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
