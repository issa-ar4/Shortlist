"""Write a small synthetic dataset in MovieLens's file format.

Tests and quick local runs use this instead of the real 32M download. The
data has the same columns and quirks as MovieLens (titles with a year in
brackets, pipe-separated genres, "(no genres listed)", Unix timestamps) and a
few deliberately bad rows that cleaning must remove. Users prefer one genre,
so there is a real signal for models to find.

Users join at random times in the first half of the span. With
``late_fraction`` above 0, that share of users joins in the last fifth
instead, so they have no ratings before the validation or test cutoff: the
new-user case that dominates MovieLens's later years.

Usage::

    python -m shortlist.data.synthetic --out data/synthetic
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi", "Animation", "Thriller"]
START = 1_200_000_000  # 2008-01-10, in Unix seconds
YEAR = 365 * 24 * 3600


@dataclass(frozen=True)
class SyntheticSpec:
    users: int = 200
    movies: int = 300
    ratings_per_user: tuple[int, int] = (10, 60)
    years: int = 10
    seed: int = 0
    late_fraction: float = 0.0  # share of users who join in the last fifth of the span


@dataclass(frozen=True)
class Planted:
    """Bad rows written on purpose, so tests know what cleaning should remove."""

    duplicate_pairs: int
    unknown_movie_ratings: int
    off_scale_ratings: int


def write_synthetic(out_dir: str | Path, spec: SyntheticSpec = SyntheticSpec()) -> Planted:
    rng = random.Random(spec.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    movie_genres: dict[int, list[str]] = {}
    with (out / "movies.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        for m in range(1, spec.movies + 1):
            genres = rng.sample(GENRES, rng.randint(1, 3)) if m % 50 else []
            movie_genres[m] = genres
            title = f"Movie {m}, The"
            if m % 37:  # a few titles have no year, as in the real file
                title += f" ({rng.randint(1950, 2023)})"
            w.writerow([m, title, "|".join(genres) or "(no genres listed)"])

    with_genre = {g: [m for m, gs in movie_genres.items() if g in gs] for g in GENRES}
    rows: list[tuple[int, int, float, int]] = []
    span = spec.years * YEAR
    for u in range(1, spec.users + 1):
        fav = rng.choice(GENRES)
        joined = START + rng.randrange(span // 2)
        if spec.late_fraction and rng.random() < spec.late_fraction:
            joined = START + span - span // 5 + rng.randrange(span // 5)
        n = rng.randint(*spec.ratings_per_user)
        seen: set[int] = set()
        for _ in range(n):
            liked = rng.random() < 0.6 and with_genre[fav]
            m = rng.choice(with_genre[fav]) if liked else rng.randint(1, spec.movies)
            if m in seen:
                continue
            seen.add(m)
            base = 4.0 if fav in movie_genres[m] else 2.5
            rating = min(5.0, max(0.5, round((base + rng.gauss(0, 0.8)) * 2) / 2))
            ts = joined + rng.randrange(START + span - joined)
            rows.append((u, m, rating, ts))

    # Planted problems: re-ratings, a movie id missing from movies.csv, and
    # ratings off the half-star scale.
    dupes = rng.sample(rows, 5)
    for u, m, _, ts in dupes:
        rows.append((u, m, 5.0, ts + 3600))
    unknown = [(1, spec.movies + 999, 4.0, START + 10), (2, spec.movies + 1000, 3.0, START + 20)]
    off_scale = [(3, 1, 4.25, START + 30), (4, 2, 0.0, START + 40), (5, 3, 6.0, START + 50)]
    rows += unknown + off_scale
    rng.shuffle(rows)

    with (out / "ratings.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        w.writerows(rows)

    with (out / "tags.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "tag", "timestamp"])
        for u, m, _, ts in rng.sample(rows[:500], 40):
            if m in movie_genres:
                tag = rng.choice(["Classic", " twist ending", "funny", "dark", "visually stunning"])
                w.writerow([u, m, tag, ts + 60])
        w.writerow([1, 1, "", START])  # empty tag

    return Planted(
        duplicate_pairs=len({(u, m) for u, m, _, _ in dupes}),
        unknown_movie_ratings=len(unknown),
        off_scale_ratings=len(off_scale),
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--users", type=int, default=SyntheticSpec.users)
    p.add_argument("--movies", type=int, default=SyntheticSpec.movies)
    p.add_argument("--seed", type=int, default=SyntheticSpec.seed)
    a = p.parse_args(argv)
    write_synthetic(a.out, SyntheticSpec(users=a.users, movies=a.movies, seed=a.seed))
    print(f"wrote {a.out}/movies.csv, ratings.csv and tags.csv")


if __name__ == "__main__":
    main()
