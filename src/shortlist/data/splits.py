"""Time-based train/validation/test splits, plus a held-out set of cold-start users.

A recommender is used on the future, so it is evaluated on the future too.
Everything before ``val_start`` is training data, ``[val_start, test_start)``
is validation and ``[test_start, test_end)`` is test. A random split would let
a model learn from ratings made after the ones it is asked to predict, which
inflates every metric.

A fraction of users is also set aside before the time split. Their ratings
appear in none of the three sets, so later steps can measure how well a model
does for someone it has never seen.

The splits keep every column of the ratings they are given (``userId``,
``movieId``, ``rating``, ``ts``), so the positive threshold can be applied
afterwards.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

SPLIT_NAMES = ("train", "val", "test", "cold_start")


class SplitError(ValueError):
    """Raised for a bad split configuration or a split that leaks."""


@dataclass(frozen=True)
class SplitConfig:
    val_start: datetime
    test_start: datetime
    # Ratings at or after test_end are dropped; None keeps them all.
    test_end: datetime | None = None
    cold_start_fraction: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("val_start", "test_start", "test_end"):
            value = getattr(self, name)
            if value is not None and value.tzinfo is None:
                raise SplitError(f"{name} must be timezone-aware, got {value}")
        if not self.val_start < self.test_start:
            raise SplitError("val_start must come before test_start")
        if self.test_end is not None and not self.test_start < self.test_end:
            raise SplitError("test_start must come before test_end")
        if not 0.0 <= self.cold_start_fraction < 1.0:
            raise SplitError(
                f"cold_start_fraction must be in [0, 1), got {self.cold_start_fraction}"
            )


@dataclass
class Splits:
    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame
    cold_start: pl.DataFrame
    config: SplitConfig

    @property
    def cold_users(self) -> pl.Series:
        return self.cold_start["userId"].unique().sort()

    def summary(self) -> dict[str, int]:
        counts = {name: getattr(self, name).height for name in SPLIT_NAMES}
        counts["cold_users"] = self.cold_users.len()
        return counts

    def validate(self) -> None:
        """Raise SplitError if any rating sits in the wrong set.

        Checks that each time window holds only ratings from inside it, that
        no cold-start user has a rating in train, val or test, and that no
        rating appears in two sets.
        """
        cfg = self.config
        windows = {
            "train": (None, cfg.val_start),
            "val": (cfg.val_start, cfg.test_start),
            "test": (cfg.test_start, cfg.test_end),
        }
        for name, (lo, hi) in windows.items():
            ts = getattr(self, name)["ts"]
            if ts.len() == 0:
                continue
            if lo is not None and ts.min() < lo:
                raise SplitError(f"{name} has a rating at {ts.min()}, before {lo}")
            if hi is not None and ts.max() >= hi:
                raise SplitError(f"{name} has a rating at {ts.max()}, not before {hi}")

        cold = self.cold_start.select("userId").unique()
        for name in ("train", "val", "test"):
            leaked = getattr(self, name).join(cold, on="userId", how="semi")
            if leaked.height:
                users = leaked["userId"].unique().sort().head(5).to_list()
                raise SplitError(f"cold-start users {users} have ratings in {name}")

        keys = ["userId", "movieId", "ts"]
        for i, a in enumerate(SPLIT_NAMES):
            for b in SPLIT_NAMES[i + 1 :]:
                both = getattr(self, a).select(keys).join(getattr(self, b).select(keys), on=keys)
                if both.height:
                    raise SplitError(f"{both.height} ratings are in both {a} and {b}")

    def save(self, out_dir: str | Path) -> None:
        """Write each set as Parquet plus the config as JSON."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in SPLIT_NAMES:
            getattr(self, name).write_parquet(out / f"{name}.parquet")
        cfg = self.config
        meta = {
            "val_start": cfg.val_start.isoformat(),
            "test_start": cfg.test_start.isoformat(),
            "test_end": cfg.test_end.isoformat() if cfg.test_end else None,
            "cold_start_fraction": cfg.cold_start_fraction,
            "seed": cfg.seed,
            "counts": self.summary(),
        }
        (out / "splits.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, in_dir: str | Path) -> Splits:
        d = Path(in_dir)
        meta = json.loads((d / "splits.json").read_text())
        cfg = SplitConfig(
            val_start=datetime.fromisoformat(meta["val_start"]),
            test_start=datetime.fromisoformat(meta["test_start"]),
            test_end=datetime.fromisoformat(meta["test_end"]) if meta["test_end"] else None,
            cold_start_fraction=meta["cold_start_fraction"],
            seed=meta["seed"],
        )
        frames = {name: pl.read_parquet(d / f"{name}.parquet") for name in SPLIT_NAMES}
        return cls(config=cfg, **frames)


def pick_cold_users(user_ids: pl.Series, fraction: float, seed: int) -> list[int]:
    """Choose ``round(fraction * users)`` users at random, repeatably.

    The choice depends only on the set of user ids and the seed, not on the
    order the ratings arrive in.
    """
    users = sorted(user_ids.unique().to_list())
    k = round(fraction * len(users))
    return sorted(random.Random(seed).sample(users, k))


def split_by_time(ratings: pl.DataFrame, config: SplitConfig) -> Splits:
    """Set aside cold-start users, then cut everyone else's ratings by time."""
    cold_ids = pl.Series(
        "userId",
        pick_cold_users(ratings["userId"], config.cold_start_fraction, config.seed),
        dtype=ratings.schema["userId"],
    )
    is_cold = pl.col("userId").is_in(cold_ids.implode())
    cold = ratings.filter(is_cold)
    warm = ratings.filter(~is_cold)

    ts = pl.col("ts")
    test = ts >= config.test_start
    if config.test_end is not None:
        test = test & (ts < config.test_end)
    splits = Splits(
        train=warm.filter(ts < config.val_start),
        val=warm.filter((ts >= config.val_start) & (ts < config.test_start)),
        test=warm.filter(test),
        cold_start=cold,
        config=config,
    )
    splits.validate()
    return splits


def cutoffs_at_quantiles(
    ratings: pl.DataFrame, val_quantile: float = 0.8, test_quantile: float = 0.9
) -> tuple[datetime, datetime]:
    """Pick ``val_start`` and ``test_start`` so the sets get roughly these shares.

    With the defaults, about 80% of ratings land in train, 10% in validation
    and 10% in test. Cutoffs are rounded down to the second.
    """
    if not 0.0 < val_quantile < test_quantile < 1.0:
        raise SplitError("need 0 < val_quantile < test_quantile < 1")
    if ratings.height == 0:
        raise SplitError("no ratings to split")
    seconds = ratings["ts"].dt.epoch("s")

    def at(q: float) -> datetime:
        return datetime.fromtimestamp(int(seconds.quantile(q, "lower")), tz=UTC)

    val_start, test_start = at(val_quantile), at(test_quantile)
    if not val_start < test_start:
        raise SplitError("the ratings span too little time to split at these quantiles")
    return val_start, test_start
