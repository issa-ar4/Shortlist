from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from shortlist.data.load import load_movielens
from shortlist.data.splits import (
    SplitConfig,
    SplitError,
    Splits,
    cutoffs_at_quantiles,
    pick_cold_users,
    split_by_time,
)
from shortlist.data.synthetic import SyntheticSpec, write_synthetic


@pytest.fixture(scope="module")
def ratings(tmp_path_factory):
    d = tmp_path_factory.mktemp("ml")
    write_synthetic(d, SyntheticSpec(users=150, movies=200, seed=5))
    return load_movielens(d).ratings


@pytest.fixture(scope="module")
def splits(ratings):
    val_start, test_start = cutoffs_at_quantiles(ratings)
    return split_by_time(ratings, SplitConfig(val_start, test_start, cold_start_fraction=0.1))


def day(n: int) -> datetime:
    return datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=n)


def tiny() -> pl.DataFrame:
    """Four users, each rating on days 0, 10, 20 and 30."""
    rows = [(u, m, 4.0, day(d)) for u in range(1, 5) for m, d in enumerate([0, 10, 20, 30])]
    return pl.DataFrame(
        rows,
        schema={
            "userId": pl.Int32,
            "movieId": pl.Int32,
            "rating": pl.Float32,
            "ts": pl.Datetime("us", "UTC"),
        },
        orient="row",
    )


# Leak tests: these are the guarantees the rest of the project relies on.


def test_no_rating_crosses_a_cutoff(splits):
    cfg = splits.config
    assert splits.train["ts"].max() < cfg.val_start
    assert splits.val["ts"].min() >= cfg.val_start
    assert splits.val["ts"].max() < cfg.test_start
    assert splits.test["ts"].min() >= cfg.test_start


def test_cold_users_appear_nowhere_else(splits):
    cold = set(splits.cold_users.to_list())
    assert cold
    for name in ("train", "val", "test"):
        assert cold.isdisjoint(getattr(splits, name)["userId"].to_list()), name


def test_every_rating_lands_in_exactly_one_set(ratings, splits):
    parts = pl.concat([splits.train, splits.val, splits.test, splits.cold_start])
    assert parts.height == ratings.height
    assert parts.sort(parts.columns).equals(ratings.sort(ratings.columns))


def test_validate_catches_a_future_rating_in_train(splits):
    leaky = Splits(
        train=pl.concat([splits.train, splits.test.head(1)]),
        val=splits.val,
        test=splits.test.slice(1),
        cold_start=splits.cold_start,
        config=splits.config,
    )
    with pytest.raises(SplitError, match="train has a rating"):
        leaky.validate()


def test_validate_catches_a_cold_user_in_train(splits):
    leaky = Splits(
        train=pl.concat(
            [splits.train, splits.cold_start.filter(pl.col("ts") < splits.config.val_start).head(1)]
        ),
        val=splits.val,
        test=splits.test,
        cold_start=splits.cold_start,
        config=splits.config,
    )
    with pytest.raises(SplitError, match="cold-start users"):
        leaky.validate()


def test_validate_catches_a_duplicated_rating(splits):
    row = splits.val.head(1)
    leaky = Splits(
        train=splits.train,
        val=splits.val,
        test=pl.concat([splits.test, row]),
        cold_start=splits.cold_start,
        config=splits.config,
    )
    with pytest.raises(SplitError):
        leaky.validate()


# Behaviour


def test_boundaries_are_half_open():
    cfg = SplitConfig(val_start=day(10), test_start=day(20), cold_start_fraction=0.0)
    s = split_by_time(tiny(), cfg)
    assert s.train["ts"].unique().to_list() == [day(0)]
    assert s.val["ts"].unique().to_list() == [day(10)]
    assert sorted(s.test["ts"].unique().to_list()) == [day(20), day(30)]
    assert s.cold_start.height == 0


def test_test_end_drops_later_ratings():
    cfg = SplitConfig(day(10), day(20), test_end=day(30), cold_start_fraction=0.0)
    s = split_by_time(tiny(), cfg)
    assert s.test["ts"].unique().to_list() == [day(20)]
    assert s.summary() == {"train": 4, "val": 4, "test": 4, "cold_start": 0, "cold_users": 0}


def test_cold_users_take_their_whole_history():
    s = split_by_time(tiny(), SplitConfig(day(10), day(20), cold_start_fraction=0.25))
    assert s.cold_users.len() == 1
    assert s.cold_start.height == 4


def test_cold_pick_is_repeatable_and_ignores_order():
    ids = pl.Series(list(range(100)))
    a = pick_cold_users(ids, 0.1, seed=7)
    assert len(a) == 10
    assert a == pick_cold_users(ids.reverse(), 0.1, seed=7)
    assert a == pick_cold_users(pl.concat([ids, ids]), 0.1, seed=7)
    assert a != pick_cold_users(ids, 0.1, seed=8)


def test_quantile_cutoffs_give_roughly_the_asked_shares(ratings, splits):
    warm = ratings.height - splits.cold_start.height
    assert splits.train.height / warm == pytest.approx(0.8, abs=0.05)
    assert splits.val.height / warm == pytest.approx(0.1, abs=0.05)
    assert splits.test.height / warm == pytest.approx(0.1, abs=0.05)


def test_save_and_load_round_trip(tmp_path, splits):
    splits.save(tmp_path / "splits")
    back = Splits.load(tmp_path / "splits")
    assert back.config == splits.config
    for name in ("train", "val", "test", "cold_start"):
        assert getattr(back, name).equals(getattr(splits, name)), name
    back.validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"val_start": day(5), "test_start": day(5)},
        {"val_start": day(5), "test_start": day(1)},
        {"val_start": day(1), "test_start": day(5), "test_end": day(5)},
        {"val_start": day(1), "test_start": day(5), "cold_start_fraction": 1.0},
        {"val_start": day(1), "test_start": day(5), "cold_start_fraction": -0.1},
        {"val_start": datetime(2020, 1, 1), "test_start": day(5)},
    ],
)
def test_bad_config_is_rejected(kwargs):
    with pytest.raises(SplitError):
        SplitConfig(**kwargs)


def test_bad_quantiles_are_rejected(ratings):
    with pytest.raises(SplitError):
        cutoffs_at_quantiles(ratings, 0.9, 0.8)
    with pytest.raises(SplitError):
        cutoffs_at_quantiles(ratings.head(0))


def test_late_joiners_are_new_at_the_cutoff(tmp_path):
    from shortlist.data.load import load_movielens
    from shortlist.data.synthetic import SyntheticSpec, write_synthetic

    write_synthetic(tmp_path / "a", SyntheticSpec(users=100, movies=50))
    write_synthetic(tmp_path / "b", SyntheticSpec(users=100, movies=50, late_fraction=0.0))
    assert (tmp_path / "a" / "ratings.csv").read_bytes() == (
        tmp_path / "b" / "ratings.csv"
    ).read_bytes()  # the default data is unchanged
    write_synthetic(tmp_path / "c", SyntheticSpec(users=300, movies=50, late_fraction=0.5))
    ratings = load_movielens(tmp_path / "c").ratings
    from shortlist.data.synthetic import START, YEAR

    last_fifth = datetime.fromtimestamp(START + 8 * YEAR, UTC)
    first = ratings.group_by("userId").agg(pl.col("ts").min())
    late = first.filter(pl.col("ts") >= last_fifth).height
    # About half the users join in the last fifth of the ten years.
    assert 0.3 * first.height < late < 0.7 * first.height
