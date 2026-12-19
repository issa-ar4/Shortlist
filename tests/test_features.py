from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from shortlist.data.features import (
    FeatureConfig,
    FeatureError,
    FeatureTables,
    build_features,
    check_no_leak,
    features_from_splits,
    tag_vocabulary,
)
from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.harness import item_popularity

UTC_TS = pl.Datetime("us", "UTC")


def day(n: int) -> datetime:
    return datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=n)


CUTOFF = day(100)


def ratings_df(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"userId": pl.Int32, "movieId": pl.Int32, "rating": pl.Float32, "ts": UTC_TS},
        orient="row",
    )


def tags_df(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"userId": pl.Int32, "movieId": pl.Int32, "tag": pl.String, "ts": UTC_TS},
        orient="row",
    )


MOVIES = pl.DataFrame(
    {
        "movieId": [10, 20, 30, 40],
        "title": ["A", "B", "C", "D"],
        "year": [1999, 2005, None, 2020],
        "genres": [["Drama"], ["Comedy", "Drama"], [], ["Horror"]],
    },
    schema={
        "movieId": pl.Int32,
        "title": pl.String,
        "year": pl.Int16,
        "genres": pl.List(pl.String),
    },
)

# User 1 likes 10 then 20, dislikes 30. User 2 likes 20. After the cutoff,
# user 1 likes 30 and user 3 appears; neither may show up in the features.
RATINGS = ratings_df(
    [
        (1, 10, 5.0, day(1)),
        (1, 30, 2.0, day(2)),
        (1, 20, 4.0, day(3)),
        (2, 20, 4.5, day(5)),
        (2, 10, 3.0, day(6)),
        (1, 40, 5.0, day(100)),  # exactly at the cutoff: future
        (3, 40, 5.0, day(150)),
    ]
)
TAGS = tags_df(
    [
        (1, 10, "slow", day(1)),
        (2, 10, "slow", day(6)),
        (2, 20, "funny", day(5)),
        (1, 20, "funny", day(4)),
        (1, 20, "quirky", day(4)),  # one user only: below min_tag_users
        (3, 40, "scary", day(150)),  # future
        (3, 10, "slow", day(150)),  # future
    ]
)


@pytest.fixture
def tables() -> FeatureTables:
    return build_features(RATINGS, MOVIES, TAGS, FeatureConfig(cutoff=CUTOFF))


def row(df: pl.DataFrame, key: str, value: int) -> dict:
    return df.filter(pl.col(key) == value).row(0, named=True)


def test_user_histories_by_hand(tables):
    assert tables.users["userId"].to_list() == [1, 2]
    u1 = row(tables.users, "userId", 1)
    assert u1["history"] == [10, 20]
    assert u1["history_ts"] == [day(1), day(3)]
    assert (u1["n_ratings"], u1["n_positives"]) == (3, 2)
    assert u1["mean_rating"] == pytest.approx(11 / 3)
    assert u1["last_ts"] == day(3)
    assert row(tables.users, "userId", 2)["history"] == [20]


def test_item_features_by_hand(tables):
    items = tables.items
    assert items["movieId"].to_list() == [10, 20, 30, 40]
    m10, m20, m30, m40 = (row(items, "movieId", m) for m in (10, 20, 30, 40))
    assert (m10["n_ratings"], m10["n_positives"], m10["popularity"]) == (2, 1, 0.5)
    assert (m20["n_positives"], m20["popularity"]) == (2, 1.0)
    assert m30["n_positives"] == 0 and m30["year"] is None and m30["genres"] == []
    # Movie 40 was only rated after the cutoff: it keeps its content features
    # and gets no counts, exactly like a new release.
    assert (m40["n_ratings"], m40["n_positives"], m40["popularity"]) == (0, 0, 0.0)
    assert m40["mean_rating"] is None
    assert m40["year"] == 2020 and m40["genres"] == ["Horror"]
    assert m40["tags"] == []
    assert m10["tags"] == ["slow"]
    assert m20["tags"] == ["funny"]


def test_vocabularies(tables):
    assert tables.genre_vocab == ["Comedy", "Drama", "Horror"]
    # "scary" is in the future, "quirky" was used by one user only.
    assert tables.tag_vocab == ["funny", "slow"]


def test_history_keeps_the_newest():
    rows = [(1, m, 5.0, day(m)) for m in range(1, 8)]
    t = build_features(ratings_df(rows), MOVIES, tags_df([]), FeatureConfig(CUTOFF, history_len=3))
    assert row(t.users, "userId", 1)["history"] == [5, 6, 7]


def test_ties_on_time_are_ordered_by_movie():
    rows = [(1, 30, 5.0, day(1)), (1, 10, 5.0, day(1)), (1, 20, 5.0, day(1))]
    t = build_features(ratings_df(rows), MOVIES, tags_df([]), FeatureConfig(CUTOFF))
    assert row(t.users, "userId", 1)["history"] == [10, 20, 30]


def test_top_tags_per_movie_most_used_first():
    rows = [(u, 10, 4.0, day(1)) for u in range(1, 6)]
    tag_rows = [(u, 10, "a", day(2)) for u in range(1, 4)]
    tag_rows += [(u, 10, "b", day(2)) for u in range(1, 6)]
    tag_rows += [(u, 10, "c", day(2)) for u in range(1, 3)]
    cfg = FeatureConfig(CUTOFF, top_tags=2)
    t = build_features(ratings_df(rows), MOVIES, tags_df(tag_rows), cfg)
    assert row(t.items, "movieId", 10)["tags"] == ["b", "a"]
    assert t.tag_vocab == ["b", "a", "c"]


def test_tag_vocabulary_counts_distinct_users():
    tags = tags_df([(1, 10, "x", day(1)), (1, 20, "x", day(2)), (2, 10, "y", day(1))])
    assert tag_vocabulary(tags, 2) == []
    assert tag_vocabulary(tags, 1) == ["x", "y"]


# --- Leak tests: nothing at or after the cutoff, and no cold-start user. ---


def test_future_rows_change_nothing(tables):
    future = ratings_df([(1, 10, 1.0, day(200)), (2, 40, 5.0, day(101)), (9, 20, 5.0, day(300))])
    future_tags = tags_df([(1, 10, "spoiler", day(120)), (2, 20, "spoiler", day(130))])
    more = build_features(
        pl.concat([RATINGS, future]),
        MOVIES,
        pl.concat([TAGS, future_tags]),
        FeatureConfig(cutoff=CUTOFF),
    )
    assert more.users.equals(tables.users)
    assert more.items.equals(tables.items)
    assert more.tag_vocab == tables.tag_vocab


def test_excluded_users_leave_no_trace():
    cold = pl.Series("userId", [2], dtype=pl.Int32)
    t = build_features(RATINGS, MOVIES, TAGS, FeatureConfig(CUTOFF, min_tag_users=1), cold)
    assert t.users["userId"].to_list() == [1]
    m20 = row(t.items, "movieId", 20)
    assert (m20["n_ratings"], m20["n_positives"], m20["popularity"]) == (1, 1, 1.0)
    # User 2's "funny" and "slow" tags are gone; user 1's remain.
    assert row(t.items, "movieId", 10)["tags"] == ["slow"]
    assert sorted(t.tag_vocab) == ["funny", "quirky", "slow"]


def test_tags_from_users_without_training_ratings_are_ignored():
    tags = pl.concat([TAGS, tags_df([(7, 30, "mystery", day(10)), (8, 30, "mystery", day(11))])])
    t = build_features(RATINGS, MOVIES, tags, FeatureConfig(CUTOFF))
    assert "mystery" not in t.tag_vocab


def test_check_no_leak_catches_a_future_history(tables):
    bad = tables.users.with_columns(
        pl.when(pl.col("userId") == 1)
        .then(pl.lit([day(1), day(100)], dtype=pl.List(UTC_TS)))
        .otherwise(pl.col("history_ts"))
        .alias("history_ts")
    )
    with pytest.raises(FeatureError, match="history"):
        check_no_leak(FeatureTables(bad, tables.items, [], [], tables.config))
    late = tables.users.with_columns(pl.lit(day(101)).cast(UTC_TS).alias("last_ts"))
    with pytest.raises(FeatureError, match="last rating"):
        check_no_leak(FeatureTables(late, tables.items, [], [], tables.config))


@pytest.mark.parametrize("changes", [{"history_len": 0}, {"top_tags": -1}, {"min_tag_users": 0}])
def test_bad_config_is_refused(changes):
    with pytest.raises(ValueError):
        build_features(RATINGS, MOVIES, TAGS, FeatureConfig(CUTOFF, **changes))


# --- On the synthetic dataset, through the real splits. ---


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    d = tmp_path_factory.mktemp("ml")
    write_synthetic(d, SyntheticSpec(users=150, movies=200, seed=5))
    ml = load_movielens(d)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start, cold_start_fraction=0.1))
    return ml, splits


def test_from_splits_uses_train_and_skips_cold_users(synthetic):
    ml, splits = synthetic
    t = features_from_splits(splits, ml.movies, ml.tags)
    assert t.config.cutoff == splits.config.val_start
    assert set(t.users["userId"].to_list()) == set(splits.train["userId"].unique().to_list())
    assert not set(t.users["userId"].to_list()) & set(splits.cold_users.to_list())
    assert t.items.height == ml.movies.height
    check_no_leak(t)


def test_from_splits_matches_all_ratings_cut_at_the_same_time(synthetic):
    ml, splits = synthetic
    from_train = features_from_splits(splits, ml.movies, ml.tags)
    from_all = build_features(
        ml.ratings, ml.movies, ml.tags, from_train.config, exclude_users=splits.cold_users
    )
    assert from_all.users.equals(from_train.users)
    assert from_all.items.equals(from_train.items)


def test_popularity_agrees_with_the_harness(synthetic):
    ml, splits = synthetic
    t = features_from_splits(splits, ml.movies, ml.tags)
    want = item_popularity(splits.train)
    got = {m: p for m, p in t.items.select("movieId", "popularity").iter_rows() if p > 0}
    assert got.keys() == want.keys()
    for m, p in want.items():
        assert got[m] == pytest.approx(p)


def test_histories_are_positive_and_in_order(synthetic):
    ml, splits = synthetic
    t = features_from_splits(splits, ml.movies, ml.tags, history_len=5)
    liked = {
        (u, m)
        for u, m in splits.train.filter(pl.col("rating") >= 4.0)
        .select("userId", "movieId")
        .iter_rows()
    }
    for u, hist, ts in t.users.select("userId", "history", "history_ts").iter_rows():
        assert len(hist) <= 5 and len(hist) == len(ts)
        assert ts == sorted(ts)
        assert all((u, m) in liked for m in hist)


def test_save_and_load_round_trip(tables, tmp_path):
    tables.save(tmp_path)
    back = FeatureTables.load(tmp_path)
    assert back.users.equals(tables.users)
    assert back.items.equals(tables.items)
    assert (back.genre_vocab, back.tag_vocab, back.config) == (
        tables.genre_vocab,
        tables.tag_vocab,
        tables.config,
    )
