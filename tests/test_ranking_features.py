import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from shortlist.data.features import FeatureConfig, build_features
from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.ranking import (
    FEATURES,
    attach_labels,
    candidate_recall,
    genre_profiles,
    ranking_features,
    retrieve_candidates,
)
from shortlist.retrieval import TowerConfig, TrainConfig, TwoTowerRecommender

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


MOVIES = pl.DataFrame(
    {
        "movieId": [10, 20, 30, 40, 50],
        "title": ["A", "B", "C", "D", "E"],
        "year": [1999, 2005, None, 2020, 2010],
        "genres": [["Drama"], ["Comedy", "Drama"], [], ["Horror"], ["Comedy"]],
    },
    schema={
        "movieId": pl.Int32,
        "title": pl.String,
        "year": pl.Int16,
        "genres": pl.List(pl.String),
    },
)
TAGS = pl.DataFrame(
    schema={"userId": pl.Int32, "movieId": pl.Int32, "tag": pl.String, "ts": UTC_TS}
)

# User 1 likes 10 (Drama), 20 (Comedy, Drama) and 40 (Horror), dislikes 50.
# User 2 likes 50 (Comedy) only. Every rating is before the cutoff, except
# one of user 1's, which no feature may see.
RATINGS = ratings_df(
    [
        (1, 10, 5.0, day(10)),
        (1, 20, 4.0, day(20)),
        (1, 50, 2.0, day(30)),
        (1, 40, 4.5, day(90)),
        (2, 50, 4.0, day(50)),
        (1, 30, 5.0, day(150)),  # after the cutoff
    ]
)


@pytest.fixture
def tables():
    before = RATINGS.filter(pl.col("ts") < CUTOFF)
    return build_features(before, MOVIES, TAGS, FeatureConfig(cutoff=CUTOFF))


def candidates(rows):
    return pl.DataFrame(
        rows,
        schema={
            "userId": pl.Int64,
            "movieId": pl.Int64,
            "retrieval_score": pl.Float64,
            "retrieval_rank": pl.Float64,
        },
        orient="row",
    )


def test_genre_profiles_by_hand():
    prof = genre_profiles(RATINGS, MOVIES, CUTOFF, recent=2)
    got = {
        (r["userId"], r["genre"]): (r["share"], r["recent_share"])
        for r in prof.iter_rows(named=True)
    }
    # User 1's three likes: Drama in two, Comedy in one, Horror in one. The
    # last two likes are 20 and 40.
    assert got[(1, "Drama")] == pytest.approx((2 / 3, 1 / 2))
    assert got[(1, "Comedy")] == pytest.approx((1 / 3, 1 / 2))
    assert got[(1, "Horror")] == pytest.approx((1 / 3, 1 / 2))
    assert got[(2, "Comedy")] == pytest.approx((1.0, 1.0))
    assert len(got) == 4  # the 5.0 for movie 30 after the cutoff counts nowhere


def test_features_by_hand(tables):
    cands = candidates([(1, 30, 2.5, 1), (1, 50, 1.5, 2), (2, 20, 0.7, 1), (3, 10, 0.1, 1)])
    f = ranking_features(cands, tables, RATINGS, CUTOFF, recent=2)
    assert f.columns == ["userId", "movieId", *FEATURES]
    assert f.select("userId", "movieId").rows() == [(1, 30), (1, 50), (2, 20), (3, 10)]
    rows = {(r["userId"], r["movieId"]): r for r in f.iter_rows(named=True)}

    a = rows[(1, 50)]  # a Comedy user 1 rated 2.0
    assert a["retrieval_score"] == 1.5 and a["retrieval_rank"] == 2
    assert a["item_log_ratings"] == pytest.approx(math.log1p(2))
    assert a["item_log_likes"] == pytest.approx(math.log1p(1))
    assert a["item_mean_rating"] == pytest.approx(3.0)
    assert a["item_popularity"] == pytest.approx(1 / 2)  # one of two users liked it
    assert a["item_age_years"] == 10.0 and a["item_genres"] == 1.0
    assert a["user_log_ratings"] == pytest.approx(math.log1p(4))
    assert a["user_log_likes"] == pytest.approx(math.log1p(3))
    assert a["user_mean_rating"] == pytest.approx((5 + 4 + 2 + 4.5) / 4)
    assert a["user_days_since_rating"] == pytest.approx(10.0)
    assert a["user_days_since_like"] == pytest.approx(10.0)
    assert a["genre_affinity_mean"] == pytest.approx(1 / 3)
    assert a["recent_genre_affinity_max"] == pytest.approx(1 / 2)
    assert a["rating_gap"] == pytest.approx(3.0 - (5 + 4 + 2 + 4.5) / 4)

    b = rows[(1, 30)]  # no genres, no year, nobody rated it before the cutoff
    assert math.isnan(b["item_age_years"]) and math.isnan(b["item_mean_rating"])
    assert b["item_log_ratings"] == 0.0 and math.isnan(b["genre_affinity_mean"])

    c = rows[(2, 20)]  # Comedy and Drama for a Comedy-only user
    assert c["genre_affinity_mean"] == pytest.approx(0.5) and c["genre_affinity_max"] == 1.0

    d = rows[(3, 10)]  # a user with nothing before the cutoff
    assert d["user_log_ratings"] == 0.0 and math.isnan(d["user_mean_rating"])
    assert math.isnan(d["user_days_since_rating"]) and d["genre_affinity_max"] == 0.0


def test_ratings_after_the_cutoff_change_nothing(tables):
    cands = candidates([(1, 10, 1.0, 1), (1, 20, 0.5, 2), (2, 40, 0.2, 1)])
    base = ranking_features(cands, tables, RATINGS, CUTOFF)
    future = ratings_df([(1, 40, 1.0, day(101)), (2, 20, 5.0, day(300)), (9, 10, 5.0, day(120))])
    more = ranking_features(cands, tables, pl.concat([RATINGS, future]), CUTOFF)
    assert base.equals(more)


def test_labels_and_candidate_recall():
    cands = candidates([(1, 10, 1, 1), (1, 20, 1, 2), (2, 30, 1, 1)])
    feats = cands.select("userId", "movieId")
    evals = ratings_df(
        [
            (1, 20, 4.5, day(120)),
            (1, 40, 5.0, day(121)),
            (1, 10, 1.0, day(122)),
            (2, 30, 4.0, day(130)),
        ]
    )
    labelled = attach_labels(feats, evals)
    assert labelled["label"].to_list() == [0, 1, 1]
    # User 1 liked 20 and 40 and only 20 was a candidate; user 2's one like was.
    assert candidate_recall(cands, evals) == pytest.approx((1 / 2 + 1) / 2)


def test_candidates_from_the_two_tower_model(tmp_path):
    write_synthetic(tmp_path, SyntheticSpec(users=150, movies=120))
    ml = load_movielens(tmp_path)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start))
    rec = TwoTowerRecommender(
        ml.movies,
        ml.tags,
        TowerConfig(dim=16, id_dim=16, feature_dim=4, hidden=32, history_len=10),
        TrainConfig(epochs=1, batch_size=128),
    ).fit(splits.train)
    users = sorted(set(splits.val["userId"].to_list()))[:20]
    cands = retrieve_candidates(rec, users, 30)
    assert cands.group_by("userId").len()["len"].max() == 30
    for user, group in cands.group_by("userId"):
        scores = group["retrieval_score"].to_list()
        assert scores == sorted(scores, reverse=True)
        assert not set(group["movieId"].to_list()) & rec.seen.get(user[0], set())
    # Scored candidates are the same movies as plain recommendations.
    plain = rec.recommend(users, 30)
    for user in users:
        assert cands.filter(pl.col("userId") == user)["movieId"].to_list() == plain[user]
    cutoff = splits.train["ts"].max() + timedelta(microseconds=1)
    f = ranking_features(cands, rec.tables, splits.train, cutoff)
    assert f.height == cands.height and not f.select(pl.col(FEATURES).is_null().any()).row(0)[0]
    assert 0 < candidate_recall(cands, splits.val) <= 1


def test_ranking_data_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "ranking_data.py"
    spec = importlib.util.spec_from_file_location("ranking_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--synthetic",
            "--users",
            "200",
            "--movies",
            "150",
            "--candidates",
            "20",
            "--tt-epochs",
            "1",
            "--out",
            str(tmp_path / "pairs"),
            "--record",
            "Smoke",
            "--results",
            str(results),
        ]
    )
    assert "| genre_affinity_mean |" in out and "Candidate recall@20" in out
    pairs = pl.read_parquet(tmp_path / "pairs" / "validation_pairs.parquet")
    assert set(FEATURES) | {"userId", "movieId", "label"} == set(pairs.columns)
    assert "## Smoke" in results.read_text()
