"""Recommendations for new users known only by their first few ratings."""

from datetime import timedelta

import polars as pl
import pytest
import torch
from test_baselines import TRAIN, day, ratings, synthetic  # noqa: F401  (fixture)
from test_retrieval_pipeline import FAST, SMALL_TOWER, ml  # noqa: F401  (fixture)

from shortlist.baselines import ALS, ItemCooccurrence, MostPopular
from shortlist.eval.cold_start import (
    ColdUser,
    cold_start_table,
    cold_users,
    evaluate_cold_start,
)
from shortlist.retrieval import TwoTowerRecommender

COLD = ratings(
    [
        # user 7: rates 10, 20, 30, then likes 40 and dislikes 50
        (7, 10, 5.0, 1),
        (7, 20, 2.0, 2),
        (7, 30, 4.0, 3),
        (7, 40, 4.5, 4),
        (7, 50, 1.0, 5),
        # user 8: nothing liked after the third rating, so left out
        (8, 10, 4.0, 1),
        (8, 20, 4.0, 2),
        (8, 30, 4.0, 3),
        (8, 40, 2.0, 4),
        # user 9: the like after the third rating comes after the cutoff
        (9, 10, 4.0, 1),
        (9, 20, 4.0, 2),
        (9, 30, 4.0, 3),
        (9, 60, 5.0, 20),
    ]
)


def test_cold_users_are_judged_on_the_same_later_likes():
    users = cold_users(COLD, givens=(1, 3), before=day(10))
    assert [u.user for u in users] == [7]
    assert users[0].later_likes == {40}
    assert users[0].ratings["movieId"].to_list() == [10, 20, 30, 40, 50]
    assert [u.user for u in cold_users(COLD, givens=(1, 3))] == [7, 9]
    with pytest.raises(ValueError):
        cold_users(COLD, givens=(0,))


class Fixed:
    """Recommends the same list whatever it is given, minus what was rated."""

    def __init__(self, recs):
        self.recs = recs

    def recommend_from(self, ratings, k):
        rated = set(ratings["movieId"].to_list())
        return [m for m in self.recs if m not in rated][:k]


def test_evaluation_by_hand():
    users = [
        ColdUser(1, COLD.filter(pl.col("userId") == 7).drop("userId"), frozenset({40, 41})),
        ColdUser(2, COLD.filter(pl.col("userId") == 8).drop("userId"), frozenset({99})),
    ]
    rows = evaluate_cold_start({"fixed": Fixed([20, 40, 70])}, users, givens=(1, 2), ks=(1, 2))
    by_given = {r.given: r for r in rows}
    # Given one rating (10), the list is 20, 40, 70: user 1 finds 40 at rank 2.
    assert by_given[1].recall == {1: 0.0, 2: pytest.approx(0.25)}
    # Given two ratings (10, 20), the list is 40, 70: 40 now comes first.
    assert by_given[2].recall == {1: pytest.approx(0.25), 2: pytest.approx(0.25)}
    assert "| fixed | 2 |" in cold_start_table(rows)


def test_popular_skips_what_the_new_user_rated():
    pop = MostPopular().fit(TRAIN)
    given = pl.DataFrame({"movieId": [pop.ranking[0]], "rating": [5.0], "ts": [day(1)]})
    assert pop.recommend_from(given, 2) == pop.top(2, {pop.ranking[0]})


def test_als_fold_in_is_the_user_half_step():
    model = ALS(factors=4, iterations=3, alpha=5.0, regularization=0.1).fit(TRAIN)
    solved = model._solve(model.item_factors, model._by_user)
    for u in model.user_ids:
        mine = TRAIN.filter(pl.col("userId") == u).drop("userId")
        torch.testing.assert_close(
            model.fold_in(mine), solved[model.user_index[u]], atol=1e-5, rtol=1e-5
        )
    nothing = pl.DataFrame({"movieId": [12345], "rating": [5.0], "ts": [day(1)]})
    assert model.fold_in(nothing) is None
    assert model.recommend_from(nothing, 2) == model.popular.top(2, {12345})


def test_new_users_get_what_a_training_user_with_the_same_ratings_gets(synthetic):  # noqa: F811
    _, splits = synthetic
    users = splits.train["userId"].unique().sort().head(15).to_list()
    models = [
        ItemCooccurrence().fit(splits.train),
        ALS(factors=8, iterations=3).fit(splits.train),
    ]
    for model in models:
        if isinstance(model, ALS):
            # A training user's stored vector came from the item vectors one
            # half step earlier, so refresh it before comparing.
            model.user_factors = model._solve(model.item_factors, model._by_user)
        known = model.recommend(users, 20)
        for u in users:
            mine = splits.train.filter(pl.col("userId") == u).drop("userId")
            assert model.recommend_from(mine, 20) == known[u], type(model).__name__


def test_two_tower_reads_a_new_history_without_retraining(ml):  # noqa: F811
    cutoff = ml.ratings["ts"].max() + timedelta(microseconds=1)
    train = ml.ratings.filter(pl.col("ts") < cutoff)
    rec = TwoTowerRecommender(ml.movies, ml.tags, SMALL_TOWER, FAST).fit(train)
    users = train["userId"].unique().sort().head(10).to_list()
    per_user = [train.filter(pl.col("userId") == u).drop("userId") for u in users]
    torch.testing.assert_close(
        rec.vectors_from_ratings(per_user), rec.user_vectors(users), atol=1e-5, rtol=1e-5
    )
    got = rec.recommend_from(per_user[0], 15)
    assert got == rec.recommend([users[0]], 15)[users[0]]
    empty = per_user[0].head(0)
    assert len(rec.recommend_from(empty, 15)) == 15


def test_cold_start_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "run_cold_start.py"
    spec = importlib.util.spec_from_file_location("run_cold_start", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--synthetic",
            "--users",
            "400",
            "--movies",
            "200",
            "--tt-epochs",
            "1",
            "--record",
            "Smoke",
            "--results",
            str(results),
        ]
    )
    for name in ("popular", "cooccurrence", "als", "two_tower"):
        assert f"| {name} | 10 |" in out
    assert "## Smoke" in results.read_text()
