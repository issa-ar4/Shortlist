"""The LambdaRank ranker, its user split and the NDCG@10 metric.

The split and the metric need nothing beyond polars and are checked by hand.
Tests that fit a model need LightGBM and are skipped where it isn't
installed; CI installs it.
"""

import math

import numpy as np
import polars as pl
import pytest

from shortlist.ranking import FEATURES, LambdaRankConfig, LambdaRankRanker, ndcg_at_k, split_users


def frame(rows):
    return pl.DataFrame(rows, schema=["userId", "movieId", "label", "s"], orient="row")


def test_ndcg_by_hand():
    pairs = frame(
        [
            # user 1: the one liked movie ranked second
            (1, 10, 0, 0.9),
            (1, 11, 1, 0.5),
            (1, 12, 0, 0.1),
            # user 2: both liked movies on top
            (2, 20, 1, 3.0),
            (2, 21, 1, 2.0),
            (2, 22, 0, 1.0),
            # user 3: likes nothing, left out
            (3, 30, 0, 1.0),
        ]
    )
    want = ((1 / math.log2(3)) / 1.0 + 1.0) / 2
    assert ndcg_at_k(pairs, "s") == pytest.approx(want)
    # Reversed, user 1's like stays second and user 2's two likes drop to
    # second and third.
    reversed_ = ndcg_at_k(pairs, -pl.col("s"))
    ideal2 = 1 + 1 / math.log2(3)
    user2 = (1 / math.log2(3) + 1 / math.log2(4)) / ideal2
    assert reversed_ == pytest.approx((1 / math.log2(3) + user2) / 2)
    # Only the top k count: at k=1 user 1 scores 0 and user 2 scores 1.
    assert ndcg_at_k(pairs, "s", k=1) == pytest.approx(0.5)


def test_ndcg_ignores_row_order_and_breaks_ties_by_movie():
    rows = [(1, m, int(m == 3), 1.0) for m in range(5)]
    a = ndcg_at_k(frame(rows), "s")
    b = ndcg_at_k(frame(list(reversed(rows))), "s")
    assert a == b == pytest.approx(1 / math.log2(5))  # movie 3 is fourth on a tie
    assert math.isnan(ndcg_at_k(frame([(1, 1, 0, 1.0)]), "s"))


def test_split_puts_each_user_in_one_part_with_the_right_shares():
    pairs = pl.DataFrame({"userId": np.repeat(np.arange(5000), 3), "label": 0})
    train, stop, held = split_users(pairs)
    parts = [set(p["userId"]) for p in (train, stop, held)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert sum(len(p) for p in parts) == 5000
    assert 0.77 < len(parts[0]) / 5000 < 0.83 and 0.08 < len(parts[2]) / 5000 < 0.12
    # Same answer whatever the row order; a different seed gives a different split.
    again = split_users(pairs.sample(fraction=1.0, shuffle=True, seed=1))
    assert set(again[2]["userId"]) == parts[2]
    assert set(split_users(pairs, seed=1)[2]["userId"]) != parts[2]
    with pytest.raises(ValueError):
        split_users(pairs, (0.5, 0.5, 0.5))


def synthetic_pairs(users: int, seed: int) -> pl.DataFrame:
    """Candidates whose label depends mostly on one feature and a little on
    another, with the retrieval score only weakly related, and some values
    missing, as in the real pairs."""
    rng = np.random.default_rng(seed)
    n = users * 40
    data = {f: rng.normal(size=n) for f in FEATURES}
    data["genre_affinity_mean"] = rng.uniform(size=n)
    data["item_popularity"] = rng.exponential(size=n)
    logit = 4 * data["genre_affinity_mean"] + 0.8 * np.log1p(data["item_popularity"]) - 4.5
    data["retrieval_score"] = logit * 0.2 + rng.normal(size=n)
    label = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    data["user_mean_rating"][rng.uniform(size=n) < 0.2] = np.nan
    return pl.DataFrame(
        {"userId": np.repeat(np.arange(users), 40), "movieId": np.tile(np.arange(40), users)}
        | data
        | {"label": label}
    )


def test_unfitted_ranker_refuses():
    with pytest.raises(RuntimeError):
        LambdaRankRanker().predict(synthetic_pairs(2, 0))


def test_lambdarank_learns_the_signal():
    pytest.importorskip("lightgbm")
    pairs = synthetic_pairs(600, seed=0)
    train, stop, held = split_users(pairs)
    ranker = LambdaRankRanker(LambdaRankConfig(max_trees=300, early_stopping_rounds=20)).fit(
        train, stop
    )
    scored = ranker.score(held)
    learned = ndcg_at_k(scored, "lambdarank")
    by_retrieval = ndcg_at_k(held, "retrieval_score")
    by_chance = ndcg_at_k(held, pl.col("movieId").hash(7))
    assert learned > by_retrieval > by_chance
    assert learned > 0.95 * ndcg_at_k(held, "genre_affinity_mean")
    assert 1 <= ranker.trees <= 300 and ranker.fit_seconds > 0
    importance = ranker.importance()
    assert next(iter(importance)) == "genre_affinity_mean"
    assert sum(importance.values()) == pytest.approx(1.0)
    # Scores come back in the order given, whatever that order is.
    shuffled = held.sample(fraction=1.0, shuffle=True, seed=3)
    np.testing.assert_allclose(
        ranker.score(shuffled).sort("userId", "movieId")["lambdarank"],
        scored.sort("userId", "movieId")["lambdarank"],
    )


def test_lambdarank_is_deterministic():
    pytest.importorskip("lightgbm")
    pairs = synthetic_pairs(200, seed=1)
    train, stop, held = split_users(pairs)
    cfg = LambdaRankConfig(max_trees=50, early_stopping_rounds=10, seed=5)
    a = LambdaRankRanker(cfg).fit(train, stop).predict(held)
    b = LambdaRankRanker(cfg).fit(train, stop).predict(held)
    np.testing.assert_array_equal(a, b)


def test_fit_needs_users_with_likes():
    pytest.importorskip("lightgbm")
    pairs = synthetic_pairs(50, seed=2).with_columns(label=pl.lit(0, pl.Int64))
    with pytest.raises(ValueError):
        LambdaRankRanker().fit(pairs, pairs)


def test_training_script_runs(tmp_path):
    pytest.importorskip("lightgbm")
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "train_lambdarank.py"
    spec = importlib.util.spec_from_file_location("train_lambdarank", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pairs = synthetic_pairs(300, seed=4).with_columns(
        retrieval_rank=pl.int_range(pl.len()).over("userId")
    )
    pairs.write_parquet(tmp_path / "pairs.parquet")
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--pairs",
            str(tmp_path / "pairs.parquet"),
            "--max-trees",
            "30",
            "--record",
            "Smoke",
            "--results",
            str(results),
        ]
    )
    assert "| LambdaRank |" in out and "| retrieval order |" in out
    assert "## Smoke" in results.read_text()
