"""Next-like training examples and the two-tower model as a recommender."""

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from shortlist.data.features import FeatureConfig, build_features
from shortlist.data.load import load_movielens
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.harness import evaluate
from shortlist.eval.runner import RunConfig, markdown, run
from shortlist.retrieval import ItemInputs, TowerConfig, TrainConfig, Vocab
from shortlist.retrieval.pipeline import (
    ExampleConfig,
    TwoTowerRecommender,
    next_like_examples,
    training_data,
)

UTC_TS = pl.Datetime("us", "UTC")
T0 = datetime(2020, 1, 1, tzinfo=UTC)


def ratings_df(rows) -> pl.DataFrame:
    return pl.DataFrame(
        [(u, m, r, T0 + timedelta(days=d)) for u, m, r, d in rows],
        schema={"userId": pl.Int32, "movieId": pl.Int32, "rating": pl.Float32, "ts": UTC_TS},
        orient="row",
    )


# User 1 rates in this order (day): 10 liked, 11 disliked, 12 liked, 13 liked.
# User 2 likes 20, then 21. User 3 likes one movie. Each user's first like is
# an example with an empty history unless min_history says otherwise.
RATINGS = ratings_df(
    [
        (1, 12, 4.5, 3),
        (1, 10, 4.0, 1),
        (1, 11, 2.0, 2),
        (1, 13, 5.0, 4),
        (2, 21, 4.0, 6),
        (2, 20, 5.0, 5),
        (3, 30, 4.0, 1),
    ]
)


def test_examples_by_hand():
    ex = next_like_examples(RATINGS, history_len=10, cfg=ExampleConfig(min_history=1))
    assert ex.user_ids == [1, 1, 2]
    assert ex.targets == [12, 13, 21]
    assert ex.histories == [[10], [10, 12], [20]]
    # Counts and mean only cover ratings before the liked one.
    assert ex.n_ratings == [2, 3, 1]
    assert ex.n_positives == [1, 2, 1]
    assert ex.mean_rating == pytest.approx([3.0, 3.5, 5.0])


def test_first_likes_are_examples_by_default():
    ex = next_like_examples(RATINGS, 10, ExampleConfig())
    assert ex.targets == [10, 12, 13, 20, 21, 30]
    assert ex.histories[0] == [] and ex.histories[5] == []
    assert ex.mean_rating[0] is None
    # User 1 rated nothing before 10; user 3 rated nothing before 30.
    assert ex.n_ratings[0] == 0 and ex.n_positives[0] == 0


def test_target_horizon_draws_from_later_likes_only():
    ex = next_like_examples(RATINGS, 10, ExampleConfig(target_horizon=3, seed=4))
    # History stays what came before; the target is this like or a later one.
    likes = {1: [10, 12, 13], 2: [20, 21], 3: [30]}
    for user, hist, target in zip(ex.user_ids, ex.histories, ex.targets, strict=True):
        later = likes[user][len(hist) :][:3]
        assert target in later
    # The last like can only target itself.
    assert ex.targets[2] == 13 and ex.targets[5] == 30
    # Over many seeds a window of 3 reaches past the next like.
    drawn = {
        next_like_examples(RATINGS, 10, ExampleConfig(target_horizon=3, seed=s)).targets[0]
        for s in range(30)
    }
    assert drawn == {10, 12, 13}
    with pytest.raises(ValueError):
        ExampleConfig(target_horizon=0)


def test_history_length_and_limits():
    ex = next_like_examples(RATINGS, history_len=1, cfg=ExampleConfig(min_history=1))
    assert ex.histories == [[10], [12], [20]]
    ex = next_like_examples(RATINGS, 10, ExampleConfig(max_per_user=1))
    assert ex.targets == [13, 21, 30]  # each user's most recent
    a = next_like_examples(RATINGS, 10, ExampleConfig(min_history=0, max_examples=4, seed=1))
    b = next_like_examples(RATINGS, 10, ExampleConfig(min_history=0, max_examples=4, seed=1))
    assert len(a) == 4 and a == b
    with pytest.raises(ValueError):
        ExampleConfig(max_per_user=0)


@pytest.fixture(scope="module")
def ml(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    write_synthetic(out, SyntheticSpec(users=150, movies=120))
    return load_movielens(out)


def test_examples_only_look_backwards(ml):
    ex = next_like_examples(ml.ratings, 50, ExampleConfig(max_per_user=None))
    liked = (
        ml.ratings.filter(pl.col("rating") >= 4.0)
        .sort("userId", "ts", "movieId")
        .group_by("userId", maintain_order=True)
        .agg("movieId")
    )
    likes = {u: ms for u, ms in liked.iter_rows()}
    seen: dict[int, int] = {}
    for user, hist, target in zip(ex.user_ids, ex.histories, ex.targets, strict=True):
        j = seen.get(user, 0)
        assert likes[user][j] == target and hist == likes[user][max(0, j - 50) : j]
        seen[user] = j + 1
    assert len(ex) == sum(len(ms) for ms in likes.values())


def test_targets_line_up_with_catalogue_rows(ml):
    cutoff = ml.ratings["ts"].max() + timedelta(microseconds=1)
    tables = build_features(ml.ratings, ml.movies, ml.tags, FeatureConfig(cutoff, history_len=5))
    vocab = Vocab.from_tables(tables)
    items = ItemInputs.from_table(tables.items, vocab)
    ex = next_like_examples(ml.ratings, 5, ExampleConfig())
    data = training_data(ex, vocab, items, 5)
    assert len(data) == len(ex)
    for row, movie in zip(data.targets.tolist()[:50], ex.targets[:50], strict=False):
        assert items.movie[row].item() == vocab.movie(movie)


SMALL_TOWER = TowerConfig(dim=16, id_dim=16, feature_dim=4, hidden=32, history_len=10)
FAST = TrainConfig(epochs=2, batch_size=128)


def test_recommender_returns_unseen_movies_for_every_user(ml):
    rec = TwoTowerRecommender(ml.movies, ml.tags, SMALL_TOWER, FAST).fit(ml.ratings)
    users = sorted(set(ml.ratings["userId"].to_list()))[:20] + [999_999]
    got = rec.recommend(users, 15)
    for user in users:
        assert len(got[user]) == 15 and len(set(got[user])) == 15
        assert not set(got[user]) & rec.seen.get(user, set())
    # The same settings and data give the same model.
    again = TwoTowerRecommender(ml.movies, ml.tags, SMALL_TOWER, FAST).fit(ml.ratings)
    assert again.recommend(users, 15) == got


def test_training_beats_an_untrained_model(ml):
    cut = ml.ratings["ts"].quantile(0.85)
    train = ml.ratings.filter(pl.col("ts") < cut)
    held = ml.ratings.filter(pl.col("ts") >= cut)
    catalogue = ml.movies["movieId"].to_list()
    untrained = TwoTowerRecommender(
        ml.movies, ml.tags, SMALL_TOWER, TrainConfig(epochs=1, lr=1e-9)
    ).fit(train)
    trained = TwoTowerRecommender(
        ml.movies, ml.tags, SMALL_TOWER, TrainConfig(epochs=8, batch_size=128)
    ).fit(train)
    before = evaluate(untrained, train, held, catalogue, ks=(20,)).get("recall", 20)
    after = evaluate(trained, train, held, catalogue, ks=(20,)).get("recall", 20)
    assert trained.result.losses[-1] < trained.result.losses[0]
    assert after > before


def test_runner_scores_the_two_tower_model(tmp_path):
    write_synthetic(tmp_path, SyntheticSpec(users=120, movies=100))
    config = RunConfig(
        models=("als", "two_tower"), als_factors=8, als_iterations=2, tt_dim=16, tt_epochs=1
    )
    result = run(tmp_path, config, log=lambda _: None)
    assert [r.name for r in result.test] == ["als", "two_tower"]
    assert 0 <= result.test[1].report.get("recall", 100) <= 1


def test_runner_reports_new_and_returning_users(tmp_path):
    write_synthetic(tmp_path, SyntheticSpec(users=300, movies=100, late_fraction=0.4))
    config = RunConfig(models=("popular", "two_tower"), tt_dim=16, tt_epochs=1, tt_item_bias=True)
    result = run(tmp_path, config, log=lambda _: None)
    for scored in (result.validation, result.test):
        for r in scored:
            groups = r.report.groups
            assert set(groups) == {"new", "returning"}
            assert groups["new"].users + groups["returning"].users == r.report.users
    text = markdown(result, "Groups", "cmd")
    assert "| two_tower, new |" in text and "item bias on" in text and "first likes kept" in text


def test_tuning_script_runs_on_synthetic_data(tmp_path):
    path = Path(__file__).parents[1] / "bench" / "tune_two_tower.py"
    spec = importlib.util.spec_from_file_location("tune_two_tower", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tune_two_tower"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--synthetic",
            "--users",
            "300",
            "--movies",
            "100",
            "--late-users",
            "0.4",
            "--tt-epochs",
            "1",
            "--only",
            "1,3",
            "--reference",
            "popular",
            "--record",
            "Tune",
            "--results",
            str(results),
        ]
    )
    assert "| two-tower, old |" in out and "| two-tower, + item bias |" in out
    assert "new: recall@100" in out and "bench/run_baselines.py --synthetic" in out
    assert "## Tune" in results.read_text()
