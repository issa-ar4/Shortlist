"""Recommendations of new movies from their content alone."""

from dataclasses import replace

import polars as pl
import pytest
import torch
from test_baselines import day, ratings
from test_retrieval_pipeline import FAST, SMALL_TOWER, ml  # noqa: F401  (fixture)

from shortlist.eval.new_movies import (
    GenreAffinity,
    NewMovieTask,
    evaluate_new_movies,
    new_movie_ids,
    new_movie_table,
    new_movie_task,
)
from shortlist.retrieval import TowerConfig, TwoTowerRecommender
from shortlist.retrieval.inputs import ItemInputs
from shortlist.retrieval.model import TwoTower

RATINGS = ratings(
    [
        (1, 10, 5.0, 1),
        (1, 20, 4.0, 2),
        (2, 10, 3.0, 1),
        (2, 30, 5.0, 8),  # 30 is first rated in the test period
        (3, 30, 4.0, 9),
        (3, 40, 4.0, 9),  # user 3 has no history, so isn't scored
        (1, 30, 4.5, 9),
        (1, 20, 2.0, 9),
    ]
)


def test_new_movies_by_first_rating_and_by_hash():
    assert new_movie_ids(RATINGS, "first_rated_in_test", day(7)) == [30, 40]
    ids = pl.DataFrame({"movieId": list(range(1, 5001)), "ts": [day(1)] * 5000})
    held = new_movie_ids(ids, "held_out", day(7), fraction=0.1, seed=3)
    assert held == new_movie_ids(ids, "held_out", day(7), fraction=0.1, seed=3)
    assert 400 < len(held) < 600
    assert held != new_movie_ids(ids, "held_out", day(7), fraction=0.1, seed=4)
    with pytest.raises(ValueError):
        new_movie_ids(RATINGS, "soon", day(7))


def test_task_removes_new_movies_from_the_history():
    history = RATINGS.filter(pl.col("ts") < day(7))
    test = RATINGS.filter(pl.col("ts") >= day(7))
    task = new_movie_task(history, test, [30, 40])
    assert 30 not in task.history["movieId"].to_list()
    # User 2's rating of 30 on day 8 is in the test period, not the history.
    assert task.later_likes == {1: frozenset({30}), 2: frozenset({30})}


def test_genre_affinity_by_hand():
    movies = pl.DataFrame(
        {
            "movieId": [10, 20, 30, 40],
            "genres": [["Drama"], ["Drama", "Comedy"], ["Comedy"], []],
        }
    )
    g = GenreAffinity(movies).fit(RATINGS.filter(pl.col("ts") < day(7)))
    # User 1 liked 10 and 20: Drama in both, Comedy in one.
    assert g.score([1], [10, 20, 30, 40]) == [[1.0, 0.75, 0.5, 0.0]]
    assert g.score([99], [30]) == [[0.0]]


def test_evaluation_by_hand_with_ties_to_the_lower_id():
    task = NewMovieTask(RATINGS, [30, 40, 50], {1: frozenset({40}), 2: frozenset({30, 50})})
    rows = evaluate_new_movies(
        {"flat": lambda us, ms: [[0.0] * len(ms) for _ in us]}, task, ks=(1, 2)
    )
    assert rows[0].scorer == "random order (expected)"
    assert rows[0].recall == {1: pytest.approx(1 / 3), 2: pytest.approx(2 / 3)}
    # Every tie goes to 30 then 40: user 1 finds 40 second, user 2 finds 30 first.
    assert rows[1].recall == {1: pytest.approx(0.25), 2: pytest.approx(0.75)}
    assert "| random order (expected) | 0.3333 | 0.6667 | n/a | n/a |" in new_movie_table(rows)


def test_id_dropout_only_while_training():
    from shortlist.retrieval.inputs import Vocab

    vocab = Vocab((1, 2, 3), (), ())
    items = ItemInputs(
        torch.tensor([1, 2, 3]),
        torch.zeros(3, 1, dtype=torch.long),
        torch.zeros(3, 1, dtype=torch.long),
        torch.zeros(3, dtype=torch.long),
    )
    gen = torch.Generator().manual_seed(0)
    keep = TwoTower(vocab, TowerConfig(id_dropout=0.0)).train()
    assert keep.drop_ids(items, gen) is items
    drop = TwoTower(vocab, TowerConfig(id_dropout=1.0)).train()
    assert drop.drop_ids(items, gen).movie.tolist() == [0, 0, 0]
    assert drop.eval().drop_ids(items, gen) is items
    with pytest.raises(ValueError):
        TowerConfig(id_dropout=1.5)


def test_unrated_movies_are_encoded_from_content(ml):  # noqa: F811
    rated = set(ml.ratings["movieId"].to_list())
    gone = sorted(rated)[:5]
    train = ml.ratings.filter(~pl.col("movieId").is_in(gone))
    tower = replace(SMALL_TOWER, id_dropout=0.3)
    content = TwoTowerRecommender(ml.movies, ml.tags, tower, FAST).fit(train)
    own = TwoTowerRecommender(ml.movies, ml.tags, tower, FAST, unrated_movies="id").fit(train)
    rows = [content.movie_ids.index(m) for m in gone]
    assert content.items.movie[rows].tolist() == [0] * 5
    assert own.items.movie[rows].tolist() == [content.vocab.movie(m) for m in gone]
    rated_row = content.movie_ids.index(sorted(rated)[10])
    assert content.items.movie[rated_row].item() != 0
    # score_movies gives the same numbers as the full scoring.
    users = train["userId"].unique().sort().head(3).to_list()
    full = content.model.scores(content.user_vectors(users), content.item_vecs, content.item_bias)
    torch.testing.assert_close(content.score_movies(users, gone), full[:, rows])
    with pytest.raises(ValueError):
        TwoTowerRecommender(ml.movies, ml.tags, unrated_movies="guess")


def test_new_movie_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "run_new_movies.py"
    spec = importlib.util.spec_from_file_location("run_new_movies", path)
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
    assert "| genre affinity |" in out and "id dropout 0.3 |" in out
    assert "## Smoke" in results.read_text()
