from datetime import UTC, datetime

import polars as pl
import pytest

from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.harness import evaluate, ground_truth, history_groups, item_popularity

TS = datetime(2020, 1, 1, tzinfo=UTC)


def frame(rows):
    return pl.DataFrame(
        [(u, mv, r, TS) for u, mv, r in rows],
        schema={
            "userId": pl.Int64,
            "movieId": pl.Int64,
            "rating": pl.Float64,
            "ts": pl.Datetime("us", "UTC"),
        },
        orient="row",
    )


# Training: 4 users. Movie 1 liked by 3 of them, movie 2 by 1, movie 3 only
# rated low, so its popularity is 0.
TRAIN = frame([(1, 1, 5), (2, 1, 4), (3, 1, 4.5), (3, 2, 4), (4, 3, 2)])
# Evaluation: user 1 likes {4, 5}, user 2 likes {6}, user 3 only rated low and
# so is not evaluated.
EVAL = frame([(1, 4, 4), (1, 5, 5), (1, 6, 3), (2, 6, 4), (3, 4, 1)])


class Fixed:
    def __init__(self, lists):
        self.lists = lists
        self.asked = None

    def recommend(self, user_ids, k):
        self.asked = (list(user_ids), k)
        return {u: self.lists.get(u, [])[:k] for u in user_ids}


def test_ground_truth_and_popularity():
    assert ground_truth(EVAL) == {1: {4, 5}, 2: {6}}
    assert item_popularity(TRAIN) == {1: 0.75, 2: 0.25}


def test_evaluate_hand_computed():
    model = Fixed({1: [5, 1, 4], 2: [1, 2, 3]})
    report = evaluate(model, TRAIN, EVAL, catalogue=range(1, 11), ks=(1, 3))
    assert model.asked == ([1, 2], 3)
    assert report.users == 2

    # User 1: hit at rank 1 (5) and rank 3 (4). User 2: no hits.
    assert report.get("recall", 1) == pytest.approx((1 / 2 + 0) / 2)
    assert report.get("recall", 3) == pytest.approx((2 / 2 + 0) / 2)
    assert report.get("mrr", 3) == pytest.approx((1.0 + 0) / 2)
    ndcg_u1 = (1 + 1 / 2) / (1 + 1 / 1.584962500721156)  # hits at 1 and 3, ideal at 1 and 2
    assert report.get("ndcg", 3) == pytest.approx(ndcg_u1 / 2)
    # Movies shown in the top 3: {5, 1, 4, 2, 3} out of 10.
    assert report.get("coverage", 3) == pytest.approx(0.5)
    assert report.get("coverage", 1) == pytest.approx(0.2)
    # Popularity: user 1 (0 + 0.75 + 0) / 3, user 2 (0.75 + 0.25 + 0) / 3.
    assert report.get("avg_popularity", 3) == pytest.approx((0.25 + 1 / 3) / 2)
    # Head is the top 20% of 2 popular movies: just movie 1. 6 slots, 4 in the tail.
    assert report.get("long_tail_share", 3) == pytest.approx(4 / 6)


def test_report_outputs():
    report = evaluate(Fixed({1: [4]}), TRAIN, EVAL, catalogue=range(1, 11), ks=(10, 1))
    assert report.ks == (1, 10)
    flat = report.as_dict()
    assert flat["users"] == 2 and "recall@10" in flat and "long_tail_share@1" in flat
    assert "recall" in report.table() and "@10" in report.table()


def test_missing_user_counts_as_empty_list():
    report = evaluate(Fixed({}), TRAIN, EVAL, catalogue=range(1, 11), ks=(5,))
    assert report.get("recall", 5) == 0.0
    assert report.get("coverage", 5) == 0.0


@pytest.mark.parametrize(
    "lists,match",
    [({1: [1, 1]}, "duplicates"), ({1: [1, 2, 3, 4]}, "asked for 3")],
)
def test_rejects_bad_lists(lists, match):
    class Overlong:
        def recommend(self, user_ids, k):
            return lists

    with pytest.raises(ValueError, match=match):
        evaluate(Overlong(), TRAIN, EVAL, catalogue=range(10), ks=(3,))


def test_rejects_empty_eval_and_bad_k():
    with pytest.raises(ValueError, match="no user"):
        evaluate(Fixed({}), TRAIN, EVAL.filter(pl.col("rating") < 4), catalogue=range(5))
    with pytest.raises(ValueError, match="positive"):
        evaluate(Fixed({}), TRAIN, EVAL, catalogue=range(5), ks=(0,))


# Integration: the whole foundations pipeline on a generated dataset.


class Oracle:
    """Cheats by reading the answers, so every metric should be perfect."""

    def __init__(self, truth):
        self.truth = truth

    def recommend(self, user_ids, k):
        return {u: sorted(self.truth[u])[:k] for u in user_ids}


class MostPopular:
    def __init__(self, train):
        pop = item_popularity(train)
        self.ranked = sorted(pop, key=lambda i: (-pop[i], i))

    def recommend(self, user_ids, k):
        return {u: self.ranked[:k] for u in user_ids}


def test_pipeline_on_synthetic_data(tmp_path):
    write_synthetic(tmp_path, SyntheticSpec(users=120, movies=150, seed=7))
    ml = load_movielens(tmp_path)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start))
    catalogue = ml.movies["movieId"].to_list()

    # A model that knows the answers is perfect at a K big enough for everyone.
    truth = ground_truth(splits.test)
    biggest = max(len(items) for items in truth.values())
    oracle = evaluate(Oracle(truth), splits.train, splits.test, catalogue, ks=(biggest,))
    assert oracle.get("recall", biggest) == pytest.approx(1.0)
    assert oracle.get("ndcg", biggest) == pytest.approx(1.0)
    assert oracle.get("mrr", biggest) == pytest.approx(1.0)

    # Most-popular shows everyone the same list: one list's worth of coverage,
    # every slot from the training head, and scores between 0 and 1.
    pop = evaluate(MostPopular(splits.train), splits.train, splits.test, catalogue, ks=(10,))
    assert pop.get("coverage", 10) == pytest.approx(10 / len(catalogue))
    assert pop.get("long_tail_share", 10) < 0.5
    for name in ("recall", "ndcg", "mrr"):
        assert 0.0 <= pop.get(name, 10) <= 1.0


def test_groups_are_scored_from_the_same_lists():
    model = Fixed({1: [5, 1, 4], 2: [6]})
    groups = {"one": lambda u: u == 1, "two": lambda u: u == 2, "none": lambda u: False}
    report = evaluate(model, TRAIN, EVAL, catalogue=range(1, 11), ks=(3,), groups=groups)
    assert report.get("recall", 3) == pytest.approx((1.0 + 1.0) / 2)
    assert report.groups["one"].users == 1 and report.groups["one"].get("recall", 3) == 1.0
    assert report.groups["two"].get("mrr", 3) == 1.0
    assert "none" not in report.groups  # a group with no users is left out


def test_history_groups_split_on_likes_in_the_fitted_data():
    # Users 1-3 liked something in TRAIN; user 4 only rated low, user 9 is unseen.
    groups = history_groups(TRAIN)
    assert [u for u in (1, 2, 3, 4, 9) if groups["returning"](u)] == [1, 2, 3]
    assert [u for u in (1, 2, 3, 4, 9) if groups["new"](u)] == [4, 9]
