import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from shortlist.baselines import ItemCooccurrence, MostPopular
from shortlist.data.load import load_movielens
from shortlist.data.splits import SplitConfig, cutoffs_at_quantiles, split_by_time
from shortlist.data.synthetic import SyntheticSpec, write_synthetic
from shortlist.eval.harness import evaluate


def day(n: int) -> datetime:
    return datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=n)


def ratings(rows) -> pl.DataFrame:
    return pl.DataFrame(
        [(u, m, r, day(d)) for u, m, r, d in rows],
        schema={
            "userId": pl.Int32,
            "movieId": pl.Int32,
            "rating": pl.Float32,
            "ts": pl.Datetime("us", "UTC"),
        },
        orient="row",
    )


# Users 1-3 like movies 10 and 20 together; users 3-4 like 30 and 40.
# Movie 50 is only ever rated low.
TRAIN = ratings(
    [
        (1, 10, 5.0, 1),
        (1, 20, 4.0, 2),
        (2, 10, 4.5, 1),
        (2, 20, 5.0, 3),
        (3, 10, 4.0, 1),
        (3, 20, 4.0, 2),
        (3, 30, 4.0, 3),
        (4, 30, 5.0, 1),
        (4, 40, 4.0, 2),
        (5, 10, 4.0, 1),
        (5, 50, 2.0, 2),
        (6, 40, 4.0, 5),
    ]
)


# --- Most popular ---


def test_most_popular_ranking():
    model = MostPopular().fit(TRAIN)
    # 10 liked by 4 users, 20 by 3, 30 and 40 by 2 (tie: lower id first);
    # 50 has no positive rating at all.
    assert model.ranking == [10, 20, 30, 40]
    assert model.counts == {10: 4, 20: 3, 30: 2, 40: 2}


def test_most_popular_skips_seen_movies():
    recs = MostPopular().fit(TRAIN).recommend([4, 5, 99], 3)
    assert recs[4] == [10, 20]  # 30 and 40 already rated, nothing else left
    assert recs[5] == [20, 30, 40]  # 10 seen; a low rating counts as seen too
    assert recs[99] == [10, 20, 30]  # unknown user gets the global list


def test_most_popular_can_keep_seen():
    recs = MostPopular(exclude_seen=False).fit(TRAIN).recommend([4], 2)
    assert recs[4] == [10, 20]


def test_most_popular_on_empty_train():
    recs = MostPopular().fit(TRAIN.clear()).recommend([1], 5)
    assert recs == {1: []}


# --- Co-occurrence ---


def test_similarity_is_cosine_by_hand():
    model = ItemCooccurrence(block=2).fit(TRAIN)
    sim = dict(model.similar(10, k=10))
    # 10 liked by users {1,2,3,5}, 20 by {1,2,3}: both 3, cosine 3/sqrt(4*3).
    assert sim[20] == pytest.approx(3 / math.sqrt(12))
    # 30 liked by {3,4}: both 1, cosine 1/sqrt(4*2).
    assert sim[30] == pytest.approx(1 / math.sqrt(8))
    assert 40 not in sim and 10 not in sim  # nobody liked 10 and 40; never itself
    # From 30 (liked by {3,4}): 40 shares user 4, 1/sqrt(2*2) = 0.5; 20 shares
    # user 3, 1/sqrt(2*3) = 0.41; 10 shares user 3, 1/sqrt(2*4) = 0.35.
    assert [m for m, _ in model.similar(30)] == [40, 20, 10]


def test_block_size_does_not_change_the_result():
    a = ItemCooccurrence(block=1).fit(TRAIN)
    b = ItemCooccurrence(block=1000).fit(TRAIN)
    assert a.nbr_ids.equal(b.nbr_ids)
    assert a.nbr_sims.allclose(b.nbr_sims)


def test_cooccurrence_recommendations():
    model = ItemCooccurrence().fit(TRAIN)
    recs = model.recommend([6, 5, 99], 3)
    # User 6 liked 40, which co-occurs only with 30; the rest is popularity.
    assert recs[6] == [30, 10, 20]
    # User 5 liked 10: 20 is closest, then 30; 50 was seen.
    assert recs[5][:2] == [20, 30]
    assert 10 not in recs[5] and 50 not in recs[5]
    # No history: most popular.
    assert recs[99] == [10, 20, 30]


def test_neighbors_are_capped():
    model = ItemCooccurrence(neighbors=1).fit(TRAIN)
    assert model.nbr_ids.shape == (4, 1)
    assert [m for m, _ in model.similar(10)] == [20]


def test_history_uses_only_recent_likes():
    rows = [(1, m, 5.0, m) for m in (10, 20, 30)] + [(2, 10, 5.0, 1), (2, 40, 5.0, 2)]
    rows += [(3, 30, 5.0, 1), (3, 50, 5.0, 2)]
    model = ItemCooccurrence(history_len=1).fit(ratings(rows))
    # User 1's last like is 30, which co-occurs with 50 (user 3) and with
    # 10 and 20 (user 1). With history_len=1, 10's neighbour 40 gets no vote.
    scores = model.scores(1)
    assert scores[model.index[40]] == 0
    assert scores[model.index[50]] > 0


def test_min_likes_drops_rare_movies():
    model = ItemCooccurrence(min_likes=3).fit(TRAIN)
    assert model.movie_ids == [10, 20]


def test_cooccurrence_bad_params():
    with pytest.raises(ValueError):
        ItemCooccurrence(neighbors=0)


def test_results_repeat_exactly():
    a = ItemCooccurrence().fit(TRAIN).recommend([1, 2, 3, 4, 5, 6], 4)
    b = ItemCooccurrence().fit(TRAIN).recommend([1, 2, 3, 4, 5, 6], 4)
    assert a == b


# --- Both on synthetic data, through the real splits and harness ---


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    d = tmp_path_factory.mktemp("ml")
    write_synthetic(d, SyntheticSpec(users=400, movies=300, seed=1))
    ml = load_movielens(d)
    val_start, test_start = cutoffs_at_quantiles(ml.ratings)
    splits = split_by_time(ml.ratings, SplitConfig(val_start, test_start, cold_start_fraction=0.05))
    return ml, splits


def test_baselines_through_the_harness(synthetic):
    ml, splits = synthetic
    catalogue = ml.movies["movieId"].to_list()
    pop = evaluate(MostPopular().fit(splits.train), splits.train, splits.test, catalogue)
    co = evaluate(ItemCooccurrence().fit(splits.train), splits.train, splits.test, catalogue)
    # Synthetic users each favour one genre, which co-occurrence can pick up
    # and a single global list can't.
    assert co.get("recall", 10) > 2 * pop.get("recall", 10)
    assert co.get("ndcg", 10) > pop.get("ndcg", 10)
    # Most popular shows nearly everyone the same few movies.
    assert pop.get("coverage", 10) < co.get("coverage", 10)


def test_recommendations_never_repeat_or_include_seen(synthetic):
    _, splits = synthetic
    model = ItemCooccurrence().fit(splits.train)
    users = splits.train["userId"].unique().sort().head(50).to_list()
    seen = model.seen
    for u, recs in model.recommend(users, 20).items():
        assert len(recs) == len(set(recs)) == 20
        assert not set(recs) & seen.get(u, set())
