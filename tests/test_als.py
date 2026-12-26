import pytest
import torch
from test_baselines import TRAIN, ratings, synthetic  # noqa: F401  (fixture)

from shortlist.baselines import ALS, MostPopular
from shortlist.baselines import als as als_module
from shortlist.eval.harness import evaluate


def dense_solve(model: ALS, user: int) -> torch.Tensor:
    """One user's best vector computed the slow, obvious way: build the full
    confidence matrix over every movie and solve the normal equations."""
    y = model.item_factors
    liked = torch.zeros(len(model.movie_ids))
    for i in model._by_user[model.user_index[user]].tolist():
        liked[i] = 1.0
    c = 1.0 + model.alpha * liked
    a = y.T @ torch.diag(c) @ y + model.regularization * torch.eye(model.factors)
    b = y.T @ (c * liked)
    return torch.linalg.solve(a, b)


def test_user_solve_matches_the_dense_formula():
    model = ALS(factors=4, iterations=3, alpha=5.0, regularization=0.1).fit(TRAIN)
    # The last half step solved the items; solving users again from those
    # item vectors must give what the dense formula gives.
    users = model._solve(model.item_factors, model._by_user)
    for u in model.user_ids:
        torch.testing.assert_close(
            users[model.user_index[u]], dense_solve(model, u), atol=1e-4, rtol=1e-4
        )


def test_loss_matches_the_brute_force_sum():
    model = ALS(factors=3, iterations=2, alpha=4.0, regularization=0.2).fit(TRAIN)
    x, y = model.user_factors, model.item_factors
    pref = torch.zeros(len(model.user_ids), len(model.movie_ids))
    pref[model._users, model._items] = 1.0
    conf = 1.0 + model.alpha * pref
    want = (conf * (pref - x @ y.T) ** 2).sum() + model.regularization * (
        x.square().sum() + y.square().sum()
    )
    assert model.loss() == pytest.approx(float(want), rel=1e-5)


def test_loss_never_goes_up():
    model = ALS(factors=8, iterations=12).fit(TRAIN)
    assert len(model.losses) == 12
    for before, after in zip(model.losses, model.losses[1:], strict=False):
        assert after <= before * (1 + 1e-6)


def test_batch_size_does_not_change_the_result():
    a = ALS(factors=4, iterations=4, batch=1).fit(TRAIN)
    b = ALS(factors=4, iterations=4, batch=1000).fit(TRAIN)
    torch.testing.assert_close(a.user_factors, b.user_factors, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(a.item_factors, b.item_factors, atol=1e-5, rtol=1e-4)


def test_batches_respect_both_caps():
    sizes = [0, 1, 2, 2, 5, 40]
    got = als_module._batches(list(range(6)), sizes, batch=3, max_cells=10)
    assert got == [[0, 1, 2], [3, 4], [5]]  # row cap, size cap, too big for any batch


def test_capping_the_padded_size_does_not_change_the_result(monkeypatch):
    a = ALS(factors=4, iterations=4).fit(TRAIN)
    monkeypatch.setattr(als_module, "MAX_CELLS", 3)
    b = ALS(factors=4, iterations=4).fit(TRAIN)
    torch.testing.assert_close(a.user_factors, b.user_factors, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(a.item_factors, b.item_factors, atol=1e-5, rtol=1e-4)


def test_same_seed_same_model():
    a = ALS(factors=4, iterations=3, seed=7).fit(TRAIN)
    b = ALS(factors=4, iterations=3, seed=7).fit(TRAIN)
    assert torch.equal(a.user_factors, b.user_factors)
    assert a.recommend([1, 2, 3], 3) == b.recommend([1, 2, 3], 3)


def test_finds_two_planted_groups():
    # Users 1-20 like movies 1-10; users 21-40 like movies 11-20. Each user
    # has liked all but one movie of their group, and ALS should put that
    # missing movie first.
    rows = []
    for u in range(1, 41):
        group = range(1, 11) if u <= 20 else range(11, 21)
        skip = group[u % 10]
        rows += [(u, m, 5.0, m) for m in group if m != skip]
    model = ALS(factors=4, iterations=10, regularization=0.1).fit(ratings(rows))
    for u in range(1, 41):
        group = range(1, 11) if u <= 20 else range(11, 21)
        assert model.recommend([u], 1)[u] == [group[u % 10]], u


def test_skips_seen_and_falls_back_for_unknown_users():
    model = ALS(factors=4, iterations=5).fit(TRAIN)
    recs = model.recommend([5, 99], 3)
    assert not {10, 50} & set(recs[5])  # user 5 rated 10 and 50
    assert recs[99] == MostPopular().fit(TRAIN).recommend([99], 3)[99]
    for u, r in model.recommend([1, 2, 3, 4, 5, 6], 3).items():
        assert len(r) == len(set(r)), u


def test_zero_iterations_still_recommends():
    model = ALS(factors=2, iterations=0).fit(TRAIN)
    assert model.losses == []
    assert len(model.recommend([1], 2)[1]) == 2


@pytest.mark.parametrize(
    "bad", [{"factors": 0}, {"iterations": -1}, {"regularization": -1}, {"alpha": -1}, {"batch": 0}]
)
def test_bad_params(bad):
    with pytest.raises(ValueError):
        ALS(**bad)


def test_als_through_the_harness(synthetic):  # noqa: F811
    ml, splits = synthetic
    catalogue = ml.movies["movieId"].to_list()
    pop = evaluate(MostPopular().fit(splits.train), splits.train, splits.test, catalogue)
    als = evaluate(
        ALS(factors=16, iterations=10).fit(splits.train), splits.train, splits.test, catalogue
    )
    assert als.get("recall", 10) > 2 * pop.get("recall", 10)
    assert als.get("ndcg", 10) > pop.get("ndcg", 10)
