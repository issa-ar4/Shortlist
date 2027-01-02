"""The test-period comparison of rankers and its end-to-end recall."""

import math

import polars as pl
import pytest

from shortlist.ranking import recall_at_k


def test_recall_counts_likes_retrieval_missed():
    pairs = pl.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2],
            "movieId": [10, 11, 12, 20, 21],
            "label": [1, 0, 1, 0, 0],
            "s": [3.0, 2.0, 1.0, 1.0, 2.0],
        }
    )
    period = pl.DataFrame(
        {
            # user 1 liked 10, 12 and 13 (13 never retrieved); user 2 liked 29
            # (never retrieved) and disliked 20; user 3 only disliked things.
            "userId": [1, 1, 1, 2, 2, 3],
            "movieId": [10, 12, 13, 29, 20, 30],
            "rating": [5.0, 4.0, 4.5, 4.0, 2.0, 1.0],
        }
    )
    assert recall_at_k(pairs, "s", period, k=2) == pytest.approx((1 / 3 + 0) / 2)
    assert recall_at_k(pairs, "s", period, k=3) == pytest.approx((2 / 3 + 0) / 2)
    assert math.isnan(recall_at_k(pairs, "s", period.filter(pl.col("userId") == 3)))


def test_comparison_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "compare_rankers.py"
    spec = importlib.util.spec_from_file_location("compare_rankers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--synthetic",
            "--users",
            "300",
            "--movies",
            "200",
            "--candidates",
            "30",
            "--tt-epochs",
            "1",
            "--dcn-epochs",
            "2",
            "--record",
            "Smoke",
            "--results",
            str(results),
        ]
    )
    assert "| retrieval order |" in out and "| DCN-v2 |" in out
    assert "## Smoke" in results.read_text()
