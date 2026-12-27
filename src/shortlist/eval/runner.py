"""Fit every baseline on the same split and score each one with the harness.

The runner loads a MovieLens-format folder (the real ``ml-32m`` or one written
by :mod:`shortlist.data.synthetic`), splits it by time, and scores the models
twice: fitted on train and scored on validation (the numbers later steps tune
against), then refitted on train plus validation and scored on test (the
numbers that go in ``bench/RESULTS.md``). Refitting matters because a model
fitted on train alone would know nothing about the validation window, which
sits between its data and the test period.

Every number it reports comes from :func:`shortlist.eval.harness.evaluate`.
"""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import torch

from shortlist.baselines import ALS, ItemCooccurrence, MostPopular
from shortlist.data.load import MovieLens, load_movielens
from shortlist.data.splits import SplitConfig, Splits, cutoffs_at_quantiles, split_by_time
from shortlist.eval.harness import Report, evaluate, history_groups
from shortlist.retrieval.model import TowerConfig
from shortlist.retrieval.pipeline import ExampleConfig, TwoTowerRecommender
from shortlist.retrieval.train import TrainConfig


@dataclass(frozen=True)
class RunConfig:
    val_quantile: float = 0.8
    test_quantile: float = 0.9
    cold_start_fraction: float = 0.05
    seed: int = 0
    ks: tuple[int, ...] = (10, 100)
    als_factors: int = 64
    als_iterations: int = 15
    neighbors: int = 100
    models: tuple[str, ...] = ("popular", "cooccurrence", "als")
    # Two-tower settings; the model only runs when "two_tower" is in models.
    tt_dim: int = 64
    tt_epochs: int = 5
    tt_batch_size: int = 512
    tt_lr: float = 1e-3
    tt_max_per_user: int | None = 200
    tt_max_examples: int | None = None
    tt_min_history: int = 0
    tt_horizon: int = 1
    tt_item_bias: bool = False


MODEL_NAMES = ("popular", "cooccurrence", "als", "two_tower")


def build_model(name: str, config: RunConfig, data: MovieLens | None = None, log=lambda _: None):
    if name == "two_tower":
        if data is None:
            raise ValueError("the two-tower model needs the movies and tags tables")
        return TwoTowerRecommender(
            data.movies,
            data.tags,
            TowerConfig(
                dim=config.tt_dim,
                id_dim=config.tt_dim,
                item_bias=config.tt_item_bias,
                seed=config.seed,
            ),
            TrainConfig(
                epochs=config.tt_epochs,
                batch_size=config.tt_batch_size,
                lr=config.tt_lr,
                seed=config.seed,
            ),
            ExampleConfig(
                min_history=config.tt_min_history,
                target_horizon=config.tt_horizon,
                max_per_user=config.tt_max_per_user,
                max_examples=config.tt_max_examples,
                seed=config.seed,
            ),
            log=log,
        )
    if name == "popular":
        return MostPopular()
    if name == "cooccurrence":
        return ItemCooccurrence(neighbors=config.neighbors)
    if name == "als":
        return ALS(factors=config.als_factors, iterations=config.als_iterations, seed=config.seed)
    raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODEL_NAMES)}")


@dataclass
class ModelResult:
    name: str
    fit_seconds: float
    eval_seconds: float
    report: Report


@dataclass
class RunResult:
    data_summary: dict[str, int]
    split_summary: dict[str, int]
    cutoffs: tuple[datetime, datetime]
    config: RunConfig
    validation: list[ModelResult] = field(default_factory=list)
    test: list[ModelResult] = field(default_factory=list)


def _timed[T](fn: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def score_models(
    config: RunConfig,
    fit_on: pl.DataFrame,
    eval_on: pl.DataFrame,
    catalogue: Sequence[int],
    log: Callable[[str], None] = lambda _: None,
    data: MovieLens | None = None,
) -> list[ModelResult]:
    results = []
    groups = history_groups(fit_on)
    for name in config.models:
        model = build_model(name, config, data, log)
        _, fit_s = _timed(lambda m=model: m.fit(fit_on))
        report, eval_s = _timed(
            lambda m=model: evaluate(m, fit_on, eval_on, catalogue, ks=config.ks, groups=groups)
        )
        log(f"{name}: fit {fit_s:.1f}s, eval {eval_s:.1f}s, users {report.users}")
        results.append(ModelResult(name, fit_s, eval_s, report))
    return results


def run(
    data_dir: str | Path, config: RunConfig = RunConfig(), log: Callable[[str], None] = print
) -> RunResult:
    for name in config.models:
        if name not in MODEL_NAMES:
            raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODEL_NAMES)}")
    torch.manual_seed(config.seed)
    ml = load_movielens(data_dir)
    val_start, test_start = cutoffs_at_quantiles(
        ml.ratings, config.val_quantile, config.test_quantile
    )
    splits: Splits = split_by_time(
        ml.ratings,
        SplitConfig(
            val_start, test_start, cold_start_fraction=config.cold_start_fraction, seed=config.seed
        ),
    )
    catalogue = ml.movies["movieId"].to_list()
    result = RunResult(ml.summary(), splits.summary(), (val_start, test_start), config)
    log("validation (fitted on train):")
    result.validation = score_models(config, splits.train, splits.val, catalogue, log, ml)
    log("test (fitted on train + validation):")
    train_val = pl.concat([splits.train, splits.val])
    result.test = score_models(config, train_val, splits.test, catalogue, log, ml)
    return result


def machine() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        ram_text = f"{ram:.0f} GiB"
    except (ValueError, OSError, AttributeError):
        ram_text = "unknown"
    return {
        "os": platform.platform(),
        "cpu": f"{cpu}, {os.cpu_count()} threads",
        "ram": ram_text,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "polars": pl.__version__,
    }


COLUMNS = (
    ("recall", 10),
    ("recall", 100),
    ("ndcg", 10),
    ("ndcg", 100),
    ("mrr", 10),
    ("coverage", 100),
    ("long_tail_share", 10),
)


def results_table(results: list[ModelResult]) -> str:
    ks = set(results[0].report.ks) if results else set()
    cols = [(name, k) for name, k in COLUMNS if k in ks]
    header = "| model | " + " | ".join(f"{n}@{k}" for n, k in cols) + " | fit (s) | eval (s) |"
    rule = "|---" * (len(cols) + 3) + "|"
    rows = [
        f"| {r.name} | "
        + " | ".join(f"{r.report.get(n, k):.4f}" for n, k in cols)
        + f" | {r.fit_seconds:.1f} | {r.eval_seconds:.1f} |"
        for r in results
    ]
    return "\n".join([header, rule, *rows])


def groups_table(results: list[ModelResult]) -> str:
    """Recall and NDCG for each model on new and returning users separately."""
    ks = results[0].report.ks if results else ()
    cols = [(n, k) for n in ("recall", "ndcg") for k in ks]
    header = "| model | users | " + " | ".join(f"{n}@{k}" for n, k in cols) + " |"
    rule = "|---" * (len(cols) + 2) + "|"
    rows = []
    for r in results:
        for group, rep in r.report.groups.items():
            values = " | ".join(f"{rep.get(n, k):.4f}" for n, k in cols)
            rows.append(f"| {r.name}, {group} | {rep.users:,} | {values} |")
    return "\n".join([header, rule, *rows])


def markdown(result: RunResult, title: str, command: str, when: datetime | None = None) -> str:
    when = when or datetime.now(UTC)
    c = result.config
    lines = [
        f"## {title}",
        "",
        f"- Date: {when:%Y-%m-%d %H:%M} UTC",
        "- Machine: " + "; ".join(f"{k} {v}" for k, v in machine().items()),
        f"- Command: `{command}`",
        "- Data: " + ", ".join(f"{v:,} {k}" for k, v in result.data_summary.items()),
        "- Splits: " + ", ".join(f"{v:,} {k}" for k, v in result.split_summary.items()),
        f"- Cutoffs: validation from {result.cutoffs[0]:%Y-%m-%d}, "
        f"test from {result.cutoffs[1]:%Y-%m-%d}",
        f"- Settings: seed {c.seed}, ALS {c.als_factors} factors x {c.als_iterations} "
        f"iterations, co-occurrence {c.neighbors} neighbours"
        + (
            f", two-tower {c.tt_dim} dims x {c.tt_epochs} epochs, batch {c.tt_batch_size}, "
            f"lr {c.tt_lr}, at most {c.tt_max_per_user} examples per user"
            + (f" and {c.tt_max_examples} in all" if c.tt_max_examples else "")
            + f", first likes {'kept' if c.tt_min_history == 0 else 'dropped'}"
            + f", targets from the next {c.tt_horizon} like{'s' if c.tt_horizon > 1 else ''}"
            + f", item bias {'on' if c.tt_item_bias else 'off'}"
            if "two_tower" in c.models
            else ""
        ),
        "",
        "Test set, models refitted on train + validation:",
        "",
        results_table(result.test),
        "",
        "Validation set, models fitted on train:",
        "",
        results_table(result.validation),
        "",
        "By user group: new users liked nothing in the data the model was fitted on, "
        "returning users liked at least one movie.",
        "",
        "Test:",
        "",
        groups_table(result.test),
        "",
        "Validation:",
        "",
        groups_table(result.validation),
        "",
    ]
    return "\n".join(lines)


def append_results(path: str | Path, section: str) -> None:
    """Add a section to the results file, creating it with a heading if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "# Results\n\nEvery number here was printed by a script in `bench/`. "
            "Newest runs go at the bottom.\n\n"
        )
    with path.open("a") as f:
        f.write(section + "\n")
