"""How long retrieval takes per query, exact and approximate, and record it.

    python bench/run_latency.py
    python bench/run_latency.py --items 1000000 --record "Retrieval latency, 1M items"
    python bench/run_latency.py --vectors data/ml32m-vectors.npz \
        --record "Retrieval latency, MovieLens 32M"

Retrieval is two parts: the user tower turns a history into a vector, then a
search finds the closest item vectors. This times both:

- the user tower on one user with a full 50-movie history, untrained (its
  speed doesn't depend on the weights);
- each search method, exact and approximate, one query at a time (p50, p95
  and p99 in milliseconds) and in batches of 256 (queries per second), with
  overlap@100 against exact search so speed is never quoted without what it
  costs in results.

Without ``--vectors`` the item vectors are generated: unit vectors in tight
clusters around 256 random centres, and queries close to random items. The
clusters are tight enough that approximate search keeps most of the exact
top 100, as it does on the MovieLens vectors; the overlap column on generated
data shows the method works, and ``bench/run_ann.py`` measures it on real
vectors. With ``--vectors`` they come from a
file that ``bench/run_ann.py --save-vectors`` writes from a trained model.
Indexes are built on every core; searches run on ``--threads`` threads
(default 1, the single-request case).
"""

from __future__ import annotations

import argparse
import shlex
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F

from shortlist.eval.runner import append_results, machine
from shortlist.retrieval.ann import IndexConfig, ItemIndex, overlap_at_k
from shortlist.retrieval.inputs import UserInputs, Vocab
from shortlist.retrieval.model import TowerConfig, TwoTower

RESULTS = Path(__file__).with_name("RESULTS.md")

METHODS = [
    ("exact, torch matmul + topk", None),
    ("exact, faiss flat", IndexConfig("flat")),
    ("hnsw ef_search=64", IndexConfig("hnsw", ef_search=64)),
    ("hnsw ef_search=256", IndexConfig("hnsw", ef_search=256)),
    ("ivf nprobe=8", IndexConfig("ivf", nprobe=8)),
    ("ivf nprobe=32", IndexConfig("ivf", nprobe=32)),
]


def clustered(n_items: int, n_queries: int, dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    g = torch.Generator().manual_seed(seed)
    centres = F.normalize(torch.randn(256, dim, generator=g), dim=-1)
    pick = torch.randint(0, 256, (n_items,), generator=g)
    items = F.normalize(centres[pick] + 0.15 * torch.randn(n_items, dim, generator=g), dim=-1)
    near = torch.randint(0, n_items, (n_queries,), generator=g)
    queries = F.normalize(items[near] + 0.05 * torch.randn(n_queries, dim, generator=g), dim=-1)
    return items.numpy(), queries.numpy()


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p * len(xs)) - 1))]


def exact_torch(items: torch.Tensor, q: torch.Tensor, k: int) -> np.ndarray:
    return torch.topk(q @ items.T, k).indices.numpy()


def user_tower_latency(n_items: int, history: int, reps: int) -> list[float]:
    vocab = Vocab(tuple(range(1, n_items + 1)), tuple(f"g{i}" for i in range(20)), ())
    model = TwoTower(vocab, TowerConfig(history_len=history)).eval()
    users = UserInputs.from_histories([list(range(1, history + 1))], vocab, history)
    times = []
    with torch.no_grad():
        for _ in range(reps):
            start = time.perf_counter()
            model.users(users)
            times.append(time.perf_counter() - start)
    return times


def run(a: argparse.Namespace) -> dict:
    cores = faiss.omp_get_max_threads()
    if a.vectors:
        data = np.load(a.vectors)
        items = np.ascontiguousarray(data["items"], dtype=np.float32)
        queries = np.ascontiguousarray(data["users"][: a.queries], dtype=np.float32)
        source = f"vectors from {a.vectors}"
    else:
        items, queries = clustered(a.items, a.queries, a.dim, a.seed)
        source = "generated: unit vectors in tight clusters around 256 centres, queries near items"
    ids = list(range(len(items)))
    k = a.k
    items_t, queries_t = torch.from_numpy(items), torch.from_numpy(queries)
    exact = exact_torch(items_t, queries_t, k)
    rows = []
    for name, cfg in METHODS:
        faiss.omp_set_num_threads(cores)
        start = time.perf_counter()
        index = None if cfg is None else ItemIndex.build(items, ids, cfg)
        built = time.perf_counter() - start
        faiss.omp_set_num_threads(a.threads)
        torch.set_num_threads(a.threads)

        def search(q: np.ndarray, index=index) -> np.ndarray:
            if index is None:
                return exact_torch(items_t, torch.from_numpy(q), k)
            return index.search(q, k)[0]

        search(queries[:8])  # warm up
        single = []
        for i in range(len(queries)):
            start = time.perf_counter()
            search(queries[i : i + 1])
            single.append(time.perf_counter() - start)
        start = time.perf_counter()
        found = np.concatenate([search(queries[b : b + 256]) for b in range(0, len(queries), 256)])
        batched = len(queries) / (time.perf_counter() - start)
        rows.append(
            {
                "method": name,
                "p50 (ms)": 1000 * pct(single, 0.5),
                "p95 (ms)": 1000 * pct(single, 0.95),
                "p99 (ms)": 1000 * pct(single, 0.99),
                "batched (queries/s)": batched,
                "overlap@100": overlap_at_k(found, exact, k),
                "build (s)": built,
            }
        )
        print(f"{name}: p50 {rows[-1]['p50 (ms)']:.3f} ms", file=sys.stderr)
    tower = user_tower_latency(len(items), 50, min(len(queries), 500))
    return {
        "source": source,
        "items": len(items),
        "dim": items.shape[1],
        "queries": len(queries),
        "rows": rows,
        "tower": (1000 * statistics.median(tower), 1000 * pct(tower, 0.99)),
    }


def markdown(r: dict, a: argparse.Namespace, title: str, command: str) -> str:
    cols = ["p50 (ms)", "p95 (ms)", "p99 (ms)", "batched (queries/s)", "overlap@100", "build (s)"]
    lines = [
        f"## {title}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "- Machine: "
        + "; ".join(f"{k} {v}" for k, v in machine().items())
        + f"; faiss {faiss.__version__}",
        f"- Command: `{command}`",
        f"- Data: {r['items']:,} item vectors of {r['dim']} numbers, {r['queries']:,} queries, "
        f"top {a.k}; {r['source']}",
        f"- Threads: {a.threads} for search, all cores for building. Single-query times "
        "cover the search alone; batched searches 256 queries per call",
        f"- User tower, one user with a 50-movie history: p50 {r['tower'][0]:.3f} ms, "
        f"p99 {r['tower'][1]:.3f} ms",
        "",
        "| method | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for row in r["rows"]:
        cells = []
        for c in cols:
            v = row[c]
            cells.append(
                f"{v:.0f}"
                if c.startswith("batched")
                else f"{v:.4f}"
                if c == "overlap@100"
                else f"{v:.3f}"
                if "ms" in c
                else f"{v:.2f}"
            )
        lines.append(f"| {row['method']} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--items",
        type=int,
        default=87_585,
        help="generated item vectors (MovieLens 32M has 87,585)",
    )
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--queries", type=int, default=2000)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vectors", help="an .npz with 'items' and 'users' arrays from run_ann.py")
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.queries < 1 or a.k < 1:
        raise SystemExit("--queries and --k must be positive")
    command = shlex.join(["python", "bench/run_latency.py", *argv])
    section = markdown(run(a), a, a.record or "Retrieval latency", command)
    print(section)
    if a.record:
        append_results(a.results, section)
        print(f"appended to {a.results}")
    return section


if __name__ == "__main__":
    main()
