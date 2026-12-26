"""Approximate nearest-neighbour search over the item vectors, with FAISS.

Retrieval scores a user against every movie with a dot product. That is fine
for 87,000 movies on one machine, but a catalogue in the millions needs an
index that looks at a small part of it. Both towers output unit vectors, so
the dot product is the cosine similarity and every index here searches by
inner product.

Three kinds of index:

- ``flat``: exact search, every vector scanned. The reference the others are
  measured against.
- ``hnsw``: a graph where each vector links to ``m`` neighbours on several
  layers; a search walks it greedily, keeping ``ef_search`` candidates.
  Larger ``ef_search`` finds more of the true neighbours and costs more.
- ``ivf``: vectors clustered into ``nlist`` cells by k-means; a search scans
  only the ``nprobe`` cells nearest the query. Larger ``nprobe`` finds more
  and costs more.

:func:`overlap_at_k` measures what an approximate index loses: the share of
exact search's top k it also returns.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
import torch

KINDS = ("flat", "hnsw", "ivf")


@dataclass(frozen=True)
class IndexConfig:
    kind: str = "hnsw"
    m: int = 32  # HNSW links per vector
    ef_construction: int = 200
    ef_search: int = 128
    nlist: int | None = None  # IVF cells; None means about 4 * sqrt(n)
    nprobe: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if min(self.m, self.ef_construction, self.ef_search, self.nprobe) <= 0:
            raise ValueError(f"index settings must be positive: {self}")
        if self.nlist is not None and self.nlist <= 0:
            raise ValueError("nlist must be positive")

    def describe(self) -> str:
        if self.kind == "hnsw":
            return f"hnsw m={self.m} ef_search={self.ef_search}"
        if self.kind == "ivf":
            return f"ivf nlist={self.nlist or 'auto'} nprobe={self.nprobe}"
        return "flat (exact)"


def _array(vecs: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(vecs, torch.Tensor):
        vecs = vecs.detach().cpu().numpy()
    return np.ascontiguousarray(vecs, dtype=np.float32)


class ItemIndex:
    """A FAISS index over item vectors that answers with movie ids."""

    def __init__(self, index: faiss.Index, movie_ids: list[int], config: IndexConfig) -> None:
        if index.ntotal != len(movie_ids):
            raise ValueError(f"index holds {index.ntotal} vectors for {len(movie_ids)} movies")
        self.index = index
        self.movie_ids = list(movie_ids)
        self.config = config

    @classmethod
    def build(
        cls,
        item_vecs: torch.Tensor | np.ndarray,
        movie_ids: list[int],
        config: IndexConfig = IndexConfig(),
    ) -> ItemIndex:
        x = _array(item_vecs)
        if x.ndim != 2 or x.shape[0] != len(movie_ids) or x.shape[0] == 0:
            raise ValueError(f"need one vector per movie, got {x.shape} for {len(movie_ids)}")
        dim = x.shape[1]
        if config.kind == "flat":
            index = faiss.IndexFlatIP(dim)
        elif config.kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, config.m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = config.ef_construction
            index.hnsw.efSearch = config.ef_search
        else:
            nlist = config.nlist or max(1, int(4 * np.sqrt(len(x))))
            # k-means needs some vectors per cell; FAISS warns below 39.
            nlist = min(nlist, max(1, len(x) // 39))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.cp.seed = config.seed
            index.train(x)
            index.nprobe = min(config.nprobe, nlist)
        index.add(x)
        return cls(index, movie_ids, config)

    def __len__(self) -> int:
        return self.index.ntotal

    def search(self, user_vecs: torch.Tensor | np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The k best catalogue rows and their scores for each user, best first.

        Rows are positions in ``movie_ids``; -1 marks a slot the index
        couldn't fill (an IVF search whose cells hold fewer than k vectors).
        """
        k = min(k, len(self))
        scores, rows = self.index.search(_array(user_vecs), k)
        return rows, scores

    def search_ids(self, user_vecs: torch.Tensor | np.ndarray, k: int) -> list[list[int]]:
        rows, _ = self.search(user_vecs, k)
        return [[self.movie_ids[r] for r in row if r >= 0] for row in rows]

    def save(self, path: str | Path) -> None:
        """Write ``<path>.faiss`` and ``<path>.json`` (the movie ids and settings)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path.with_suffix(".faiss")))
        meta = {"config": asdict(self.config), "movie_ids": self.movie_ids}
        path.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> ItemIndex:
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        config = IndexConfig(**meta["config"])
        index = faiss.read_index(str(path.with_suffix(".faiss")))
        # Search-time settings aren't always kept in the file; set them again.
        if config.kind == "hnsw":
            index.hnsw.efSearch = config.ef_search
        elif config.kind == "ivf":
            index.nprobe = min(config.nprobe, index.nlist)
        return cls(index, meta["movie_ids"], config)


def overlap_at_k(approx: np.ndarray, exact: np.ndarray, k: int) -> float:
    """Mean share of exact search's top k rows that the approximate search
    also put in its top k: 1.0 means nothing was lost."""
    if approx.shape[0] != exact.shape[0] or exact.shape[1] < k:
        raise ValueError(f"need {exact.shape[0]} rows of at least {k} results each")
    hits = 0
    for a, e in zip(approx[:, :k], exact[:, :k], strict=True):
        hits += len(set(a.tolist()) & set(e.tolist()) - {-1})
    return hits / (k * exact.shape[0])
