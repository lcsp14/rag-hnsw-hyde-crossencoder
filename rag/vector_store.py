"""FAISS-backed HNSW vector store.

We use ``IndexHNSWFlat`` with ``METRIC_INNER_PRODUCT``. Since we always feed
L2-normalized vectors (see :class:`rag.embeddings.Embedder`), inner product is
equivalent to cosine similarity.

The HNSW hyperparameters are exposed explicitly because the lab specifically
asks for their effect to be reasoned about:

- ``M``: max bidirectional neighbors per node on layers > 0. Layer 0 uses
  ``M_max0 = 2 * M``. Drives RAM consumption and search quality.
- ``ef_construction``: size of the candidate list during index *build*.
  Affects build cost and final recall; does NOT affect query-time RAM
  (the candidate buffer is transient).
- ``ef_search`` (``efSearch`` on the index): size of the candidate list at
  *query* time. Larger => slower & more accurate.

See ``docs/hnsw_analysis.md`` for the full memory analysis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np

from rag.data import Document

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoredDocument:
    """A document plus its similarity score."""

    document: Document
    score: float
    rank: int


class HNSWVectorStore:
    """Wraps a FAISS HNSW index alongside the original documents.

    The store is intentionally in-memory and ephemeral. For production we'd
    persist with ``faiss.write_index`` and store the docs in a sidecar file,
    but for this lab the corpus is small enough to rebuild on demand.
    """

    def __init__(
        self,
        dim: int,
        *,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        if m <= 0:
            raise ValueError("M must be positive")
        if ef_construction <= 0:
            raise ValueError("ef_construction must be positive")
        if ef_search <= 0:
            raise ValueError("ef_search must be positive")

        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        # METRIC_INNER_PRODUCT + normalized vectors == cosine similarity.
        self._index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        self._index.hnsw.efConstruction = ef_construction
        self._index.hnsw.efSearch = ef_search

        self._documents: list[Document] = []

    # ------------------------------------------------------------------ build

    def add(self, documents: Sequence[Document], vectors: np.ndarray) -> None:
        """Add documents and their pre-computed vectors to the index."""
        if len(documents) != len(vectors):
            raise ValueError(
                f"len(documents)={len(documents)} != len(vectors)={len(vectors)}"
            )
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32, copy=False)
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Vector dim {vectors.shape[1]} != index dim {self.dim}"
            )

        logger.info(
            "Indexing %d vectors with HNSW(M=%d, efConstruction=%d)",
            len(documents),
            self.m,
            self.ef_construction,
        )
        self._index.add(vectors)
        self._documents.extend(documents)

    # ------------------------------------------------------------------ query

    def search(self, query_vector: np.ndarray, k: int) -> list[ScoredDocument]:
        """Return top-``k`` documents by cosine similarity.

        Args:
            query_vector: 1-D array of shape ``(dim,)`` or 2-D ``(1, dim)``.
            k: number of results to return.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if not self._documents:
            return []

        if query_vector.ndim == 1:
            query_vector = query_vector[None, :]
        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype(np.float32, copy=False)

        k = min(k, len(self._documents))
        scores, indices = self._index.search(query_vector, k)

        results: list[ScoredDocument] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:  # FAISS pads with -1 when fewer hits than k
                continue
            results.append(
                ScoredDocument(
                    document=self._documents[idx],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    # ---------------------------------------------------------------- helpers

    def __len__(self) -> int:
        return len(self._documents)

    @property
    def documents(self) -> list[Document]:
        """Read-only view of indexed documents (in insertion order)."""
        return list(self._documents)

    def describe(self) -> dict:
        """Return a JSON-friendly summary of the index for logging/inspection."""
        return {
            "size": len(self),
            "dim": self.dim,
            "M": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "metric": "cosine (inner product on L2-normalized vectors)",
            "index_class": type(self._index).__name__,
        }
