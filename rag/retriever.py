"""Bi-encoder retrieval stage.

This is the "wide funnel": cheap, fast, recall-oriented. Given any text
(either the raw query or the HyDE hypothetical document), it returns the
top-``k`` documents from the HNSW index by cosine similarity.

The whole point of having a separate class — instead of just calling the
store directly — is to keep the orchestration honest: the pipeline doesn't
need to know whether we're feeding it the raw query or a HyDE-enriched one.
"""

from __future__ import annotations

import logging

from rag.embeddings import Embedder
from rag.vector_store import HNSWVectorStore, ScoredDocument

logger = logging.getLogger(__name__)


class BiEncoderRetriever:
    """Encodes a text and queries the HNSW index."""

    def __init__(self, embedder: Embedder, store: HNSWVectorStore) -> None:
        if embedder.dim != store.dim:
            raise ValueError(
                f"Embedder dim {embedder.dim} != store dim {store.dim}; "
                "did you change the embedding model after building the index?"
            )
        self._embedder = embedder
        self._store = store

    def retrieve(self, text: str, *, k: int) -> list[ScoredDocument]:
        """Encode ``text`` and return the top-``k`` nearest documents.

        The text is encoded with the ``query`` role — which is correct for
        both the raw colloquial query and the HyDE hypothetical document.
        The hypothetical doc plays the *role* of a query in our pipeline:
        it never gets indexed; it only gets compared against indexed passages.
        """
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")

        logger.info("Bi-encoder retrieval: k=%d, query_len=%d", k, len(text))
        vector = self._embedder.encode_one(text, role="query")
        return self._store.search(vector, k=k)
