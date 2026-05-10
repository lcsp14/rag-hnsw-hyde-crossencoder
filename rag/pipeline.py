"""End-to-end RAG pipeline orchestration.

Wires the four stages described in the lab:

1. **Index** — :class:`rag.vector_store.HNSWVectorStore` built from the corpus.
2. **HyDE** — :class:`rag.hyde.HyDETransformer` generates a hypothetical
   technical document for the colloquial query (optional; can be skipped).
3. **Retrieve** — :class:`rag.retriever.BiEncoderRetriever` returns the
   top-K candidates (wide funnel).
4. **Rerank** — :class:`rag.reranker.CrossEncoderReranker` returns the
   top-N final results (narrow filter).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from rag.config import Settings
from rag.data import Document
from rag.embeddings import Embedder
from rag.hyde import HyDEResult, HyDETransformer
from rag.reranker import CrossEncoderReranker, RerankedDocument
from rag.retriever import BiEncoderRetriever
from rag.vector_store import HNSWVectorStore, ScoredDocument

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Full audit trail of a pipeline run.

    Keeping every intermediate output around makes the pipeline inspectable:
    you can print exactly what HyDE produced, what the bi-encoder pulled, and
    what the cross-encoder kept.
    """

    query: str
    hyde: HyDEResult | None
    search_text: str
    bi_encoder_results: list[ScoredDocument]
    reranked_results: list[RerankedDocument]

    @property
    def top_documents(self) -> list[Document]:
        """Final documents that would be injected into the answer LLM context."""
        return [r.document for r in self.reranked_results]


class RAGPipeline:
    """High-level facade over the four pipeline stages."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: HNSWVectorStore,
        reranker: CrossEncoderReranker,
        hyde: HyDETransformer | None = None,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._retriever = BiEncoderRetriever(embedder, store)
        self._reranker = reranker
        self._hyde = hyde
        self._settings = settings

    # ----------------------------------------------------------------- build

    @classmethod
    def build(
        cls,
        *,
        documents: Sequence[Document],
        embedder: Embedder,
        reranker: CrossEncoderReranker,
        settings: Settings,
        hyde: HyDETransformer | None = None,
    ) -> "RAGPipeline":
        """Construct and populate the HNSW store, then wire everything."""
        store = HNSWVectorStore(
            dim=embedder.dim,
            m=settings.hnsw_m,
            ef_construction=settings.hnsw_ef_construction,
            ef_search=settings.hnsw_ef_search,
        )
        vectors = embedder.encode(
            [d.render_for_encoder() for d in documents],
            role="passage",
            show_progress=False,
        )
        store.add(list(documents), vectors)

        return cls(
            embedder=embedder,
            store=store,
            reranker=reranker,
            hyde=hyde,
            settings=settings,
        )

    # ------------------------------------------------------------------ run

    def run(self, query: str, *, use_hyde: bool = True) -> RetrievalResult:
        """Execute the full pipeline for a single query.

        Args:
            query: The user's colloquial query.
            use_hyde: If True (and a HyDE transformer is configured), the
                search vector is built from the hypothetical document.
                If False, the raw query is embedded directly — useful for
                comparing the impact of HyDE.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        hyde_result: HyDEResult | None = None
        if use_hyde and self._hyde is not None:
            hyde_result = self._hyde.transform(query)
            search_text = hyde_result.hypothetical_document
        else:
            if use_hyde and self._hyde is None:
                logger.warning(
                    "HyDE requested but no transformer configured; "
                    "falling back to raw query."
                )
            search_text = query

        bi_results = self._retriever.retrieve(
            search_text, k=self._settings.top_k_retrieval
        )
        reranked = self._reranker.rerank(
            query,  # rerank against original query, not the HyDE doc
            bi_results,
            top_k=self._settings.top_k_rerank,
        )

        return RetrievalResult(
            query=query,
            hyde=hyde_result,
            search_text=search_text,
            bi_encoder_results=bi_results,
            reranked_results=reranked,
        )

    # ---------------------------------------------------------------- intro

    def describe(self) -> dict:
        """Return a JSON-friendly snapshot of the pipeline configuration."""
        return {
            "store": self._store.describe(),
            "embedding_model": self._embedder.model_name,
            "cross_encoder_model": self._reranker.model_name,
            "hyde_enabled": self._hyde is not None,
            "top_k_retrieval": self._settings.top_k_retrieval,
            "top_k_rerank": self._settings.top_k_rerank,
        }
