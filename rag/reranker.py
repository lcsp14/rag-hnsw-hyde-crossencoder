"""Cross-encoder reranking stage.

The bi-encoder embeds query and document *independently* — fast, but loses
all cross-attention between the two texts. The cross-encoder takes the pair
``[CLS] query [SEP] document`` and runs full self-attention over both,
producing a single relevance score. Much more accurate, much slower —
which is why we only run it on the small set already returned by the
bi-encoder (the "narrow filter").

The lab specifies ``cross-encoder/ms-marco-MiniLM-L-6-v2``. That model was
fine-tuned on English MS MARCO, so it's not optimal for Portuguese text,
but it's what the spec asks for. A multilingual alternative is documented
in the README; you can swap it via ``RAG_CROSS_ENCODER_MODEL``.

We rerank against the ORIGINAL colloquial query, not the HyDE doc. The
HyDE doc was a means to an end — finding candidate passages. At rerank
time we want to know which candidate actually answers what the user asked.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from sentence_transformers import CrossEncoder

from rag.vector_store import ScoredDocument

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankedDocument:
    """A document with both bi-encoder and cross-encoder scores."""

    scored_document: ScoredDocument
    cross_encoder_score: float
    rank: int

    @property
    def document(self):  # noqa: D401 — passthrough
        """Underlying :class:`rag.data.Document`."""
        return self.scored_document.document

    @property
    def bi_encoder_score(self) -> float:
        """Score from the upstream bi-encoder retrieval."""
        return self.scored_document.score


class CrossEncoderReranker:
    """Reranks a candidate list using a cross-encoder model."""

    def __init__(self, model_name: str, *, device: str | None = None) -> None:
        logger.info("Loading cross-encoder %r", model_name)
        self.model_name = model_name
        self._model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int,
    ) -> list[RerankedDocument]:
        """Score every ``(query, candidate.text)`` pair and return the top.

        Args:
            query: The *original* colloquial query (not the HyDE doc).
            candidates: Output of :meth:`BiEncoderRetriever.retrieve`.
            top_k: How many to return after reranking.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []

        pairs = [[query, c.document.render_for_encoder()] for c in candidates]
        logger.info(
            "Cross-encoder reranking: %d pairs, returning top %d",
            len(pairs),
            top_k,
        )
        scores = self._model.predict(pairs)

        ordered = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        top = ordered[:top_k]
        return [
            RerankedDocument(
                scored_document=cand,
                cross_encoder_score=float(score),
                rank=i,
            )
            for i, (cand, score) in enumerate(top)
        ]
