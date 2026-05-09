"""Bi-encoder embedding wrapper.

Uses ``sentence-transformers`` so the project runs offline-friendly with a
HuggingFace model. The default (``intfloat/multilingual-e5-small``) handles
Portuguese well — a requirement since both the corpus and queries are in pt-BR.

E5-family models expect role prefixes:
    - ``query: <text>`` for queries (and the hypothetical doc, which plays the
      role of an enriched query in HyDE)
    - ``passage: <text>`` for corpus documents

We apply this transparently so callers don't have to worry about it.
"""

from __future__ import annotations

import logging
from typing import Iterable, Literal

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EncodeRole = Literal["query", "passage"]

# Models that follow the E5 prefix convention.
_E5_FAMILY_PREFIXES = ("intfloat/e5-", "intfloat/multilingual-e5-")


class Embedder:
    """Encodes text into dense vectors, L2-normalized for cosine similarity.

    L2-normalization lets us use FAISS' inner-product metric as cosine, which
    is what the HNSW index expects.
    """

    def __init__(self, model_name: str, *, device: str | None = None) -> None:
        self.model_name = model_name
        logger.info("Loading embedding model %r", model_name)
        self._model = SentenceTransformer(model_name, device=device)
        self._uses_e5_prefix = any(
            model_name.startswith(p) for p in _E5_FAMILY_PREFIXES
        )

    @property
    def dim(self) -> int:
        """Output embedding dimensionality."""
        return int(self._model.get_sentence_embedding_dimension())

    def encode(
        self,
        texts: Iterable[str],
        *,
        role: EncodeRole = "passage",
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode an iterable of texts into a (N, dim) float32 array.

        Args:
            texts: Strings to encode.
            role: ``"query"`` or ``"passage"``. For E5 models the appropriate
                prefix is prepended automatically; otherwise it's ignored.
            batch_size: SentenceTransformers internal batch size.
            show_progress: Display a tqdm progress bar.
        """
        texts = list(texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        if self._uses_e5_prefix:
            prefix = "query: " if role == "query" else "passage: "
            texts = [prefix + t for t in texts]

        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return vectors.astype(np.float32, copy=False)

    def encode_one(self, text: str, *, role: EncodeRole = "query") -> np.ndarray:
        """Encode a single text. Returns a 1-D vector of shape (dim,)."""
        return self.encode([text], role=role)[0]
