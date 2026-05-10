"""RAG pipeline with HNSW indexing, HyDE query transformation and Cross-Encoder reranking.

Submodules are imported lazily on first attribute access so that downstream
code that only needs e.g. :class:`rag.data.Document` doesn't pay the cost of
loading ``sentence_transformers`` / ``torch``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

__version__ = "1.0.0"

# Maps the public attribute -> (submodule, attribute_in_submodule).
_LAZY_EXPORTS = {
    "Settings": ("rag.config", "Settings"),
    "get_settings": ("rag.config", "get_settings"),
    "Document": ("rag.data", "Document"),
    "load_corpus": ("rag.data", "load_corpus"),
    "Embedder": ("rag.embeddings", "Embedder"),
    "HNSWVectorStore": ("rag.vector_store", "HNSWVectorStore"),
    "HyDETransformer": ("rag.hyde", "HyDETransformer"),
    "BiEncoderRetriever": ("rag.retriever", "BiEncoderRetriever"),
    "CrossEncoderReranker": ("rag.reranker", "CrossEncoderReranker"),
    "RAGPipeline": ("rag.pipeline", "RAGPipeline"),
    "RetrievalResult": ("rag.pipeline", "RetrievalResult"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str):  # PEP 562 module-level __getattr__
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        return getattr(import_module(module_path), attr)
    raise AttributeError(f"module 'rag' has no attribute {name!r}")


if TYPE_CHECKING:  # imports purely for type checkers — never executed at runtime
    from rag.config import Settings, get_settings
    from rag.data import Document, load_corpus
    from rag.embeddings import Embedder
    from rag.hyde import HyDETransformer
    from rag.pipeline import RAGPipeline, RetrievalResult
    from rag.reranker import CrossEncoderReranker
    from rag.retriever import BiEncoderRetriever
    from rag.vector_store import HNSWVectorStore
