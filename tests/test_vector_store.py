"""Unit tests for :mod:`rag.vector_store`."""

from __future__ import annotations

import numpy as np
import pytest

from rag.vector_store import HNSWVectorStore


def test_init_rejects_invalid_hyperparameters() -> None:
    with pytest.raises(ValueError):
        HNSWVectorStore(dim=4, m=0)
    with pytest.raises(ValueError):
        HNSWVectorStore(dim=4, ef_construction=0)
    with pytest.raises(ValueError):
        HNSWVectorStore(dim=4, ef_search=0)


def test_add_and_search_returns_exact_match(fake_documents, orthonormal_vectors):
    store = HNSWVectorStore(dim=4, m=8, ef_construction=40, ef_search=16)
    store.add(fake_documents, orthonormal_vectors)

    # Query identical to vector for d2 (axis 1).
    query = orthonormal_vectors[1]
    results = store.search(query, k=2)

    assert len(results) == 2
    assert results[0].document.id == "d2"
    # cosine similarity of identical normalized vectors is 1.0.
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[0].rank == 0


def test_search_respects_k(fake_documents, orthonormal_vectors):
    store = HNSWVectorStore(dim=4, m=8, ef_construction=40, ef_search=16)
    store.add(fake_documents, orthonormal_vectors)
    results = store.search(orthonormal_vectors[0], k=3)
    assert len(results) == 3
    ranks = [r.rank for r in results]
    assert ranks == [0, 1, 2]


def test_add_validates_lengths(fake_documents, orthonormal_vectors):
    store = HNSWVectorStore(dim=4, m=8, ef_construction=40, ef_search=16)
    with pytest.raises(ValueError):
        store.add(fake_documents[:2], orthonormal_vectors)


def test_add_validates_dim(fake_documents):
    store = HNSWVectorStore(dim=4, m=8, ef_construction=40, ef_search=16)
    bad_vectors = np.zeros((4, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        store.add(fake_documents, bad_vectors)


def test_search_on_empty_store_returns_empty():
    store = HNSWVectorStore(dim=4, m=8, ef_construction=40, ef_search=16)
    results = store.search(np.zeros(4, dtype=np.float32), k=5)
    assert results == []


def test_describe_exposes_hyperparameters():
    store = HNSWVectorStore(dim=8, m=16, ef_construction=100, ef_search=32)
    info = store.describe()
    assert info["M"] == 16
    assert info["ef_construction"] == 100
    assert info["ef_search"] == 32
    assert info["dim"] == 8
    assert info["size"] == 0
