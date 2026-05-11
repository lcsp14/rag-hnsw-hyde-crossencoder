"""Unit tests for :mod:`rag.config`."""

from __future__ import annotations

import pytest

from rag import config as cfg


def test_get_settings_defaults(monkeypatch: pytest.MonkeyPatch):
    # Wipe any user-set env so we test the defaults.
    for key in (
        "RAG_EMBEDDING_MODEL",
        "RAG_CROSS_ENCODER_MODEL",
        "RAG_HYDE_MODEL",
        "RAG_HNSW_M",
        "RAG_HNSW_EF_CONSTRUCTION",
        "RAG_HNSW_EF_SEARCH",
        "RAG_TOP_K_RETRIEVAL",
        "RAG_TOP_K_RERANK",
        "RAG_CORPUS_PATH",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg.get_settings.cache_clear()

    s = cfg.get_settings()
    assert s.embedding_model == "intfloat/multilingual-e5-small"
    assert s.cross_encoder_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert s.hnsw_m == 32
    assert s.hnsw_ef_construction == 200
    assert s.top_k_retrieval == 10
    assert s.top_k_rerank == 3


def test_get_settings_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_HNSW_M", "64")
    monkeypatch.setenv("RAG_HNSW_EF_CONSTRUCTION", "400")
    monkeypatch.setenv("RAG_TOP_K_RETRIEVAL", "20")
    cfg.get_settings.cache_clear()

    s = cfg.get_settings()
    assert s.hnsw_m == 64
    assert s.hnsw_ef_construction == 400
    assert s.top_k_retrieval == 20


def test_env_int_invalid_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_HNSW_M", "not-a-number")
    cfg.get_settings.cache_clear()
    with pytest.raises(ValueError, match="must be int"):
        cfg.get_settings()
