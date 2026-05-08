"""Configuration module.

All tunables live here so the rest of the codebase doesn't hardcode model names
or HNSW hyperparameters. Values can be overridden via environment variables
(see .env.example).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CORPUS_PATH = DATA_DIR / "medical_manuals.json"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration.

    Attributes:
        embedding_model: Bi-encoder model used to encode corpus and queries.
            Multilingual by default since the corpus and queries are in pt-BR.
        cross_encoder_model: Cross-encoder used at the reranking stage. The lab
            requires ``cross-encoder/ms-marco-MiniLM-L-6-v2``.
        hyde_model: OpenAI model used to generate the hypothetical document.
        hnsw_m: ``M`` parameter — max bidirectional neighbors per node on
            non-zero layers; layer 0 uses ``2*M``. Higher M -> denser graph,
            better recall, more RAM.
        hnsw_ef_construction: Size of the dynamic candidate list during
            index construction. Only affects build cost and final recall.
        hnsw_ef_search: Size of the candidate list at query time. Higher ->
            slower but more accurate search.
        top_k_retrieval: How many docs the bi-encoder returns (funnel width).
        top_k_rerank: How many docs survive the cross-encoder filter.
        corpus_path: JSON file containing the corpus.
    """

    embedding_model: str = "intfloat/multilingual-e5-small"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hyde_model: str = "gpt-4o-mini"

    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    top_k_retrieval: int = 10
    top_k_rerank: int = 3

    corpus_path: Path = DEFAULT_CORPUS_PATH

    openai_api_key: str | None = None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Env var {name!r} must be int, got {raw!r}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from environment, cached for the process lifetime."""
    load_dotenv(override=False)
    return Settings(
        embedding_model=os.getenv(
            "RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        ),
        cross_encoder_model=os.getenv(
            "RAG_CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
        hyde_model=os.getenv("RAG_HYDE_MODEL", "gpt-4o-mini"),
        hnsw_m=_env_int("RAG_HNSW_M", 32),
        hnsw_ef_construction=_env_int("RAG_HNSW_EF_CONSTRUCTION", 200),
        hnsw_ef_search=_env_int("RAG_HNSW_EF_SEARCH", 64),
        top_k_retrieval=_env_int("RAG_TOP_K_RETRIEVAL", 10),
        top_k_rerank=_env_int("RAG_TOP_K_RERANK", 3),
        corpus_path=Path(os.getenv("RAG_CORPUS_PATH", str(DEFAULT_CORPUS_PATH))),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
