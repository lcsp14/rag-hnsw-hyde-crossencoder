"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from rag.data import Document


@pytest.fixture
def fake_documents() -> list[Document]:
    """A tiny synthetic corpus, doesn't need a real model to be useful."""
    return [
        Document(id="d1", title="Alpha", specialty="X", text="alpha alpha alpha"),
        Document(id="d2", title="Beta", specialty="Y", text="beta beta beta"),
        Document(id="d3", title="Gamma", specialty="Z", text="gamma gamma gamma"),
        Document(id="d4", title="Delta", specialty="X", text="delta delta delta"),
    ]


@pytest.fixture
def orthonormal_vectors() -> np.ndarray:
    """4 deterministic orthogonal unit vectors in a 4-D space."""
    return np.eye(4, dtype=np.float32)
