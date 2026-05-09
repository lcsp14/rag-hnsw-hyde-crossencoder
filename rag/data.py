"""Corpus loading utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Document:
    """A single retrievable unit (fragment of a manual)."""

    id: str
    title: str
    specialty: str
    text: str

    @property
    def display(self) -> str:
        """Human-readable single-line preview."""
        return f"[{self.id}] {self.specialty} — {self.title}"

    def render_for_encoder(self) -> str:
        """Text passed to the embedding model.

        We concatenate title and body so that very short queries hitting a
        title-mentioned condition still benefit from the title signal.
        """
        return f"{self.title}. {self.text}"


def load_corpus(path: Path) -> list[Document]:
    """Load a JSON corpus into :class:`Document` instances.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: if the file is malformed or missing required keys.
    """
    if not path.exists():
        raise FileNotFoundError(f"Corpus not found at {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, list):
        raise ValueError("Corpus root must be a JSON list of documents")

    return [_parse(item, index=i) for i, item in enumerate(raw)]


def _parse(item: dict, *, index: int) -> Document:
    required = {"id", "title", "specialty", "text"}
    missing = required - item.keys()
    if missing:
        raise ValueError(
            f"Document at index {index} is missing required keys: {sorted(missing)}"
        )
    return Document(
        id=str(item["id"]),
        title=str(item["title"]),
        specialty=str(item["specialty"]),
        text=str(item["text"]),
    )


def render_corpus_for_encoder(docs: Iterable[Document]) -> list[str]:
    """Convenience: prepare all docs for the embedding model in one pass."""
    return [d.render_for_encoder() for d in docs]
