"""Unit tests for :mod:`rag.data`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.data import Document, load_corpus, render_corpus_for_encoder


def test_document_render_concatenates_title_and_text():
    doc = Document(id="x", title="Cefaleia", specialty="Neuro", text="dor de cabeça")
    assert doc.render_for_encoder() == "Cefaleia. dor de cabeça"


def test_document_display_is_single_line():
    doc = Document(id="m-1", title="T", specialty="S", text="…")
    assert doc.display == "[m-1] S — T"


def test_load_corpus_round_trip(tmp_path: Path):
    payload = [
        {"id": "1", "title": "A", "specialty": "X", "text": "alpha"},
        {"id": "2", "title": "B", "specialty": "Y", "text": "beta"},
    ]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    docs = load_corpus(p)
    assert len(docs) == 2
    assert docs[0].id == "1"
    assert docs[1].title == "B"


def test_load_corpus_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "nope.json")


def test_load_corpus_rejects_non_list(tmp_path: Path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"id": "1"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_corpus(p)


def test_load_corpus_rejects_missing_keys(tmp_path: Path):
    p = tmp_path / "c.json"
    p.write_text(
        json.dumps([{"id": "1", "title": "A", "specialty": "X"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required keys"):
        load_corpus(p)


def test_render_corpus_for_encoder(fake_documents):
    rendered = render_corpus_for_encoder(fake_documents)
    assert rendered == [
        "Alpha. alpha alpha alpha",
        "Beta. beta beta beta",
        "Gamma. gamma gamma gamma",
        "Delta. delta delta delta",
    ]
