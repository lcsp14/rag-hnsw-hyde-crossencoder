"""Build the HNSW index and print a summary.

Useful as a smoke test to verify your environment, model downloads and corpus
loading all work before running the full demo (which also needs an OpenAI key
for HyDE).

    $ python scripts/build_index.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow running this script without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from rag.config import get_settings
from rag.data import load_corpus
from rag.embeddings import Embedder
from rag.vector_store import HNSWVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

console = Console()


def main() -> int:
    settings = get_settings()
    console.rule("[bold cyan]Building HNSW index")

    documents = load_corpus(settings.corpus_path)
    console.print(f"Loaded [bold]{len(documents)}[/bold] documents from {settings.corpus_path}")

    embedder = Embedder(settings.embedding_model)
    console.print(f"Embedder dim = [bold]{embedder.dim}[/bold]")

    vectors = embedder.encode(
        [d.render_for_encoder() for d in documents],
        role="passage",
        show_progress=True,
    )

    store = HNSWVectorStore(
        dim=embedder.dim,
        m=settings.hnsw_m,
        ef_construction=settings.hnsw_ef_construction,
        ef_search=settings.hnsw_ef_search,
    )
    store.add(documents, vectors)

    table = Table(title="Index summary", show_header=True, header_style="bold magenta")
    table.add_column("Property")
    table.add_column("Value")
    for k, v in store.describe().items():
        table.add_row(str(k), str(v))
    console.print(table)

    console.rule("[bold green]Done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
