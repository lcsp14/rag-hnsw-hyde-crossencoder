"""Run the full RAG pipeline against a few example queries.

Prints — as required by the lab spec — both the top-10 results from the
bi-encoder stage and the top-3 surviving the cross-encoder filter.

Usage:
    $ python scripts/run_demo.py                  # with HyDE (needs OPENAI_API_KEY)
    $ python scripts/run_demo.py --no-hyde        # skip HyDE
    $ python scripts/run_demo.py -q "minha query" # custom query
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag.config import get_settings
from rag.data import load_corpus
from rag.embeddings import Embedder
from rag.hyde import HyDETransformer
from rag.pipeline import RAGPipeline, RetrievalResult
from rag.reranker import CrossEncoderReranker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# Silence the noisier libraries unless something goes wrong
for noisy in ("httpx", "openai", "sentence_transformers", "transformers"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

console = Console()

DEFAULT_QUERIES = [
    "dor de cabeça latejante e luz incomodando",
    "estou com muita azia depois de comer, queimação subindo do peito",
    "tô cansado o tempo todo, sentindo muito frio, ganhei peso sem motivo",
    "respiração ofegante e chiado no peito quando subo escada",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-q",
        "--query",
        action="append",
        help="Custom query (can be repeated). Defaults to a curated list.",
    )
    parser.add_argument(
        "--no-hyde",
        action="store_true",
        help="Skip the HyDE stage; embed the raw query directly.",
    )
    return parser.parse_args()


def render_hyde(result: RetrievalResult) -> None:
    if result.hyde is None:
        console.print(
            Panel(
                "[yellow]HyDE skipped — embedding the raw query directly.[/yellow]",
                title="Step 2: HyDE",
                border_style="yellow",
            )
        )
        return
    console.print(
        Panel(
            f"[bold]Original query:[/bold]\n{result.hyde.original_query}\n\n"
            f"[bold]Hypothetical document (search anchor):[/bold]\n"
            f"{result.hyde.hypothetical_document}",
            title="Step 2: HyDE — query → hypothetical technical doc",
            border_style="cyan",
        )
    )


def render_bi_encoder(result: RetrievalResult) -> None:
    table = Table(
        title="Step 3: Bi-encoder top-10 (wide funnel, cosine via HNSW)",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Rank", justify="right", width=4)
    table.add_column("Score", justify="right", width=8)
    table.add_column("ID", width=8)
    table.add_column("Specialty", width=18)
    table.add_column("Title")
    for r in result.bi_encoder_results:
        table.add_row(
            str(r.rank + 1),
            f"{r.score:.4f}",
            r.document.id,
            r.document.specialty,
            r.document.title,
        )
    console.print(table)


def render_rerank(result: RetrievalResult) -> None:
    table = Table(
        title="Step 4: Cross-encoder top-3 (narrow filter, deep attention)",
        show_header=True,
        header_style="bold green",
    )
    table.add_column("Rank", justify="right", width=4)
    table.add_column("CE score", justify="right", width=10)
    table.add_column("Bi-enc", justify="right", width=8)
    table.add_column("ID", width=8)
    table.add_column("Specialty", width=18)
    table.add_column("Title")
    for r in result.reranked_results:
        table.add_row(
            str(r.rank + 1),
            f"{r.cross_encoder_score:.4f}",
            f"{r.bi_encoder_score:.4f}",
            r.document.id,
            r.document.specialty,
            r.document.title,
        )
    console.print(table)

    for r in result.reranked_results:
        console.print(
            Panel(
                r.document.text,
                title=f"#{r.rank + 1} — {r.document.display}",
                border_style="green",
            )
        )


def main() -> int:
    args = parse_args()
    settings = get_settings()
    queries = args.query or DEFAULT_QUERIES

    console.rule("[bold cyan]Step 1: Building HNSW index")
    documents = load_corpus(settings.corpus_path)
    console.print(f"Corpus: [bold]{len(documents)}[/bold] documents")

    embedder = Embedder(settings.embedding_model)
    reranker = CrossEncoderReranker(settings.cross_encoder_model)

    use_hyde = not args.no_hyde
    hyde: HyDETransformer | None = None
    if use_hyde:
        if not settings.openai_api_key:
            console.print(
                "[yellow]Warning:[/yellow] OPENAI_API_KEY not set — "
                "running with HyDE disabled."
            )
            use_hyde = False
        else:
            hyde = HyDETransformer(
                api_key=settings.openai_api_key,
                model=settings.hyde_model,
            )

    pipeline = RAGPipeline.build(
        documents=documents,
        embedder=embedder,
        reranker=reranker,
        settings=settings,
        hyde=hyde,
    )

    config_table = Table(title="Pipeline config", show_header=False)
    for k, v in pipeline.describe().items():
        config_table.add_row(str(k), str(v))
    console.print(config_table)

    for query in queries:
        console.rule(f"[bold]Query:[/bold] {query}")
        result = pipeline.run(query, use_hyde=use_hyde)
        render_hyde(result)
        render_bi_encoder(result)
        render_rerank(result)

    console.rule("[bold green]Done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
