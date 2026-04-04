"""Command-line entry points.

Usage:
    python -m hybrid_rag.ingest                       # build corpus + index
    python -m hybrid_rag.query "your question"        # ask a question
    python -m hybrid_rag.eval                          # run eval harness

We also expose a `typer` app (`hybrid-rag` via the pyproject script)
but keep the `python -m` entry points as the canonical interface
because they have zero installation friction.
"""

from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.table import Table

from .rerank import CrossEncoderReranker
from .retrieve import HybridRetriever

app = typer.Typer(help="Hybrid RAG over arXiv abstracts.")
console = Console()


def _format_results(query: str, results) -> None:
    table = Table(title=f"Top results for: {query!r}", show_lines=True)
    table.add_column("#", style="bold", width=3)
    table.add_column("Score", width=8)
    table.add_column("Doc ID", width=14)
    table.add_column("Title")
    for i, sd in enumerate(results, start=1):
        table.add_row(str(i), f"{sd.score:.3f}", sd.doc.doc_id, sd.doc.title)
    console.print(table)
    console.print()
    for i, sd in enumerate(results, start=1):
        snippet = sd.doc.abstract[:300].replace("\n", " ")
        console.print(
            f"[bold cyan]{i}.[/bold cyan] {sd.doc.title}\n"
            f"   [dim]{sd.doc.url}[/dim]\n"
            f"   {snippet}...\n"
        )


@app.command()
def ingest(
    query: str = typer.Option(None, help="arXiv search query"),
    max_results: int = typer.Option(None, help="Number of abstracts to fetch"),
) -> None:
    """Fetch abstracts from arXiv and build the dense index."""
    from .ingest import build_corpus, build_index

    docs = build_corpus(query=query, max_results=max_results)
    build_index(docs)
    console.print(f"[green]Indexed {len(docs)} documents.[/green]")


@app.command()
def query(
    question: str = typer.Argument(..., help="Natural language query"),
    rerank: bool = typer.Option(True, help="Apply cross-encoder reranker"),
    top_k: int = typer.Option(5, help="Number of final results"),
) -> None:
    """Run hybrid retrieval (+ optional reranking) and print results."""
    retriever = HybridRetriever.from_corpus(load_dense=True)
    candidates = retriever.hybrid_search(question, top_k=max(top_k * 4, 20))
    if rerank:
        reranker = CrossEncoderReranker()
        results = reranker.rerank(question, candidates, top_k=top_k)
    else:
        results = candidates[:top_k]
    _format_results(question, results)


@app.command("eval")
def eval_cmd() -> None:
    """Run the retrieval evaluation harness and write a markdown report."""
    from .eval import run_full_eval

    results = run_full_eval()
    for name, m in results.items():
        console.print(
            f"[bold]{name:<20}[/bold] Recall@5={m.recall_at_5:.3f}  MRR={m.mrr:.3f}  (n={m.n})"
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":
    main()
