"""Command-line entry points.

Usage:
    python -m hybrid_rag.ingest                  # build corpus + index
    hybrid-rag query "your question"             # ask a question
    hybrid-rag eval                              # run eval harness
"""

from __future__ import annotations

import logging

import typer

from .rerank import CrossEncoderReranker
from .retrieve import HybridRetriever

app = typer.Typer(help="Hybrid RAG over arXiv abstracts.")


@app.command()
def ingest(
    query: str = typer.Option(None, help="arXiv search query"),
    max_results: int = typer.Option(None, help="Number of abstracts to fetch"),
) -> None:
    """Fetch abstracts from arXiv and build the dense index."""
    from .ingest import build_corpus, build_index

    docs = build_corpus(query=query, max_results=max_results)
    build_index(docs)
    print(f"Indexed {len(docs)} documents.")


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
    for i, sd in enumerate(results, start=1):
        print(f"{i}. [{sd.score:.3f}] {sd.doc.doc_id}  {sd.doc.title}")


@app.command("eval")
def eval_cmd() -> None:
    """Run the retrieval evaluation harness and write a markdown report."""
    from .eval import run_full_eval

    results = run_full_eval()
    for name, m in results.items():
        print(f"{name:<20} Recall@5={m.recall_at_5:.3f}  MRR={m.mrr:.3f}  (n={m.n})")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":
    main()
