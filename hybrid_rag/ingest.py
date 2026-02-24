"""Ingestion: fetch arXiv abstracts.

Pulls abstracts via the arXiv API and writes them as a JSON corpus.
Dense index building is added in a later commit.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

from .config import SETTINGS
from .schema import Document

logger = logging.getLogger(__name__)


def _arxiv_id_from_entry(entry_id: str) -> str:
    tail = entry_id.rstrip("/").split("/")[-1]
    if "v" in tail:
        tail = tail.split("v")[0]
    return tail


def fetch_arxiv(query: str, max_results: int) -> list[Document]:
    import arxiv  # type: ignore

    client = arxiv.Client(page_size=min(max_results, 100), delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    docs: list[Document] = []
    for result in client.results(search):
        docs.append(
            Document(
                doc_id=_arxiv_id_from_entry(result.entry_id),
                title=result.title.strip().replace("\n", " "),
                authors=[a.name for a in result.authors],
                abstract=result.summary.strip().replace("\n", " "),
                published=result.published.isoformat() if result.published else "",
                url=result.entry_id,
                categories=list(result.categories or []),
            )
        )
    return docs


def write_corpus(docs: Iterable[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [d.to_dict() for d in docs]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    logger.info("Wrote %d docs to %s", len(payload), path)


def load_corpus(path: Path | None = None) -> list[Document]:
    path = path or SETTINGS.corpus_path
    if not path.exists():
        logger.warning("Corpus %s missing; falling back to sample corpus.", path)
        path = SETTINGS.sample_corpus_path
    raw = json.loads(Path(path).read_text())
    return [Document.from_dict(d) for d in raw]


def build_corpus(query: str | None = None, max_results: int | None = None) -> list[Document]:
    docs = fetch_arxiv(
        query or SETTINGS.arxiv_query,
        max_results or SETTINGS.arxiv_max_results,
    )
    write_corpus(docs, SETTINGS.corpus_path)
    return docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    docs = build_corpus()
    print(f"Fetched {len(docs)} documents from arXiv.")
