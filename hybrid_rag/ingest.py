"""Ingestion: fetch arXiv abstracts and build the dense index.

Two entry points:
    build_corpus():  pulls abstracts via the arXiv API and writes a JSON file.
    build_index():   computes sentence-transformer embeddings and caches them
                     as a .npy matrix alongside a parallel list of doc_ids.

Both steps are idempotent: rerunning on an existing corpus will overwrite
the artifacts in place. Heavy operations (network + model download) are
guarded behind CLI commands so that unit-style tracing of retrieval code
can be done purely against the sample corpus.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

from .config import SETTINGS, INDEX_DIR
from .schema import Document

logger = logging.getLogger(__name__)


def _arxiv_id_from_entry(entry_id: str) -> str:
    """arXiv entry IDs look like 'http://arxiv.org/abs/2401.12345v2'.
    We want the stable '2401.12345' portion so identifiers survive updates."""
    tail = entry_id.rstrip("/").split("/")[-1]
    if "v" in tail:
        tail = tail.split("v")[0]
    return tail


def fetch_arxiv(query: str, max_results: int) -> list[Document]:
    """Fetch abstracts from arXiv. Import is done lazily so this module
    remains importable in environments without network / arxiv installed."""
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
    """Load a corpus file. Falls back to the bundled sample corpus if the
    full corpus hasn't been built yet -- this keeps `query` and `eval`
    runnable out of the box."""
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


def build_index(docs: list[Document] | None = None) -> None:
    """Compute and cache dense embeddings for the corpus.

    We store a plain float32 numpy matrix plus a parallel doc_id list.
    For ~50 docs this is overkill; for 100k+ we'd swap in FAISS or
    hnswlib, but the retrieval interface would not change.
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer  # type: ignore

    docs = docs or load_corpus()
    model = SentenceTransformer(SETTINGS.embedding_model)
    texts = [d.text for d in docs]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine == dot product after normalize
        convert_to_numpy=True,
    ).astype("float32")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SETTINGS.embeddings_path, embeddings)
    SETTINGS.doc_ids_path.write_text(json.dumps([d.doc_id for d in docs]))
    logger.info("Indexed %d docs -> %s", len(docs), SETTINGS.embeddings_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    docs = build_corpus()
    build_index(docs)
    print(f"Indexed {len(docs)} documents from arXiv.")
