"""Typed data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Document:
    """A single arXiv abstract treated as an atomic retrieval chunk.

    We intentionally keep one-doc-per-abstract (no sub-chunking) because
    arXiv abstracts are ~150-300 tokens: short enough to fit in a cross
    encoder context and long enough to be semantically coherent.
    """

    doc_id: str
    title: str
    authors: list[str]
    abstract: str
    published: str
    url: str
    categories: list[str]

    @property
    def text(self) -> str:
        """The text blob used for retrieval. Title is included because it
        carries strong lexical signal for BM25 and dense models."""
        return f"{self.title}\n\n{self.abstract}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Document":
        return cls(
            doc_id=d["doc_id"],
            title=d["title"],
            authors=list(d.get("authors", [])),
            abstract=d["abstract"],
            published=d.get("published", ""),
            url=d.get("url", ""),
            categories=list(d.get("categories", [])),
        )


@dataclass
class ScoredDoc:
    doc: Document
    score: float
    stage: str  # "bm25" | "dense" | "rrf" | "rerank"
