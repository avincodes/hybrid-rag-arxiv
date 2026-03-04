"""BM25 retrieval over the corpus.

Starting simple: lexical BM25 only. Dense and fusion come next.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import SETTINGS
from .ingest import load_corpus
from .schema import Document, ScoredDoc


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class HybridRetriever:
    docs: list[Document]
    _bm25: object = None  # rank_bm25.BM25Okapi

    @classmethod
    def from_corpus(cls, corpus_path: Path | None = None) -> "HybridRetriever":
        docs = load_corpus(corpus_path)
        retriever = cls(docs=docs)
        retriever._build_bm25()
        return retriever

    def _build_bm25(self) -> None:
        from rank_bm25 import BM25Okapi  # type: ignore

        tokenized = [tokenize(d.text) for d in self.docs]
        self._bm25 = BM25Okapi(tokenized)

    def bm25_search(self, query: str, top_k: int = SETTINGS.bm25_top_k) -> list[ScoredDoc]:
        scores = self._bm25.get_scores(tokenize(query))  # type: ignore[union-attr]
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [ScoredDoc(self.docs[i], float(scores[i]), "bm25") for i in top]
