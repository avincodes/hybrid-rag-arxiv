"""BM25 + dense retrieval.

BM25 handles rare lexical tokens; dense handles paraphrase. Fusion
comes in a follow-up commit.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import SETTINGS
from .ingest import load_corpus
from .schema import Document, ScoredDoc

logger = logging.getLogger(__name__)


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class HybridRetriever:
    docs: list[Document]
    _bm25: object = None
    _embeddings: Optional[object] = None
    _embedder: object = None

    @classmethod
    def from_corpus(
        cls,
        corpus_path: Path | None = None,
        load_dense: bool = True,
    ) -> "HybridRetriever":
        docs = load_corpus(corpus_path)
        retriever = cls(docs=docs)
        retriever._build_bm25()
        if load_dense:
            retriever._load_dense()
        return retriever

    def _build_bm25(self) -> None:
        from rank_bm25 import BM25Okapi  # type: ignore

        tokenized = [tokenize(d.text) for d in self.docs]
        self._bm25 = BM25Okapi(tokenized)

    def _load_dense(self) -> None:
        import numpy as np
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._embedder = SentenceTransformer(SETTINGS.embedding_model)

        if SETTINGS.embeddings_path.exists() and SETTINGS.doc_ids_path.exists():
            cached_ids = json.loads(SETTINGS.doc_ids_path.read_text())
            if cached_ids == [d.doc_id for d in self.docs]:
                self._embeddings = np.load(SETTINGS.embeddings_path)
                return
            logger.warning("Cached embeddings out of sync with corpus; recomputing.")

        texts = [d.text for d in self.docs]
        self._embeddings = self._embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

    def bm25_search(self, query: str, top_k: int) -> list[ScoredDoc]:
        scores = self._bm25.get_scores(tokenize(query))  # type: ignore[union-attr]
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [ScoredDoc(self.docs[i], float(scores[i]), "bm25") for i in top]

    def dense_search(self, query: str, top_k: int) -> list[ScoredDoc]:
        if self._embeddings is None or self._embedder is None:
            raise RuntimeError("Dense index not loaded; construct with load_dense=True.")
        import numpy as np

        q = self._embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)  # type: ignore[union-attr]
        sims = (self._embeddings @ q.T).squeeze(-1)
        top = np.argsort(-sims)[:top_k]
        return [ScoredDoc(self.docs[int(i)], float(sims[int(i)]), "dense") for i in top]
