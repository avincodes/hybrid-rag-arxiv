"""Hybrid retrieval: BM25 + dense + reciprocal rank fusion.

Design notes
------------
* BM25 handles rare lexical tokens ("LoRA", "MuZero", author names) that
  sub-word embedding models tend to smear together.
* Dense retrieval handles paraphrase / semantic intent ("how do agents
  plan?" vs "hierarchical task decomposition").
* Reciprocal Rank Fusion (Cormack et al., 2009) is a rank-only fusion
  that sidesteps the score-normalization headache. It is surprisingly
  hard to beat on heterogeneous retriever ensembles and requires no
  tuning beyond a single constant `k`.

The retriever can be constructed in a "lexical-only" mode that skips
loading the embedding model; the eval harness uses this to isolate the
BM25 contribution without paying the model-load cost.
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
    """Cheap whitespace/alnum tokenizer. BM25's IDF weighting is
    robust enough that fancier tokenization rarely moves the needle
    on short scientific abstracts."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class HybridRetriever:
    docs: list[Document]
    _bm25: object = None          # rank_bm25.BM25Okapi
    _embeddings: Optional[object] = None  # np.ndarray
    _embedder: object = None       # SentenceTransformer
    _id_to_idx: dict[str, int] = None  # type: ignore

    # ---------- construction ----------

    @classmethod
    def from_corpus(
        cls,
        corpus_path: Path | None = None,
        load_dense: bool = True,
    ) -> "HybridRetriever":
        docs = load_corpus(corpus_path)
        retriever = cls(docs=docs)
        retriever._id_to_idx = {d.doc_id: i for i, d in enumerate(docs)}
        retriever._build_bm25()
        if load_dense:
            retriever._load_dense()
        return retriever

    def _build_bm25(self) -> None:
        from rank_bm25 import BM25Okapi  # type: ignore

        tokenized = [tokenize(d.text) for d in self.docs]
        self._bm25 = BM25Okapi(tokenized)

    def _load_dense(self) -> None:
        """Load cached embeddings if present; otherwise compute them on
        the fly. Computing at query time is acceptable for ~50 docs."""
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

    # ---------- single-stage retrieval ----------

    def bm25_search(self, query: str, top_k: int) -> list[ScoredDoc]:
        scores = self._bm25.get_scores(tokenize(query))  # type: ignore[union-attr]
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [ScoredDoc(self.docs[i], float(scores[i]), "bm25") for i in top]

    def dense_search(self, query: str, top_k: int) -> list[ScoredDoc]:
        if self._embeddings is None or self._embedder is None:
            raise RuntimeError("Dense index not loaded; construct with load_dense=True.")
        import numpy as np

        q = self._embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)  # type: ignore[union-attr]
        sims = (self._embeddings @ q.T).squeeze(-1)  # cosine since both normalized
        top = np.argsort(-sims)[:top_k]
        return [ScoredDoc(self.docs[int(i)], float(sims[int(i)]), "dense") for i in top]

    # ---------- fusion ----------

    @staticmethod
    def reciprocal_rank_fusion(
        rankings: list[list[ScoredDoc]],
        k: int = SETTINGS.rrf_k,
    ) -> list[ScoredDoc]:
        """Merge N ranked lists into one using RRF: score(d) = sum(1/(k+r))."""
        fused: dict[str, float] = {}
        doc_by_id: dict[str, Document] = {}
        for ranking in rankings:
            for rank, sd in enumerate(ranking):
                fused[sd.doc.doc_id] = fused.get(sd.doc.doc_id, 0.0) + 1.0 / (k + rank + 1)
                doc_by_id[sd.doc.doc_id] = sd.doc
        merged = [
            ScoredDoc(doc_by_id[doc_id], score, "rrf")
            for doc_id, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        ]
        return merged

    def hybrid_search(
        self,
        query: str,
        bm25_k: int = SETTINGS.bm25_top_k,
        dense_k: int = SETTINGS.dense_top_k,
        top_k: int = SETTINGS.final_top_k,
    ) -> list[ScoredDoc]:
        bm25_hits = self.bm25_search(query, bm25_k)
        dense_hits = self.dense_search(query, dense_k)
        fused = self.reciprocal_rank_fusion([bm25_hits, dense_hits])
        return fused[:top_k]
