"""Cross-encoder reranking.

Rationale: bi-encoder dense retrievers embed the query and the doc
independently, which loses token-level interaction. A cross-encoder
jointly attends over (query, doc) and typically gives a 5-15 point
nDCG@10 bump on top of strong first-stage retrievers -- at the cost
of O(N) forward passes, so it is only run on the top candidates from
the hybrid stage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .config import SETTINGS
from .schema import ScoredDoc

logger = logging.getLogger(__name__)


@dataclass
class CrossEncoderReranker:
    model_name: str = SETTINGS.reranker_model
    _model: Optional[object] = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[ScoredDoc],
        top_k: int = SETTINGS.rerank_top_k,
    ) -> list[ScoredDoc]:
        if not candidates:
            return []
        self._ensure_loaded()
        pairs = [(query, c.doc.text) for c in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)  # type: ignore[union-attr]
        reranked = [
            ScoredDoc(c.doc, float(s), "rerank")
            for c, s in sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        ]
        return reranked[:top_k]
