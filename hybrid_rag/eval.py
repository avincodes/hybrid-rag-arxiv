"""Retrieval evaluation harness (skeleton).

Loads an eval set of (question, expected_doc_id) pairs and runs a
retriever against them. Metrics (Recall@k, MRR) come in a follow-up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import PROJECT_ROOT
from .retrieve import HybridRetriever
from .schema import ScoredDoc

logger = logging.getLogger(__name__)

EVAL_SET_PATH = PROJECT_ROOT / "eval" / "eval_set.json"


@dataclass
class Metrics:
    n: int


def load_eval_set(path: Path | None = None) -> list[dict]:
    path = path or EVAL_SET_PATH
    return json.loads(Path(path).read_text())


def evaluate(
    retrieve_fn: Callable[[str], list[ScoredDoc]],
    eval_set: list[dict],
) -> Metrics:
    for item in eval_set:
        _ = [sd.doc.doc_id for sd in retrieve_fn(item["question"])]
    return Metrics(n=len(eval_set))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    retriever = HybridRetriever.from_corpus(load_dense=True)
    es = load_eval_set()
    m = evaluate(lambda q: retriever.hybrid_search(q, top_k=10), es)
    print(f"Ran eval on n={m.n} questions")
