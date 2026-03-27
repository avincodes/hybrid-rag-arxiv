"""Retrieval evaluation harness.

Measures Recall@k and Mean Reciprocal Rank (MRR) across four retrieval
configurations:

    1. BM25 only
    2. Dense only
    3. Hybrid (BM25 + Dense, RRF-fused)
    4. Hybrid + Cross-encoder rerank

Takes a list of (question, expected_doc_id) pairs and writes a
markdown report to eval/report.md. The set is intentionally small --
the point is to make regressions obvious on every code change, not
to produce a paper-grade benchmark.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import PROJECT_ROOT
from .rerank import CrossEncoderReranker
from .retrieve import HybridRetriever
from .schema import ScoredDoc

logger = logging.getLogger(__name__)

EVAL_SET_PATH = PROJECT_ROOT / "eval" / "eval_set.json"
REPORT_PATH = PROJECT_ROOT / "eval" / "report.md"


@dataclass
class Metrics:
    recall_at_5: float
    mrr: float
    n: int


def _recall_at_k(ranked_ids: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked_ids[:k] else 0.0


def _reciprocal_rank(ranked_ids: list[str], gold: str) -> float:
    for i, did in enumerate(ranked_ids):
        if did == gold:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(
    retrieve_fn: Callable[[str], list[ScoredDoc]],
    eval_set: list[dict],
    k: int = 5,
) -> Metrics:
    recalls: list[float] = []
    rrs: list[float] = []
    for item in eval_set:
        ranked = [sd.doc.doc_id for sd in retrieve_fn(item["question"])]
        recalls.append(_recall_at_k(ranked, item["expected_doc_id"], k))
        rrs.append(_reciprocal_rank(ranked, item["expected_doc_id"]))
    n = len(eval_set)
    return Metrics(
        recall_at_5=sum(recalls) / n if n else 0.0,
        mrr=sum(rrs) / n if n else 0.0,
        n=n,
    )


def load_eval_set(path: Path | None = None) -> list[dict]:
    path = path or EVAL_SET_PATH
    return json.loads(Path(path).read_text())


def run_full_eval(report_path: Path | None = None) -> dict[str, Metrics]:
    eval_set = load_eval_set()
    retriever = HybridRetriever.from_corpus(load_dense=True)
    reranker = CrossEncoderReranker()

    configs: dict[str, Callable[[str], list[ScoredDoc]]] = {
        "BM25 only": lambda q: retriever.bm25_search(q, top_k=10),
        "Dense only": lambda q: retriever.dense_search(q, top_k=10),
        "Hybrid (RRF)": lambda q: retriever.hybrid_search(q, top_k=10),
        "Hybrid + Rerank": lambda q: reranker.rerank(
            query=q,
            candidates=retriever.hybrid_search(q, top_k=20),
            top_k=10,
        ),
    }

    results = {name: evaluate(fn, eval_set) for name, fn in configs.items()}
    _write_report(results, report_path or REPORT_PATH)
    return results


def _write_report(results: dict[str, Metrics], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Retrieval Evaluation Report",
        "",
        "Metrics computed over `eval/eval_set.json` against the full arXiv",
        "corpus at `data/arxiv_corpus.json`.",
        "",
        "| Configuration | Recall@5 | MRR | N |",
        "| --- | --- | --- | --- |",
    ]
    for name, m in results.items():
        lines.append(f"| {name} | {m.recall_at_5:.3f} | {m.mrr:.3f} | {m.n} |")
    lines.append("")
    path.write_text("\n".join(lines))
    logger.info("Wrote eval report to %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    results = run_full_eval()
    for name, m in results.items():
        print(f"{name:<20} Recall@5={m.recall_at_5:.3f}  MRR={m.mrr:.3f}  (n={m.n})")
