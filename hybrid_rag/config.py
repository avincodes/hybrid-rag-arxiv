"""Central configuration for the hybrid RAG pipeline.

Keeping configuration in one place makes the pipeline easy to retarget
(different corpus, different models, different index locations) without
touching the retrieval logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "index"


@dataclass(frozen=True)
class Settings:
    # Corpus
    arxiv_query: str = "LLM agents"
    arxiv_max_results: int = 50
    corpus_path: Path = DATA_DIR / "arxiv_corpus.json"
    sample_corpus_path: Path = DATA_DIR / "sample_corpus.json"

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Index artifacts
    embeddings_path: Path = INDEX_DIR / "embeddings.npy"
    doc_ids_path: Path = INDEX_DIR / "doc_ids.json"

    # Retrieval
    bm25_top_k: int = 50
    dense_top_k: int = 50
    rrf_k: int = 60  # reciprocal rank fusion constant; 60 is the common default
    final_top_k: int = 10
    rerank_top_k: int = 5


SETTINGS = Settings()
