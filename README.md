# hybrid-rag-arxiv

Hybrid retrieval for a small arXiv corpus on **LLM agents**. Combines
**BM25 + dense embeddings + Reciprocal Rank Fusion** with an optional
**cross-encoder reranker**.

---

## Problem statement

Off-the-shelf single-retriever RAG pipelines tend to fail in two opposite
ways:

1. **Pure BM25** nails rare lexical tokens but collapses on paraphrased
   queries where the user's wording shares no surface overlap with the
   document.
2. **Pure dense retrieval** handles paraphrase nicely but is confidently
   wrong on acronyms, codenames, and numeric identifiers.

This project implements the standard fix -- **hybrid retrieval with
rank fusion, followed by cross-encoder reranking**.

---

## Architecture

```
  arXiv API --> ingest.py --> data/corpus.json
                                   |
                 +-----------------+-----------------+
                 |                                   |
              BM25                               MiniLM-L6
                 |                                   |
                 +------ Reciprocal Rank Fusion -----+
                                   |
                           top-20 candidates
                                   |
                     cross-encoder (ms-marco MiniLM)
                                   |
                            top-5 answers
```

Module layout:

```
hybrid_rag/
  config.py     # central settings
  schema.py     # Document, ScoredDoc dataclasses
  ingest.py     # arXiv fetch + dense index build
  retrieve.py   # BM25, dense, RRF, hybrid
  rerank.py     # cross-encoder reranker
  eval.py       # Recall@5 / MRR harness
  cli.py        # typer app
  query.py      # python -m hybrid_rag.query "..." entry point
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m hybrid_rag.ingest
python -m hybrid_rag.query "how do LLM agents decompose long-horizon tasks?"
python -m hybrid_rag.eval
```

## License

MIT
