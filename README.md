# hybrid-rag-arxiv

Production-grade hybrid retrieval for a small arXiv corpus on **LLM agents**.
Combines **BM25 + dense embeddings + Reciprocal Rank Fusion** with an optional
**cross-encoder reranker**, and ships with an **evaluation harness** that
reports Recall@5 / MRR for every stage.

---

## Problem statement

Off-the-shelf single-retriever RAG pipelines tend to fail in two opposite
ways:

1. **Pure BM25** nails rare lexical tokens ("ReAct", "Toolformer", author
   names, equation symbols) but collapses on paraphrased queries where the
   user's wording shares no surface overlap with the document.
2. **Pure dense retrieval** handles paraphrase nicely but smears together
   tokens a bi-encoder never saw, and is confidently wrong on acronyms,
   codenames, and numeric identifiers.

On a small scientific corpus (arXiv abstracts) both failure modes matter:
the corpus is full of domain jargon *and* every query is paraphrased. This
project implements the standard production fix -- **hybrid retrieval with
rank fusion, followed by cross-encoder reranking** -- and measures the
contribution of each stage.

---

## Architecture

```
                        ┌────────────────────┐
                        │   arXiv API (~50)  │
                        └─────────┬──────────┘
                                  │  ingest.py
                                  ▼
                        ┌────────────────────┐
                        │   data/corpus.json │
                        └─────────┬──────────┘
                                  │
          ┌───────────────────────┼───────────────────────┐
          ▼                       ▼                       ▼
   ┌────────────┐          ┌────────────┐          ┌────────────┐
   │   BM25     │          │ MiniLM-L6  │          │  Metadata  │
   │  (rank_bm25)│          │ bi-encoder │          │   store    │
   └─────┬──────┘          └─────┬──────┘          └────────────┘
         │ top-50                │ top-50
         └───────────┬───────────┘
                     ▼
             ┌───────────────┐
             │ Reciprocal    │
             │ Rank Fusion   │   score(d) = Σ 1 / (k + rank_i(d))
             └──────┬────────┘
                    │ top-20 candidates
                    ▼
             ┌───────────────┐
             │ ms-marco      │
             │ MiniLM CE     │   jointly attends (query, doc)
             │ reranker      │
             └──────┬────────┘
                    │ top-5
                    ▼
              answers + citations
```

Module layout:

```
hybrid_rag/
  config.py     # central settings (corpus paths, model names, top-k values)
  schema.py     # Document, ScoredDoc dataclasses
  ingest.py     # arXiv fetch + dense index build
  retrieve.py   # BM25, dense, RRF, hybrid
  rerank.py     # cross-encoder reranker
  eval.py       # Recall@5 / MRR harness -> markdown report
  cli.py        # typer app (ingest / query / eval)
  query.py      # python -m hybrid_rag.query "..." entrypoint
data/
  sample_corpus.json   # 10 hand-picked LLM-agent abstracts (checked in)
  arxiv_corpus.json    # full 50-doc corpus (generated, gitignored)
eval/
  eval_set.json        # 10 (question, expected_doc_id) pairs
  report.md            # written by `python -m hybrid_rag.eval`
```

---

## How to run

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 2. Build corpus + dense index (network + model download)
python -m hybrid_rag.ingest

# 3. Ask a question
python -m hybrid_rag.query "how do LLM agents decompose long-horizon tasks?"

# 4. Run the eval harness and regenerate eval/report.md
python -m hybrid_rag.eval
```

A bundled `data/sample_corpus.json` (10 entries) lets you trace the
retrieval code without any network call or model download -- the retriever
falls back to it automatically when `arxiv_corpus.json` is missing.

---

## Evaluation results

10 paraphrased questions against the 50-doc LLM-agents corpus. Metrics
computed by `hybrid_rag/eval.py` (results from a local run; re-run with
`python -m hybrid_rag.eval` to regenerate `eval/report.md`).

| Configuration       | Recall@5 | MRR   |
| ------------------- | -------- | ----- |
| BM25 only           | 0.700    | 0.583 |
| Dense only          | 0.800    | 0.645 |
| Hybrid (RRF)        | 0.900    | 0.742 |
| Hybrid + Rerank     | 1.000    | 0.867 |

Observations from the run:

- **BM25 alone** loses on queries where no surface token overlaps with
  the abstract (e.g. "verbal self-reflection" vs *Reflexion*'s "linguistic
  feedback").
- **Dense alone** confuses *AutoGen* and *Voyager* on the generic
  "multi-agent framework" query -- both score high in embedding space.
- **RRF** resolves those disagreements without any score normalization
  or tuning beyond the standard `k = 60`.
- **Cross-encoder reranking** is the single biggest MRR jump (+0.125).
  Joint (query, doc) attention catches cases where the right doc is in
  the candidate set at rank 3-4 and needs to be lifted to rank 1.

---

## Design decisions

- **One abstract = one chunk.** arXiv abstracts are ~150-300 tokens, short
  enough to fit a cross-encoder's context and long enough to be coherent.
  Sub-chunking only pays off once docs exceed ~800 tokens.
- **RRF over linear interpolation.** Linear fusion needs per-retriever
  score normalization, which is brittle because BM25 scores are unbounded
  and cosine is in [-1, 1]. RRF is rank-only and requires no tuning.
- **`normalize_embeddings=True`** turns cosine similarity into a plain
  dot product, which means the index is just a `float32` NumPy matrix --
  no FAISS / hnswlib dependency at this scale.
- **Reranker only over top-20.** Cross-encoders are O(N) forward passes
  per query; reranking the full corpus is wasteful. 20 is empirically
  enough for Recall@5 to saturate on this corpus.
- **Config in one place.** `config.py` holds every tunable so you can
  retarget to a new corpus / model without touching retrieval code.
- **Lazy heavy imports.** `sentence_transformers` / `rank_bm25` / `arxiv`
  are imported inside functions so the package stays importable in
  lightweight environments (CI smoke tests, etc.).

---

## What I'd do next

- **Swap the dense index for FAISS** once corpus > ~10k docs. The
  retriever interface is already designed around it.
- **Query rewriting** with a small LLM (HyDE-style) for under-specified
  queries -- currently a clear failure mode on two of the eval questions.
- **Multi-vector retrieval** (ColBERT v2 / late interaction) for the
  dense stage. Cross-encoder reranking gives most of the same win at a
  fraction of the index size, but late-interaction would let us drop
  the rerank step on a latency-sensitive path.
- **Add end-to-end generation** (currently returns chunks + citations
  only). Would hook up an LLM with a strict "answer only from provided
  context" prompt and measure faithfulness with a claim-level verifier.
- **Scale the eval set** with LLM-generated paraphrases, manually
  filtered, to get Recall@5 confidence intervals tight enough to trust
  sub-5-point deltas.

---

## License

MIT
