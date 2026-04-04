"""`python -m hybrid_rag.query "your question"` entry point.

Thin wrapper around cli.query so the canonical docs-facing command
works without requiring the package to be pip-installed.
"""

from __future__ import annotations

import sys

from .cli import query as _query


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m hybrid_rag.query "your question" [--no-rerank] [--top-k N]')
        sys.exit(2)

    question = sys.argv[1]
    rerank = "--no-rerank" not in sys.argv
    top_k = 5
    if "--top-k" in sys.argv:
        i = sys.argv.index("--top-k")
        top_k = int(sys.argv[i + 1])
    _query(question=question, rerank=rerank, top_k=top_k)


if __name__ == "__main__":
    main()
