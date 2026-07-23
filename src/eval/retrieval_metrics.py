"""Retrieval quality metrics computed against a hand-labeled eval set.

Deliberately separate from the faithfulness scorer (faithfulness.py): retrieval metrics
answer "did we find the right chunks," faithfulness answers "given what we found, is the
generated answer actually supported." Conflating the two hides which part of the pipeline
is actually failing when a query goes wrong.
"""
from __future__ import annotations

from src.retrieval.hybrid_retriever import RetrievalResult


def precision_at_k(retrieved: list[RetrievalResult], relevant_chunk_ids: set[str], k: int) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for r in top_k if r.chunk.chunk_id in relevant_chunk_ids)
    return hits / len(top_k)


def recall_at_k(retrieved: list[RetrievalResult], relevant_chunk_ids: set[str], k: int) -> float:
    if not relevant_chunk_ids:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for r in top_k if r.chunk.chunk_id in relevant_chunk_ids)
    return hits / len(relevant_chunk_ids)


def reciprocal_rank(retrieved: list[RetrievalResult], relevant_chunk_ids: set[str]) -> float:
    for rank, r in enumerate(retrieved, start=1):
        if r.chunk.chunk_id in relevant_chunk_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    all_retrieved: list[list[RetrievalResult]],
    all_relevant_ids: list[set[str]],
    k: int = 8,
) -> dict:
    """Aggregate precision@k, recall@k, and MRR across an eval set."""
    n = len(all_retrieved)
    assert n == len(all_relevant_ids), "retrieved and relevant lists must align 1:1"

    precisions = [precision_at_k(r, rel, k) for r, rel in zip(all_retrieved, all_relevant_ids)]
    recalls = [recall_at_k(r, rel, k) for r, rel in zip(all_retrieved, all_relevant_ids)]
    mrrs = [reciprocal_rank(r, rel) for r, rel in zip(all_retrieved, all_relevant_ids)]

    return {
        "n_queries": n,
        "precision_at_k": sum(precisions) / n if n else 0.0,
        "recall_at_k": sum(recalls) / n if n else 0.0,
        "mrr": sum(mrrs) / n if n else 0.0,
        "k": k,
    }
