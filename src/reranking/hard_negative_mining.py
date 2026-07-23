"""Mines hard negatives for reranker training by running the CURRENT retriever's own
mistakes against it.

A "hard negative" here is: for a synthetic query whose true answer is chunk X, some other
chunk Y that the current hybrid retriever ranks highly (so it's a plausible-looking
distractor) but which isn't actually the source of the query. Training the reranker to push
these down is exactly what should fix the "tools" and "MODEL_RATE_LIMIT" failure modes —
those are cases where a wrong-but-lexically-similar chunk is currently winning.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.reranking.synthetic_queries import SyntheticQuery
from src.retrieval.hybrid_retriever import HybridRetriever


@dataclass
class TrainingTriple:
    query: str
    positive_chunk_id: str
    positive_text: str
    negative_chunk_id: str
    negative_text: str


def mine_hard_negatives(
    synthetic_queries: list[SyntheticQuery],
    retriever: HybridRetriever,
    top_k: int = 10,
    max_negatives_per_query: int = 2,
) -> list[TrainingTriple]:
    """For each synthetic query, retrieve top_k candidates with the current retriever and
    treat any candidate that ISN'T the true source chunk as a hard negative — capped at
    max_negatives_per_query so a handful of very "confusing" queries don't dominate the
    training set.
    """
    triples: list[TrainingTriple] = []
    chunk_lookup = {c.chunk_id: c for c in retriever.chunks}

    for i, sq in enumerate(synthetic_queries):
        if sq.source_chunk_id not in chunk_lookup:
            continue  # shouldn't happen, but don't let a lookup miss crash the whole run

        results = retriever.retrieve(sq.query, top_k=top_k)
        negatives_found = 0

        for r in results:
            if r.chunk.chunk_id == sq.source_chunk_id:
                continue
            if negatives_found >= max_negatives_per_query:
                break

            triples.append(
                TrainingTriple(
                    query=sq.query,
                    positive_chunk_id=sq.source_chunk_id,
                    positive_text=chunk_lookup[sq.source_chunk_id].text,
                    negative_chunk_id=r.chunk.chunk_id,
                    negative_text=r.chunk.text,
                )
            )
            negatives_found += 1

        if (i + 1) % 50 == 0:
            print(f"  mined negatives for {i + 1}/{len(synthetic_queries)} queries...")

    return triples