"""Thin wrapper around a fine-tuned CrossEncoder reranker for inference-time use.

Sits as an optional second stage after HybridRetriever: retriever pulls a wider net of
candidates (e.g. top-20), this reranker re-scores and picks the final top-k. Kept separate
from HybridRetriever itself so the retriever stays usable standalone (e.g. for the shadow-eval
comparison of "with reranker" vs "without").
"""
from __future__ import annotations

from src.retrieval.hybrid_retriever import RetrievalResult


class CrossEncoderReranker:
    def __init__(self, model_path: str, device: str = "cpu"):
        # Lazy import, consistent with the rest of the codebase's pattern of keeping
        # modules importable without the full model stack loaded.
        from sentence_transformers.cross_encoder import CrossEncoder

        # Defaults to CPU: this model is tiny (~90MB, MiniLM-based) and scoring a batch of
        # ~20 candidates is fast even on CPU. Keeping it off the GPU leaves that memory for
        # the Generator, which actually needs it.
        self.model = CrossEncoder(model_path, device=device)

    def rerank(
        self, query: str, candidates: list[RetrievalResult], top_k: int | None = None
    ) -> list[RetrievalResult]:
        """Re-score `candidates` against `query` and return them sorted by the reranker's
        score, descending. Replaces each result's .score with the reranker's score, so
        downstream code (logging, eval) sees the reranker's judgment, not the original
        hybrid retrieval score.
        """
        if not candidates:
            return []

        pairs = [(query, r.chunk.text) for r in candidates]
        scores = self.model.predict(pairs)

        rescored = [
            RetrievalResult(
                chunk=r.chunk,
                score=float(scores[i]),
                dense_rank=r.dense_rank,
                bm25_rank=r.bm25_rank,
            )
            for i, r in enumerate(candidates)
        ]
        rescored.sort(key=lambda r: -r.score)

        return rescored[:top_k] if top_k is not None else rescored