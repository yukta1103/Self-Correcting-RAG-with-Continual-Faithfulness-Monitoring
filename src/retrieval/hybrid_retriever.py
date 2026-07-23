"""Hybrid retriever combining BM25 (lexical) and dense embedding similarity.

Pure dense retrieval misses exact-match signal (IDs, exact terms, numbers) that BM25 is
good at, and pure BM25 misses semantic/paraphrase matches. Fusing both is the standard
production pattern and a deliberate choice over "just use dense embeddings," which is
the most common shortcut in basic RAG demos.

Fusion strategy: reciprocal rank fusion (RRF), which combines rankings rather than raw
scores. RRF is robust to the two retrievers having very different score scales/distributions,
which is exactly the kind of practical detail a weighted-average-of-raw-scores approach
gets wrong.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.ingestion.chunker import Chunk
from src.retrieval.embeddings import Embedder


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class HybridRetriever:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.chunk_embeddings: np.ndarray | None = None
        self.bm25 = None  # type: ignore  # rank_bm25.BM25Okapi, imported lazily below

    def build(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi  # lazy import: keep module importable without rank_bm25 installed

        self.chunks = chunks
        texts = [c.text for c in chunks]

        self.chunk_embeddings = self.embedder.encode(texts, show_progress_bar=True)

        tokenized = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def save(self, save_dir: str) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        with open(save_path / "index.pkl", "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "chunk_embeddings": self.chunk_embeddings,
                    "bm25": self.bm25,
                },
                f,
            )

    def load(self, save_dir: str) -> None:
        with open(Path(save_dir) / "index.pkl", "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.chunk_embeddings = data["chunk_embeddings"]
        self.bm25 = data["bm25"]

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        rrf_k: int = 60,
        dense_candidates: int = 50,
        bm25_candidates: int = 50,
    ) -> list[RetrievalResult]:
        if self.bm25 is None or self.chunk_embeddings is None:
            raise RuntimeError("Retriever index is not built. Call .build() or .load() first.")

        # Dense side
        query_emb = self.embedder.encode([query])[0]
        dense_scores = self.chunk_embeddings @ query_emb
        dense_order = np.argsort(-dense_scores)[:dense_candidates]
        dense_rank_of = {int(idx): rank for rank, idx in enumerate(dense_order)}

        # BM25 side
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_order = np.argsort(-bm25_scores)[:bm25_candidates]
        bm25_rank_of = {int(idx): rank for rank, idx in enumerate(bm25_order)}

        # Reciprocal rank fusion over the union of both candidate sets
        candidate_ids = set(dense_rank_of) | set(bm25_rank_of)
        fused_scores: dict[int, float] = {}
        for idx in candidate_ids:
            score = 0.0
            if idx in dense_rank_of:
                score += 1.0 / (rrf_k + dense_rank_of[idx] + 1)
            if idx in bm25_rank_of:
                score += 1.0 / (rrf_k + bm25_rank_of[idx] + 1)
            fused_scores[idx] = score

        ranked_ids = sorted(fused_scores, key=lambda i: -fused_scores[i])[:top_k]

        results = [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=fused_scores[idx],
                dense_rank=dense_rank_of.get(idx),
                bm25_rank=bm25_rank_of.get(idx),
            )
            for idx in ranked_ids
        ]
        return results
