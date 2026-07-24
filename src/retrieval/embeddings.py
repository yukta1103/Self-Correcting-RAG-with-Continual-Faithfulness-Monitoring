"""Thin wrapper around a sentence-transformers model, kept separate from the retriever
so the embedding model can be swapped (or fine-tuned later) without touching retrieval logic.
"""
from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # lazy import: keep module import light

        self.model_name = model_name
        self.batch_size = batch_size
        # Defaults to CPU on purpose: this model is small (~90MB) and the encode() calls
        # here are single queries or a few hundred chunks at index-build time — not worth
        # spending GPU memory on when the Generator (Qwen, several GB with KV cache) needs
        # that budget far more. Running all of embedder + reranker + NLI scorer + generator
        # on GPU simultaneously is what caused an 8GB card to OOM.
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,  # so dot product == cosine similarity
            convert_to_numpy=True,
        )
        return embeddings
