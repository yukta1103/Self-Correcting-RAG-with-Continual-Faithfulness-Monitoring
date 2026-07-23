"""Thin wrapper around a sentence-transformers model, kept separate from the retriever
so the embedding model can be swapped (or fine-tuned later) without touching retrieval logic.
"""
from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # lazy import: keep module import light

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,  # so dot product == cosine similarity
            convert_to_numpy=True,
        )
        return embeddings
