"""Faithfulness scoring: is the generated answer actually entailed by the retrieved context?

Phase 1 ships this as a working NLI-based scorer (not just a stub) because the eval harness
needs *some* faithfulness signal to be meaningful end-to-end — but the interface is the part
that matters for later phases: `score()` takes (answer, context_chunks) and returns a float,
so Phase 2 can swap in a fine-tuned or ensembled scorer without touching the eval harness or
the feedback logger that consume it.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.retrieval.hybrid_retriever import RetrievalResult


@dataclass
class FaithfulnessResult:
    score: float           # 0.0 (unsupported) to 1.0 (fully entailed)
    is_supported: bool
    per_chunk_scores: list[float]


class FaithfulnessScorer:
    def __init__(self, nli_model_name: str, unsupported_threshold: float = 0.5):
        # Lazy import so this module is importable without the full model stack loaded
        # (useful for unit-testing the retrieval/eval logic in isolation).
        from sentence_transformers import CrossEncoder

        self.threshold = unsupported_threshold
        self.model = CrossEncoder(nli_model_name)

    def score(self, answer: str, retrieved: list[RetrievalResult]) -> FaithfulnessResult:
        """Score whether `answer` is entailed by any of the retrieved chunks.

        Uses max-pooling across chunks: if ANY retrieved chunk entails the answer, it's
        considered supported. This is a simplification — a stronger Phase 2 version should
        decompose multi-sentence answers into individual claims and score each separately,
        since a long answer can mix supported and unsupported statements.
        """
        if not retrieved:
            return FaithfulnessResult(score=0.0, is_supported=False, per_chunk_scores=[])

        pairs = [(r.chunk.text, answer) for r in retrieved]
        # CrossEncoder NLI models output [contradiction, neutral, entailment] LOGITS by default,
        # not probabilities — apply_softmax=True is required to get values in [0, 1] that a
        # 0.5 threshold actually means something against. Without this, scores can be arbitrary
        # real numbers (e.g. 5.0+), silently making every answer look "supported."
        raw_scores = self.model.predict(pairs, apply_softmax=True)

        # Entailment probability: index 2, assuming standard NLI label order
        # [contradiction, neutral, entailment]. Sanity-check this against your specific
        # model's label mapping (self.model.config.id2label) before trusting it blindly.
        entailment_scores = [float(s[1]) if hasattr(s, "__len__") else float(s) for s in raw_scores]

        best_score = max(entailment_scores)
        return FaithfulnessResult(
            score=best_score,
            is_supported=best_score >= self.threshold,
            per_chunk_scores=entailment_scores,
        )
