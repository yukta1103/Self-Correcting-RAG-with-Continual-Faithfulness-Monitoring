"""Faithfulness scoring: is the generated answer actually entailed by the retrieved context?

Scores at the CLAIM level against individual SENTENCES within retrieved chunks, not whole
chunks. Two separate problems make whole-chunk scoring unreliable:

1. Scoring a whole multi-sentence answer against a chunk mostly returns "neutral" even for
   fully correct answers, because NLI models are trained on short, single-sentence
   premise/hypothesis pairs — a paragraph-length paraphrase almost never satisfies strict
   entailment even when accurate. (Fixed by decomposing the ANSWER into claims — see
   Generator.decompose_claims.)
2. Scoring a claim against a whole ~512-word CHUNK silently truncates at the NLI model's
   512-subword-token limit, which for English text is usually well under 512 words — so the
   back half of most chunks never reaches the model at all. A claim whose only support sits
   late in the chunk scores near-zero not because it's unsupported, but because the model
   never saw that part of the text. (Fixed here by scoring against individual SENTENCES
   within each chunk instead of the whole chunk — a single sentence is never going to
   approach the token limit.)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.retrieval.hybrid_retriever import RetrievalResult


@dataclass
class FaithfulnessResult:
    score: float                    # mean entailment score across all claims, 0.0-1.0
    is_supported: bool               # True if the SUPPORTED_CLAIM_FRACTION threshold is met
    claims: list[str] = field(default_factory=list)
    per_claim_scores: list[float] = field(default_factory=list)

    # Backwards-compatible alias: earlier code/logging referred to "per_chunk_scores" when
    # this scored the whole answer against each chunk. Kept so the feedback logger and any
    # existing analysis code that reads this field don't silently break.
    @property
    def per_chunk_scores(self) -> list[float]:
        return self.per_claim_scores


def _split_into_sentences(text: str) -> list[str]:
    """Split chunk text into sentences to keep each NLI premise well under the model's
    token limit. Deliberately simple (no NLP library dependency) — good enough for the
    reasonably clean prose in this corpus; a noisier corpus might need a smarter splitter.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    # Drop tiny fragments (stray bullet markers, empty lines) that aren't real sentences
    return [s.strip() for s in sentences if len(s.strip()) > 15]


def _fallback_sentence_split(answer: str) -> list[str]:
    return _split_into_sentences(answer)


class FaithfulnessScorer:
    # Fraction of individual claims that must clear the entailment threshold for the
    # overall answer to be marked "supported." Not 100% — a single borderline claim
    # shouldn't fail an otherwise well-grounded multi-claim answer.
    SUPPORTED_CLAIM_FRACTION = 0.8

    def __init__(self, nli_model_name: str, unsupported_threshold: float = 0.5, device: str = "cpu"):
        # Lazy import so this module is importable without the full model stack loaded
        # (useful for unit-testing the retrieval/eval logic in isolation).
        from sentence_transformers import CrossEncoder

        self.threshold = unsupported_threshold
        # Defaults to CPU: this is a ~700MB DeBERTa model, and with the sentence-level
        # scoring approach we score MANY small (sentence, claim) pairs per query rather
        # than one large one — that's fine on CPU. Keeping it off GPU leaves that memory
        # for the Generator, which is the one model here that actually benefits from it.
        self.model = CrossEncoder(nli_model_name, device=device)

        # Don't hardcode the entailment index — different NLI checkpoints order their
        # labels differently (we hit this directly: this model uses
        # {0: contradiction, 1: entailment, 2: neutral}, not the more common
        # {0: contradiction, 1: neutral, 2: entailment}). Read it from the model instead.
        id2label = {k: v.lower() for k, v in self.model.model.config.id2label.items()}
        entailment_ids = [i for i, label in id2label.items() if "entail" in label]
        if not entailment_ids:
            raise ValueError(
                f"Could not find an 'entailment' label in this NLI model's id2label "
                f"mapping: {id2label}. Check the model card and set the index manually."
            )
        self._entailment_idx = entailment_ids[0]

    def _score_claim_against_chunks(self, claim: str, retrieved: list[RetrievalResult]) -> float:
        """Max-pool a single claim's entailment score across all SENTENCES in all retrieved
        chunks (not whole chunks — see module docstring for why). If ANY sentence from any
        retrieved chunk entails the claim, the claim counts as supported.
        """
        premise_sentences: list[str] = []
        for r in retrieved:
            premise_sentences.extend(_split_into_sentences(r.chunk.text))

        if not premise_sentences:
            return 0.0

        pairs = [(sentence, claim) for sentence in premise_sentences]
        raw_scores = self.model.predict(pairs, apply_softmax=True)
        entailment_scores = [float(s[self._entailment_idx]) for s in raw_scores]
        return max(entailment_scores)

    def score(
        self,
        answer: str,
        retrieved: list[RetrievalResult],
        claims: list[str] | None = None,
    ) -> FaithfulnessResult:
        """Score whether `answer` is entailed by the retrieved chunks, at claim granularity,
        checking each claim against individual sentences within the chunks.

        `claims` should normally come from Generator.decompose_claims(answer) — LLM-based
        decomposition is meaningfully better than the regex fallback used here when no
        claims list is provided (e.g. in unit tests or when no Generator is available).
        """
        if not retrieved or not answer.strip():
            return FaithfulnessResult(score=0.0, is_supported=False, claims=[], per_claim_scores=[])

        if claims is None:
            claims = _fallback_sentence_split(answer)
        if not claims:
            return FaithfulnessResult(score=0.0, is_supported=False, claims=[], per_claim_scores=[])

        per_claim_scores = [self._score_claim_against_chunks(c, retrieved) for c in claims]

        overall_score = sum(per_claim_scores) / len(per_claim_scores)
        supported_fraction = sum(1 for s in per_claim_scores if s >= self.threshold) / len(per_claim_scores)

        return FaithfulnessResult(
            score=overall_score,
            is_supported=supported_fraction >= self.SUPPORTED_CLAIM_FRACTION,
            claims=claims,
            per_claim_scores=per_claim_scores,
        )