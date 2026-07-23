"""Wraps a local HF model for grounded generation and claim decomposition.

Kept as a thin, swappable interface: Phase 3's fine-tuned reranker and any future
policy fine-tuning both live behind the same call signature, so the eval harness
doesn't care which checkpoint is running underneath.
"""
from __future__ import annotations

import re

from src.retrieval.hybrid_retriever import RetrievalResult

GROUNDED_PROMPT_TEMPLATE = """You are answering a question using ONLY the context provided below. \
If the context does not contain enough information to answer, say so explicitly rather than \
guessing. Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer (grounded strictly in the context above):"""

# Used for claim decomposition: breaking a multi-sentence answer into independent,
# individually-checkable factual claims. This exists because scoring a whole paragraph
# against a single chunk with an NLI model produces mostly "neutral" (not "entailment")
# even for fully correct answers — NLI models are trained on short, single-sentence
# premise/hypothesis pairs, not paragraph-vs-paragraph comparisons. Decomposing into
# atomic claims and scoring each one individually is the standard fix for this
# (the same approach used in FActScore-style faithfulness evaluation).
CLAIM_DECOMPOSITION_PROMPT = """Break the following answer into a list of short, independent \
factual claims. Each claim should be a single, standalone, verifiable statement that could be \
true or false on its own. Output ONLY the claims, one per line, with no numbering, bullets, or \
extra commentary.

Answer:
{answer}

Claims (one per line):"""


def build_context_block(results: list[RetrievalResult]) -> str:
    parts = []
    for i, r in enumerate(results):
        parts.append(f"[{i+1}] (source: {r.chunk.doc_id}) {r.chunk.text}")
    return "\n\n".join(parts)


def _fallback_sentence_split(answer: str) -> list[str]:
    """Lightweight regex-based sentence splitter, used if LLM-based decomposition isn't
    available (e.g. no Generator instance on hand). Much cruder than LLM decomposition —
    a single sentence can still bundle multiple claims — but better than nothing.
    """
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    return [s.strip() for s in sentences if s.strip()]


class Generator:
    def __init__(self, model_name: str, max_new_tokens: int = 256, temperature: float = 0.2,
                 load_in_4bit: bool = True):
        # Lazy imports: keep this module importable (e.g. for eval harness unit tests)
        # without requiring a GPU or the full transformers/bitsandbytes stack.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        quant_config = None
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto",
        )

    def _run_chat_completion(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        """Shared low-level call: turn a prompt into a generated string. Both grounded
        answer generation and claim decomposition are just different prompts through the
        same underlying model, so this is the one place that touches model.generate().
        """
        import torch  # lazy import, same reasoning as __init__

        messages = [{"role": "user", "content": prompt}]
        # return_dict=True explicitly, so we always get a BatchEncoding we can unpack with
        # **inputs — relying on the old "returns a raw tensor" behavior broke across
        # transformers versions, since apply_chat_template's default return shape changed.
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )
        response = self.tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        # Repeated generate() calls in a long-running eval loop can fragment the CUDA
        # allocator's cache until it OOMs even though total live memory is small. Freeing
        # explicitly here trades a little speed for headroom, which matters on an 8GB card.
        del inputs, output_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return response.strip()

    def generate(self, question: str, retrieved: list[RetrievalResult]) -> str:
        context = build_context_block(retrieved)
        prompt = GROUNDED_PROMPT_TEMPLATE.format(context=context, question=question)
        return self._run_chat_completion(prompt, self.max_new_tokens, self.temperature)

    def decompose_claims(self, answer: str) -> list[str]:
        """Break `answer` into independent factual claims using the LLM itself.

        Falls back to a crude regex sentence split if the model's output is empty or
        clearly malformed (e.g. it ignored the instruction and echoed the whole answer
        back as one line) — better to under-decompose than to crash the eval run.
        """
        if not answer.strip():
            return []

        prompt = CLAIM_DECOMPOSITION_PROMPT.format(answer=answer)
        # Deterministic (temperature=0) since this is a structural transformation task,
        # not creative generation — we want the same answer to decompose the same way.
        raw_output = self._run_chat_completion(prompt, max_new_tokens=300, temperature=0.0)

        claims = [line.strip("-*• \t") for line in raw_output.split("\n") if line.strip()]
        claims = [c for c in claims if c]

        if not claims:
            return _fallback_sentence_split(answer)
        return claims