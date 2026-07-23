"""Wraps a local HF model for grounded generation.

Kept as a thin, swappable interface: Phase 3's fine-tuned reranker and any future
policy fine-tuning both live behind the same call signature, so the eval harness
doesn't care which checkpoint is running underneath.
"""
from __future__ import annotations

from src.retrieval.hybrid_retriever import RetrievalResult

GROUNDED_PROMPT_TEMPLATE = """You are answering a question using ONLY the context provided below. \
If the context does not contain enough information to answer, say so explicitly rather than \
guessing. Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer (grounded strictly in the context above):"""


def build_context_block(results: list[RetrievalResult]) -> str:
    parts = []
    for i, r in enumerate(results):
        parts.append(f"[{i+1}] (source: {r.chunk.doc_id}) {r.chunk.text}")
    return "\n\n".join(parts)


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

    def generate(self, question: str, retrieved: list[RetrievalResult]) -> str:
        import torch  # lazy import, same reasoning as __init__

        context = build_context_block(retrieved)
        prompt = GROUNDED_PROMPT_TEMPLATE.format(context=context, question=question)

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
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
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