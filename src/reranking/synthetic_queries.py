"""Generates synthetic (query, source_chunk) pairs from the corpus using the LLM.

This exists because fine-tuning a reranker needs far more labeled data than a hand-built
eval set can realistically provide (8-25 examples isn't enough to train anything). Instead,
we generate plausible questions FOR each chunk — the chunk itself is then the "positive"
answer for that synthetic query. This is a well-established technique (sometimes called
"synthetic query generation" or "doc2query") for bootstrapping retrieval/reranking training
data when you don't have real user query logs yet.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.generation.generator import Generator
from src.ingestion.chunker import Chunk

QUERY_GENERATION_PROMPT = """Read the following passage from technical documentation. Write 2 \
realistic questions that a developer would ask, for which this passage would be THE correct \
answer. The questions should be answerable using ONLY this passage — don't ask about things not \
mentioned here. Output ONLY the questions, one per line, no numbering.

Passage:
{chunk_text}

Questions:"""


@dataclass
class SyntheticQuery:
    query: str
    source_chunk_id: str
    source_doc_id: str


def generate_synthetic_queries(
    generator: Generator,
    chunks: list[Chunk],
    max_chunk_chars: int = 1200,
) -> list[SyntheticQuery]:
    """Generate 2 synthetic questions per chunk. Truncates very long chunks before prompting
    (max_chunk_chars) purely to keep the generation prompt itself a reasonable length — this
    is a prompt-construction concern, unrelated to the NLI truncation bug from Phase 2.
    """
    synthetic_queries: list[SyntheticQuery] = []

    for i, chunk in enumerate(chunks):
        text = chunk.text[:max_chunk_chars]
        prompt = QUERY_GENERATION_PROMPT.format(chunk_text=text)

        raw_output = generator._run_chat_completion(prompt, max_new_tokens=150, temperature=0.7)
        questions = [q.strip("-*0123456789. \t") for q in raw_output.split("\n") if q.strip()]
        questions = [q for q in questions if len(q) > 10 and q.endswith("?")]

        for q in questions:
            synthetic_queries.append(
                SyntheticQuery(query=q, source_chunk_id=chunk.chunk_id, source_doc_id=chunk.doc_id)
            )

        if (i + 1) % 20 == 0:
            print(f"  generated queries for {i + 1}/{len(chunks)} chunks...")

    return synthetic_queries