"""Chunking strategy for the corpus.

Uses a simple whitespace-token-based sliding window with overlap. This is intentionally
not the fanciest chunker (no semantic/recursive splitting yet) — the eval harness in
Phase 1 exists specifically so you can measure whether a fancier chunking strategy
actually improves retrieval quality later, rather than assuming it does.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.ingestion.loader import Document


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_document(doc: Document, chunk_size: int = 512, chunk_overlap: int = 64) -> list[Chunk]:
    """Split a document into overlapping chunks by whitespace-token count.

    chunk_size and chunk_overlap are in whitespace tokens, not model tokens — close enough
    for a baseline, and cheap to compute without loading a tokenizer per call.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    tokens = doc.text.split()
    if not tokens:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    stride = chunk_size - chunk_overlap

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_text = " ".join(tokens[start:end])
        chunk_id = f"{doc.doc_id}::chunk{idx}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                text=chunk_text,
                metadata={**doc.metadata, "chunk_index": idx},
            )
        )
        idx += 1
        if end == len(tokens):
            break
        start += stride

    return chunks


def chunk_corpus(docs: list[Document], chunk_size: int = 512, chunk_overlap: int = 64) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
