"""CLI: generate synthetic queries + mine hard negatives, save as reranker training data.

Usage:
    python scripts/build_reranker_training_data.py

Output: data/training/reranker_triples.jsonl, one (query, positive, negative) triple per line.

This is the expensive, slow step (one LLM call per chunk for query generation, one retrieval
call per synthetic query for negative mining) — it's meant to be run once, not iterated on
repeatedly. Re-run it if you significantly change the corpus.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.generation.generator import Generator
from src.ingestion.chunker import chunk_corpus
from src.ingestion.loader import load_corpus
from src.reranking.hard_negative_mining import mine_hard_negatives
from src.reranking.synthetic_queries import generate_synthetic_queries
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    print("Loading corpus and chunking (must match the index you already built)...")
    docs = load_corpus(config["corpus"]["dir"])
    chunks = chunk_corpus(
        docs, config["corpus"]["chunk_size"], config["corpus"]["chunk_overlap"]
    )
    print(f"Loaded {len(chunks)} chunks.")

    print("Loading retriever index (used for hard-negative mining)...")
    embedder = Embedder(model_name=config["embedding"]["model_name"])
    retriever = HybridRetriever(embedder)
    retriever.load(config["index"]["save_dir"])

    print("Loading generator (used for synthetic query generation)...")
    generator = Generator(
        model_name=config["generation"]["model_name"],
        max_new_tokens=config["generation"]["max_new_tokens"],
        temperature=config["generation"]["temperature"],
        load_in_4bit=config["generation"]["load_in_4bit"],
    )

    print(f"Generating synthetic queries for {len(chunks)} chunks (this is the slow part)...")
    synthetic_queries = generate_synthetic_queries(generator, chunks)
    print(f"Generated {len(synthetic_queries)} synthetic queries.")

    print("Mining hard negatives against the current retriever...")
    triples = mine_hard_negatives(synthetic_queries, retriever, top_k=10, max_negatives_per_query=2)
    print(f"Mined {len(triples)} training triples.")

    out_path = Path("data/training/reranker_triples.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for t in triples:
            f.write(json.dumps({
                "query": t.query,
                "positive_chunk_id": t.positive_chunk_id,
                "positive_text": t.positive_text,
                "negative_chunk_id": t.negative_chunk_id,
                "negative_text": t.negative_text,
            }) + "\n")

    print(f"Saved {len(triples)} triples to {out_path}")


if __name__ == "__main__":
    main()