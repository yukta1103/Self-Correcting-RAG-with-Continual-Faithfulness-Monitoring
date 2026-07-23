"""CLI: build the hybrid retrieval index from data/corpus.

Usage:
    python scripts/build_index.py --corpus-dir data/corpus --save-dir data/index
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root (parent of this scripts/ folder) is on sys.path so
# `from src...` imports work no matter what directory this script is invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.ingestion.chunker import chunk_corpus
from src.ingestion.loader import load_corpus
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--corpus-dir", default=None, help="Overrides config.yaml corpus.dir")
    parser.add_argument("--save-dir", default=None, help="Overrides config.yaml index.save_dir")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    corpus_dir = args.corpus_dir or config["corpus"]["dir"]
    save_dir = args.save_dir or config["index"]["save_dir"]

    print(f"Loading corpus from {corpus_dir} ...")
    docs = load_corpus(corpus_dir)
    print(f"Loaded {len(docs)} documents.")

    chunks = chunk_corpus(
        docs,
        chunk_size=config["corpus"]["chunk_size"],
        chunk_overlap=config["corpus"]["chunk_overlap"],
    )
    print(f"Produced {len(chunks)} chunks.")

    embedder = Embedder(
        model_name=config["embedding"]["model_name"],
        batch_size=config["embedding"]["batch_size"],
    )
    retriever = HybridRetriever(embedder)

    print("Building hybrid index (embeddings + BM25) ...")
    retriever.build(chunks)

    retriever.save(save_dir)
    print(f"Index saved to {save_dir}")


if __name__ == "__main__":
    main()
