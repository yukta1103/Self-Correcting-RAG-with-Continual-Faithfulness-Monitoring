"""CLI: run the eval harness — retrieval metrics + faithfulness — against a labeled eval set.

Usage:
    python scripts/run_eval.py --eval-set data/eval_sets/eval_v1.jsonl

Eval set format (jsonl), one query per line:
    {"query": "...", "relevant_chunk_ids": ["doc1::chunk3", "doc1::chunk4"]}

See data/eval_sets/README.md for how to build this by hand for your chosen corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the project root (parent of this scripts/ folder) is on sys.path so
# `from src...` imports work no matter what directory this script is invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.eval.faithfulness import FaithfulnessScorer
from src.eval.retrieval_metrics import evaluate_retrieval
from src.feedback.logger import log_interaction
from src.generation.generator import Generator
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever


def load_eval_set(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--eval-set", default=None)
    parser.add_argument("--skip-generation", action="store_true",
                         help="Only evaluate retrieval, skip LLM generation + faithfulness "
                              "(useful for quick iteration on chunking/retrieval without GPU).")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    eval_set_path = args.eval_set or config["eval"]["eval_set_path"]
    eval_examples = load_eval_set(eval_set_path)
    print(f"Loaded {len(eval_examples)} eval examples.")

    embedder = Embedder(model_name=config["embedding"]["model_name"])
    retriever = HybridRetriever(embedder)
    retriever.load(config["index"]["save_dir"])

    generator = None
    faithfulness_scorer = None
    if not args.skip_generation:
        generator = Generator(
            model_name=config["generation"]["model_name"],
            max_new_tokens=config["generation"]["max_new_tokens"],
            temperature=config["generation"]["temperature"],
            load_in_4bit=config["generation"]["load_in_4bit"],
        )
        faithfulness_scorer = FaithfulnessScorer(
            nli_model_name=config["faithfulness"]["nli_model_name"],
            unsupported_threshold=config["faithfulness"]["unsupported_threshold"],
        )

    all_retrieved = []
    all_relevant_ids = []
    faithfulness_results = []

    for example in eval_examples:
        query = example["query"]
        relevant_ids = set(example["relevant_chunk_ids"])

        retrieved = retriever.retrieve(query, top_k=config["retrieval"]["top_k"])
        all_retrieved.append(retrieved)
        all_relevant_ids.append(relevant_ids)

        if generator and faithfulness_scorer:
            answer = generator.generate(query, retrieved)
            # LLM-based claim decomposition: split the answer into atomic claims before
            # scoring, since scoring a whole paragraph against a chunk in one shot mostly
            # returns "neutral" from the NLI model even for correct answers.
            claims = generator.decompose_claims(answer)
            faithfulness = faithfulness_scorer.score(answer, retrieved, claims=claims)
            faithfulness_results.append(faithfulness)

            log_interaction(
                log_path=config["logging"]["feedback_log_path"],
                query=query,
                retrieved=retrieved,
                answer=answer,
                faithfulness=faithfulness,
                pipeline_version="v1",
            )

    retrieval_metrics = evaluate_retrieval(
        all_retrieved, all_relevant_ids, k=config["retrieval"]["top_k"]
    )

    print("\n=== Retrieval metrics ===")
    for k, v in retrieval_metrics.items():
        print(f"  {k}: {v}")

    if faithfulness_results:
        avg_faithfulness = sum(r.score for r in faithfulness_results) / len(faithfulness_results)
        unsupported_rate = sum(1 for r in faithfulness_results if not r.is_supported) / len(faithfulness_results)
        print("\n=== Faithfulness metrics ===")
        print(f"  avg_faithfulness_score: {avg_faithfulness:.3f}")
        print(f"  unsupported_answer_rate: {unsupported_rate:.3f}")


if __name__ == "__main__":
    main()
