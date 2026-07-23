"""CLI: shadow-eval comparison — retrieval metrics WITH vs WITHOUT the fine-tuned reranker.

Usage:
    python scripts/eval_reranker_shadow.py

This is the "prove it helped, don't just assume it did" step. Runs your existing labeled
eval set (data/eval_sets/eval_v1.jsonl) through two pipelines:
  1. Baseline: hybrid retrieval alone, top_k results.
  2. Candidate: hybrid retrieval pulls a WIDER net (reranking.candidate_k), then the
     fine-tuned reranker re-scores and cuts down to the same top_k for a fair comparison.

Only promote the reranker (i.e. wire it into run_eval.py / production use) if it actually
wins on recall/MRR here — this mirrors the shadow-deployment pattern described in the
project README, just without the full continuous-deployment infrastructure around it yet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.eval.retrieval_metrics import evaluate_retrieval
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever


def load_eval_set(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    eval_examples = load_eval_set(config["eval"]["eval_set_path"])
    print(f"Loaded {len(eval_examples)} eval examples.")

    embedder = Embedder(model_name=config["embedding"]["model_name"])
    retriever = HybridRetriever(embedder)
    retriever.load(config["index"]["save_dir"])

    reranker_path = config["reranking"]["model_path"]
    if not Path(reranker_path).exists():
        raise FileNotFoundError(
            f"No trained reranker found at {reranker_path}. Run scripts/train_reranker.py first."
        )
    reranker = CrossEncoderReranker(reranker_path)

    top_k = config["retrieval"]["top_k"]
    candidate_k = config["reranking"]["candidate_k"]

    baseline_retrieved, reranked_retrieved, all_relevant_ids = [], [], []

    for example in eval_examples:
        query = example["query"]
        relevant_ids = set(example["relevant_chunk_ids"])
        all_relevant_ids.append(relevant_ids)

        baseline_results = retriever.retrieve(query, top_k=top_k)
        baseline_retrieved.append(baseline_results)

        wide_candidates = retriever.retrieve(query, top_k=candidate_k)
        reranked_results = reranker.rerank(query, wide_candidates, top_k=top_k)
        reranked_retrieved.append(reranked_results)

    baseline_metrics = evaluate_retrieval(baseline_retrieved, all_relevant_ids, k=top_k)
    reranked_metrics = evaluate_retrieval(reranked_retrieved, all_relevant_ids, k=top_k)

    print("\n=== BASELINE (hybrid retrieval only) ===")
    for k, v in baseline_metrics.items():
        print(f"  {k}: {v}")

    print("\n=== WITH RERANKER ===")
    for k, v in reranked_metrics.items():
        print(f"  {k}: {v}")

    print("\n=== DELTA (reranker - baseline) ===")
    for key in ("precision_at_k", "recall_at_k", "mrr"):
        delta = reranked_metrics[key] - baseline_metrics[key]
        sign = "+" if delta >= 0 else ""
        print(f"  {key}: {sign}{delta:.3f}")


if __name__ == "__main__":
    main()