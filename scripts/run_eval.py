"""CLI: run the eval harness — retrieval metrics + faithfulness — against a labeled eval set.

Usage:
    python scripts/run_eval.py --eval-set data/eval_sets/eval_v1.jsonl

Eval set format (jsonl), one query per line:
    {"query": "...", "relevant_chunk_ids": ["doc1::chunk3", "doc1::chunk4"]}

See data/eval_sets/README.md for how to build this by hand for your chosen corpus.

Reranking: if a trained reranker exists at config["reranking"]["model_path"] (see
scripts/train_reranker.py), it's used by default as a second retrieval stage — hybrid
retrieval pulls a wider candidate set (reranking.candidate_k), the reranker re-scores and
cuts it down to the final top_k. This is "promoted" behavior: scripts/eval_reranker_shadow.py
is what proved this actually helps before it became the default path here. Use --no-rerank
to fall back to plain hybrid retrieval (e.g. for comparison, or if no reranker is trained yet).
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
from src.reranking.reranker import CrossEncoderReranker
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
    parser.add_argument("--no-rerank", action="store_true",
                         help="Disable the fine-tuned reranker even if one is trained, "
                              "falling back to plain hybrid retrieval.")
    parser.add_argument("--fast-claims", action="store_true",
                         help="Use the cheaper regex sentence-split fallback instead of "
                              "LLM-based claim decomposition. Faster (one generate() call "
                              "per query instead of two) but less accurate faithfulness "
                              "scoring. Default: LLM-based decomposition (validated safe "
                              "and clearly more accurate at top_k=6).")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    eval_set_path = args.eval_set or config["eval"]["eval_set_path"]
    eval_examples = load_eval_set(eval_set_path)
    print(f"Loaded {len(eval_examples)} eval examples.")

    embedder = Embedder(model_name=config["embedding"]["model_name"])
    retriever = HybridRetriever(embedder)
    retriever.load(config["index"]["save_dir"])

    reranker = None
    reranker_path = config.get("reranking", {}).get("model_path")
    if not args.no_rerank and reranker_path and Path(reranker_path).exists():
        print(f"Loading trained reranker from {reranker_path}...")
        reranker = CrossEncoderReranker(reranker_path)
        pipeline_version = "v2-reranked"
    else:
        if args.no_rerank:
            print("Reranker disabled via --no-rerank; using plain hybrid retrieval.")
        else:
            print(
                f"No trained reranker found at {reranker_path!r}; using plain hybrid "
                f"retrieval. Run scripts/train_reranker.py to enable reranking."
            )
        pipeline_version = "v1-baseline"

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

    top_k = config["retrieval"]["top_k"]
    candidate_k = config.get("reranking", {}).get("candidate_k", top_k)

    # Belt-and-suspenders: clear any fragmentation left over from loading 4 separate
    # models before entering the loop, since that's cheap and free memory headroom matters
    # a lot on an 8GB card.
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    all_retrieved = []
    all_relevant_ids = []
    faithfulness_results = []

    for example in eval_examples:
        query = example["query"]
        relevant_ids = set(example["relevant_chunk_ids"])

        if reranker is not None:
            wide_candidates = retriever.retrieve(query, top_k=candidate_k)
            retrieved = reranker.rerank(query, wide_candidates, top_k=top_k)
        else:
            retrieved = retriever.retrieve(query, top_k=top_k)

        all_retrieved.append(retrieved)
        all_relevant_ids.append(relevant_ids)

        if generator and faithfulness_scorer:
            answer = generator.generate(query, retrieved)

            if args.fast_claims:
                claims = None  # FaithfulnessScorer falls back to regex sentence-splitting
            else:
                # LLM-based claim decomposition: split the answer into atomic claims before
                # scoring, since scoring a whole paragraph against a chunk in one shot mostly
                # returns "neutral" from the NLI model even for correct answers. Validated at
                # top_k=6 as safe (no OOM) and clearly more accurate — see config.yaml note.
                claims = generator.decompose_claims(answer)

            faithfulness = faithfulness_scorer.score(answer, retrieved, claims=claims)
            faithfulness_results.append(faithfulness)

            log_interaction(
                log_path=config["logging"]["feedback_log_path"],
                query=query,
                retrieved=retrieved,
                answer=answer,
                faithfulness=faithfulness,
                pipeline_version=pipeline_version,
            )

    retrieval_metrics = evaluate_retrieval(
        all_retrieved, all_relevant_ids, k=top_k
    )

    print(f"\n=== Retrieval metrics (pipeline: {pipeline_version}) ===")
    for k, v in retrieval_metrics.items():
        print(f"  {k}: {v}")

    if faithfulness_results:
        avg_faithfulness = sum(r.score for r in faithfulness_results) / len(faithfulness_results)
        unsupported_rate = sum(1 for r in faithfulness_results if not r.is_supported) / len(faithfulness_results)
        print("\n=== Faithfulness metrics ===")
        print(f"  avg_faithfulness_score: {avg_faithfulness:.3f}")
        print(f"  unsupported_answer_rate: {unsupported_rate:.3f}")
    else:
        avg_faithfulness = None
        unsupported_rate = None

    # Log this run's summary metrics to a history file — this is what the drift dashboard
    # (scripts/dashboard.py) charts across multiple runs over time. Separate from the
    # per-INTERACTION feedback log: this is per-RUN, so it tracks "how is eval-set
    # performance trending" rather than individual query outcomes.
    import time
    history_path = Path("data/eval_sets/eval_history.jsonl")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": time.time(),
            "pipeline_version": pipeline_version,
            "top_k": top_k,
            "n_queries": retrieval_metrics["n_queries"],
            "precision_at_k": retrieval_metrics["precision_at_k"],
            "recall_at_k": retrieval_metrics["recall_at_k"],
            "mrr": retrieval_metrics["mrr"],
            "avg_faithfulness_score": avg_faithfulness,
            "unsupported_answer_rate": unsupported_rate,
        }) + "\n")


if __name__ == "__main__":
    main()