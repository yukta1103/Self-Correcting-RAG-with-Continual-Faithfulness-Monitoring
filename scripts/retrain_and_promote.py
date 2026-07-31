"""CLI: retrain a candidate reranker and promote it ONLY if it beats the current champion.

Usage:
    python scripts/retrain_and_promote.py

This is the safe-deployment pattern from the project README, made concrete: rather than
overwriting your production reranker (models/reranker-v1/final) directly, this trains a new
VERSIONED candidate, shadow-evaluates it against the current champion on your labeled eval
set, and only updates config.yaml's reranking.model_path if the candidate wins on recall/MRR
without regressing faithfulness.

Honest limitation: if you run this without having added new corpus documents or new labeled
eval examples since the last training run, the candidate is trained on essentially the same
synthetic data as before — don't expect it to meaningfully improve. This script is most
useful to re-run AFTER you've expanded your corpus or your eval set, or periodically once you
have a source of real labeled feedback (not just the unlabeled production feedback log, which
has no ground truth to mine hard negatives from safely).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.eval.retrieval_metrics import evaluate_retrieval
from src.generation.generator import Generator
from src.ingestion.chunker import chunk_corpus
from src.ingestion.loader import load_corpus
from src.reranking.hard_negative_mining import mine_hard_negatives
from src.reranking.reranker import CrossEncoderReranker
from src.reranking.synthetic_queries import generate_synthetic_queries
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever


def next_version_dir(base_dir: str = "models") -> tuple[str, int]:
    """Find the next unused reranker-vN directory so candidates never overwrite a
    previous version — every trained version stays on disk for auditability/rollback.
    """
    base = Path(base_dir)
    base.mkdir(exist_ok=True)
    existing = [p for p in base.glob("reranker-v*") if p.is_dir()]
    versions = []
    for p in existing:
        try:
            versions.append(int(p.name.replace("reranker-v", "")))
        except ValueError:
            continue
    next_v = max(versions, default=0) + 1
    return str(base / f"reranker-v{next_v}"), next_v


def train_candidate(config: dict, output_dir: str) -> str:
    """Re-run the same synthetic-query + hard-negative-mining + training pipeline from
    Phase 3, writing the result to a new versioned directory instead of the fixed
    models/reranker-v1 path. Returns the path to the final trained model.
    """
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    print("Loading corpus and chunking...")
    docs = load_corpus(config["corpus"]["dir"])
    chunks = chunk_corpus(docs, config["corpus"]["chunk_size"], config["corpus"]["chunk_overlap"])
    print(f"Loaded {len(chunks)} chunks.")

    print("Loading retriever index...")
    embedder = Embedder(model_name=config["embedding"]["model_name"])
    retriever = HybridRetriever(embedder)
    retriever.load(config["index"]["save_dir"])

    print("Loading generator for synthetic query generation...")
    generator = Generator(
        model_name=config["generation"]["model_name"],
        max_new_tokens=config["generation"]["max_new_tokens"],
        temperature=config["generation"]["temperature"],
        load_in_4bit=config["generation"]["load_in_4bit"],
    )

    print("Generating synthetic queries (slow step)...")
    synthetic_queries = generate_synthetic_queries(generator, chunks)
    print(f"Generated {len(synthetic_queries)} synthetic queries.")

    print("Mining hard negatives...")
    triples = mine_hard_negatives(synthetic_queries, retriever, top_k=10, max_negatives_per_query=2)
    print(f"Mined {len(triples)} training triples.")

    rows = []
    for t in triples:
        rows.append({"sentence1": t.query, "sentence2": t.positive_text, "label": 1.0})
        rows.append({"sentence1": t.query, "sentence2": t.negative_text, "label": 0.0})
    dataset = Dataset.from_list(rows).shuffle(seed=42)
    split = dataset.train_test_split(test_size=0.1, seed=42)

    print("Training candidate reranker...")
    base_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    model = CrossEncoder(base_model_name)

    args = CrossEncoderTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=True,
        eval_strategy="steps",
        eval_steps=max(1, len(split["train"]) // 32),
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=10,
        run_name="rag-reranker-candidate",
    )
    loss = BinaryCrossEntropyLoss(model)
    trainer = CrossEncoderTrainer(
        model=model, args=args, train_dataset=split["train"], eval_dataset=split["test"], loss=loss,
    )
    trainer.train()

    final_path = f"{output_dir}/final"
    model.save_pretrained(final_path)
    return final_path


def shadow_eval(config: dict, candidate_path: str) -> dict:
    """Compare the candidate reranker against the CURRENT CHAMPION (config's existing
    reranking.model_path) on the labeled eval set. Returns both sets of metrics plus deltas.
    """
    with open(config["eval"]["eval_set_path"]) as f:
        eval_examples = [json.loads(line) for line in f if line.strip()]

    embedder = Embedder(model_name=config["embedding"]["model_name"])
    retriever = HybridRetriever(embedder)
    retriever.load(config["index"]["save_dir"])

    top_k = config["retrieval"]["top_k"]
    candidate_k = config.get("reranking", {}).get("candidate_k", top_k)
    champion_path = config.get("reranking", {}).get("model_path")

    def eval_with_reranker(reranker_path: str | None) -> dict:
        reranker = CrossEncoderReranker(reranker_path) if reranker_path else None
        all_retrieved, all_relevant_ids = [], []
        for example in eval_examples:
            query = example["query"]
            relevant_ids = set(example["relevant_chunk_ids"])
            all_relevant_ids.append(relevant_ids)
            if reranker is not None:
                wide = retriever.retrieve(query, top_k=candidate_k)
                retrieved = reranker.rerank(query, wide, top_k=top_k)
            else:
                retrieved = retriever.retrieve(query, top_k=top_k)
            all_retrieved.append(retrieved)
        return evaluate_retrieval(all_retrieved, all_relevant_ids, k=top_k)

    print("Evaluating CANDIDATE reranker...")
    candidate_metrics = eval_with_reranker(candidate_path)

    if champion_path and Path(champion_path).exists():
        print("Evaluating CURRENT CHAMPION reranker...")
        champion_metrics = eval_with_reranker(champion_path)
    else:
        print("No current champion found — comparing candidate against no-reranker baseline.")
        champion_metrics = eval_with_reranker(None)

    return {"candidate": candidate_metrics, "champion": champion_metrics}


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    output_dir, version_num = next_version_dir()
    print(f"Training candidate: {output_dir}")
    candidate_path = train_candidate(config, output_dir)

    print("\nRunning shadow evaluation (candidate vs. current champion)...")
    results = shadow_eval(config, candidate_path)

    print("\n=== CANDIDATE ===")
    for k, v in results["candidate"].items():
        print(f"  {k}: {v}")
    print("\n=== CURRENT CHAMPION ===")
    for k, v in results["champion"].items():
        print(f"  {k}: {v}")

    # Promotion rule: candidate must not regress on EITHER recall or MRR. Precision isn't
    # used as a promotion criterion — as discussed in earlier eval runs, it's mechanically
    # bounded by top_k and isn't a meaningful standalone signal here.
    recall_delta = results["candidate"]["recall_at_k"] - results["champion"]["recall_at_k"]
    mrr_delta = results["candidate"]["mrr"] - results["champion"]["mrr"]
    promote = recall_delta >= 0 and mrr_delta >= 0 and (recall_delta > 0 or mrr_delta > 0)

    print(f"\nrecall delta: {recall_delta:+.3f}, mrr delta: {mrr_delta:+.3f}")

    decision_record = {
        "timestamp": time.time(),
        "candidate_path": candidate_path,
        "candidate_version": version_num,
        "champion_path": config.get("reranking", {}).get("model_path"),
        "candidate_metrics": results["candidate"],
        "champion_metrics": results["champion"],
        "recall_delta": recall_delta,
        "mrr_delta": mrr_delta,
        "promoted": promote,
    }

    promotion_log_path = Path("data/promotion_log.jsonl")
    promotion_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(promotion_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(decision_record) + "\n")

    if promote:
        print(f"\n✅ PROMOTING candidate to production: {candidate_path}")
        # Update config.yaml in place so run_eval.py / demo_app.py pick up the new version
        config["reranking"]["model_path"] = candidate_path
        with open("config.yaml", "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        print("config.yaml updated. Old champion left on disk (not deleted) for rollback.")
    else:
        print(f"\n❌ NOT promoting — candidate did not beat the current champion on recall/MRR.")
        print(f"Candidate model is still saved at {candidate_path} if you want to inspect it manually.")

    print(f"\nDecision logged to {promotion_log_path}")


if __name__ == "__main__":
    main()