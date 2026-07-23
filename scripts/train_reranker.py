"""CLI: fine-tune a cross-encoder reranker on the mined (query, positive, negative) triples.

Usage:
    python scripts/train_reranker.py

Requires data/training/reranker_triples.jsonl to exist first — run
scripts/build_reranker_training_data.py to generate it.

Uses sentence-transformers' CrossEncoderTrainer (the current API as of sentence-transformers
v4.0+ — the older CrossEncoder.fit() method still exists for backwards compatibility, but the
Trainer-based approach is what's recommended going forward and is what this script uses).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    triples_path = Path("data/training/reranker_triples.jsonl")
    if not triples_path.exists():
        raise FileNotFoundError(
            f"{triples_path} not found. Run scripts/build_reranker_training_data.py first."
        )

    with open(triples_path) as f:
        triples = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(triples)} training triples.")

    # Each triple becomes two training ROWS: one positive pair (label=1.0), one negative
    # pair (label=0.0). BinaryCrossEntropyLoss expects exactly this (sentence1, sentence2,
    # label) shape for a num_labels=1 cross-encoder.
    rows = []
    for t in triples:
        rows.append({"sentence1": t["query"], "sentence2": t["positive_text"], "label": 1.0})
        rows.append({"sentence1": t["query"], "sentence2": t["negative_text"], "label": 0.0})

    dataset = Dataset.from_list(rows).shuffle(seed=42)

    # Small held-out slice purely to watch training loss trend — not a real eval set,
    # your data/eval_sets/eval_v1.jsonl retrieval metrics are the real judge of whether
    # this reranker actually helps, via the shadow-eval comparison script.
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset, eval_dataset = split["train"], split["test"]
    print(f"Train rows: {len(train_dataset)}, eval rows: {len(eval_dataset)}")

    base_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    print(f"Loading base model: {base_model_name}")
    model = CrossEncoder(base_model_name)

    output_dir = "models/reranker-v1"
    args = CrossEncoderTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=True,  # set to False here if your GPU/driver combo errors on fp16
        eval_strategy="steps",
        eval_steps=max(1, len(train_dataset) // 32),
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=10,
        run_name="rag-reranker-v1",
    )

    loss = BinaryCrossEntropyLoss(model)

    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )

    print("Starting training...")
    trainer.train()

    final_path = f"{output_dir}/final"
    model.save_pretrained(final_path)
    print(f"Saved fine-tuned reranker to {final_path}")


if __name__ == "__main__":
    main()