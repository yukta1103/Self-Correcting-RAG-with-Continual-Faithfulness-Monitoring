"""Logs every (query, retrieved chunks, answer, faithfulness score) tuple to a jsonl file.

This log is the raw material for Phase 3 (mining hard negatives to fine-tune the reranker)
and Phase 4 (drift detection over faithfulness score and retrieval precision trends). Keeping
the schema stable and explicit here matters more than it looks like it should — everything
downstream depends on it staying consistent as the system evolves.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.eval.faithfulness import FaithfulnessResult
from src.retrieval.hybrid_retriever import RetrievalResult


def log_interaction(
    log_path: str,
    query: str,
    retrieved: list[RetrievalResult],
    answer: str,
    faithfulness: FaithfulnessResult | None,
    pipeline_version: str = "v1",
    user_flagged: bool | None = None,
) -> None:
    """Append one interaction record to the feedback log.

    user_flagged is left as an optional field for when you wire up an actual "thumbs down"
    signal from a UI — distinct from the automated faithfulness score, since the two can
    disagree and that disagreement is itself a useful signal (e.g. NLI scorer false negatives).
    """
    record = {
        "timestamp": time.time(),
        "pipeline_version": pipeline_version,
        "query": query,
        "retrieved_chunk_ids": [r.chunk.chunk_id for r in retrieved],
        "answer": answer,
        "faithfulness_score": faithfulness.score if faithfulness else None,
        "is_supported": faithfulness.is_supported if faithfulness else None,
        "claims": faithfulness.claims if faithfulness else None,
        "per_claim_scores": faithfulness.per_claim_scores if faithfulness else None,
        "user_flagged": user_flagged,
    }

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_feedback_log(log_path: str) -> list[dict]:
    path = Path(log_path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
