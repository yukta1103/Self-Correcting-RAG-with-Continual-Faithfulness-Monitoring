"""Streamlit dashboard: faithfulness/retrieval trends over time, drift alerts, and
reranker promotion history.

Usage:
    streamlit run scripts/dashboard.py

Reads three data sources, all optional (dashboard degrades gracefully if any are missing):
  - data/eval_sets/feedback_log.jsonl  → per-INTERACTION faithfulness scores (live/demo usage)
  - data/eval_sets/eval_history.jsonl  → per-RUN retrieval + faithfulness summary metrics
  - data/promotion_log.jsonl           → reranker version history and promote/reject decisions
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.monitoring.drift import detect_faithfulness_drift, detect_unsupported_rate_spike

st.set_page_config(page_title="RAG Faithfulness Monitoring", layout="wide")
st.title("Self-Correcting RAG — Monitoring Dashboard")
st.caption(
    "Tracks faithfulness/retrieval trends over time and flags drift. Reference-free "
    "faithfulness scoring means this works on live/unlabeled usage, not just the eval set."
)


def load_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


feedback_log = load_jsonl("data/eval_sets/feedback_log.jsonl")
eval_history = load_jsonl("data/eval_sets/eval_history.jsonl")
promotion_log = load_jsonl("data/promotion_log.jsonl")

# ── Drift alert banner ──────────────────────────────────────────────────────
st.header("Drift Status")

if not feedback_log:
    st.info(
        "No feedback log data yet. Drift detection needs interaction history — "
        "run scripts/run_eval.py or use the demo app a few times to generate some."
    )
else:
    scores = [r["faithfulness_score"] for r in feedback_log if r.get("faithfulness_score") is not None]
    supported_flags = [r["is_supported"] for r in feedback_log if r.get("is_supported") is not None]

    col1, col2 = st.columns(2)

    with col1:
        drift = detect_faithfulness_drift(scores)
        if drift is None:
            st.warning(
                f"Not enough history for drift detection yet ({len(scores)} interactions logged, "
                f"need at least 40 — 2 windows of 20)."
            )
        elif drift.is_drifting:
            st.error(
                f"⚠️ FAITHFULNESS DRIFT DETECTED\n\n"
                f"Recent window avg: {drift.recent_mean:.3f} vs. baseline: {drift.baseline_mean:.3f} "
                f"(Δ {drift.delta:+.3f})"
            )
        else:
            st.success(
                f"✅ Faithfulness stable\n\n"
                f"Recent window avg: {drift.recent_mean:.3f} vs. baseline: {drift.baseline_mean:.3f} "
                f"(Δ {drift.delta:+.3f})"
            )

    with col2:
        rate_drift = detect_unsupported_rate_spike(supported_flags)
        if rate_drift is None:
            st.warning("Not enough history for unsupported-rate tracking yet.")
        elif rate_drift.is_drifting:
            st.error(
                f"⚠️ UNSUPPORTED RATE SPIKE\n\n"
                f"Recent: {rate_drift.recent_mean:.1%} vs. baseline: {rate_drift.baseline_mean:.1%} "
                f"(Δ {rate_drift.delta:+.1%})"
            )
        else:
            st.success(
                f"✅ Unsupported rate stable\n\n"
                f"Recent: {rate_drift.recent_mean:.1%} vs. baseline: {rate_drift.baseline_mean:.1%} "
                f"(Δ {rate_drift.delta:+.1%})"
            )

# ── Faithfulness trend over time ────────────────────────────────────────────
st.header("Faithfulness Score Trend (live interactions)")
if feedback_log:
    import pandas as pd

    df = pd.DataFrame(feedback_log)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df.sort_values("timestamp")
    st.line_chart(df.set_index("timestamp")["faithfulness_score"])

    st.subheader("Recent interactions")
    display_cols = ["timestamp", "query", "faithfulness_score", "is_supported", "pipeline_version"]
    available_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(df[available_cols].sort_values("timestamp", ascending=False).head(20))
else:
    st.info("No interactions logged yet.")

# ── Eval-run history (retrieval + faithfulness metrics per run) ────────────
st.header("Eval Run History (retrieval + faithfulness metrics per run)")
if eval_history:
    import pandas as pd

    hist_df = pd.DataFrame(eval_history)
    hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"], unit="s")
    hist_df = hist_df.sort_values("timestamp")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Retrieval metrics")
        st.line_chart(hist_df.set_index("timestamp")[["precision_at_k", "recall_at_k", "mrr"]])
    with col2:
        st.subheader("Faithfulness metrics")
        cols_available = [c for c in ["avg_faithfulness_score", "unsupported_answer_rate"] if c in hist_df.columns]
        if cols_available:
            st.line_chart(hist_df.set_index("timestamp")[cols_available])

    st.dataframe(hist_df.sort_values("timestamp", ascending=False))
else:
    st.info(
        "No eval run history yet. Each run of scripts/run_eval.py appends a summary "
        "here automatically — run it a few times (ideally after making changes) to "
        "build up a trend."
    )

# ── Reranker promotion history ──────────────────────────────────────────────
st.header("Reranker Version History")
if promotion_log:
    import pandas as pd

    promo_df = pd.DataFrame(promotion_log)
    promo_df["timestamp"] = pd.to_datetime(promo_df["timestamp"], unit="s")
    promo_df = promo_df.sort_values("timestamp", ascending=False)

    for _, row in promo_df.iterrows():
        status = "✅ PROMOTED" if row["promoted"] else "❌ Rejected"
        with st.expander(
            f"{status} — v{row['candidate_version']} — "
            f"{row['timestamp'].strftime('%Y-%m-%d %H:%M')} — "
            f"recall Δ{row['recall_delta']:+.3f}, MRR Δ{row['mrr_delta']:+.3f}"
        ):
            st.json({
                "candidate_path": row["candidate_path"],
                "champion_path": row["champion_path"],
                "candidate_metrics": row["candidate_metrics"],
                "champion_metrics": row["champion_metrics"],
            })
else:
    st.info(
        "No retraining/promotion history yet. Run scripts/retrain_and_promote.py to "
        "train a new candidate reranker and log a promotion decision here."
    )