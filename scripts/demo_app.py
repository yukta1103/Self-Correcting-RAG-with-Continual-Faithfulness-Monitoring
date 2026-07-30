"""Gradio demo: query the RAG pipeline and see retrieval, generation, and faithfulness
scoring all in one place.

Usage:
    python scripts/demo_app.py

Loads all models ONCE at startup (unlike run_eval.py's per-invocation load), then serves
an interactive UI. Set share=True in the launch() call at the bottom for a temporary
public link (~72 hours) if you want to demo this to someone remotely.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
import yaml

from src.eval.faithfulness import FaithfulnessScorer
from src.generation.generator import Generator
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever

print("Loading config...")
with open("config.yaml") as f:
    config = yaml.safe_load(f)

print("Loading embedder + retriever index...")
embedder = Embedder(model_name=config["embedding"]["model_name"])
retriever = HybridRetriever(embedder)
retriever.load(config["index"]["save_dir"])

reranker = None
reranker_path = config.get("reranking", {}).get("model_path")
if reranker_path and Path(reranker_path).exists():
    print(f"Loading trained reranker from {reranker_path}...")
    reranker = CrossEncoderReranker(reranker_path)

print("Loading generator (this takes a few seconds)...")
generator = Generator(
    model_name=config["generation"]["model_name"],
    max_new_tokens=config["generation"]["max_new_tokens"],
    temperature=config["generation"]["temperature"],
    load_in_4bit=config["generation"]["load_in_4bit"],
)

print("Loading faithfulness scorer...")
faithfulness_scorer = FaithfulnessScorer(
    nli_model_name=config["faithfulness"]["nli_model_name"],
    unsupported_threshold=config["faithfulness"]["unsupported_threshold"],
)

TOP_K = config["retrieval"]["top_k"]
CANDIDATE_K = config.get("reranking", {}).get("candidate_k", TOP_K)

print("All models loaded. Launching UI...")


def answer_question(query: str):
    if not query.strip():
        return "Enter a question above.", "", ""

    if reranker is not None:
        wide_candidates = retriever.retrieve(query, top_k=CANDIDATE_K)
        retrieved = reranker.rerank(query, wide_candidates, top_k=TOP_K)
    else:
        retrieved = retriever.retrieve(query, top_k=TOP_K)

    answer = generator.generate(query, retrieved)
    claims = generator.decompose_claims(answer)
    faithfulness = faithfulness_scorer.score(answer, retrieved, claims=claims)

    # Retrieved chunks, formatted for display
    chunks_md = "\n\n".join(
        f"**[{i+1}] `{r.chunk.chunk_id}`** (score: {r.score:.3f})\n\n{r.chunk.text[:300]}..."
        for i, r in enumerate(retrieved)
    )

    # Faithfulness breakdown, formatted for display
    verdict = "✅ SUPPORTED" if faithfulness.is_supported else "⚠️ UNSUPPORTED (possible hallucination)"
    claims_md = f"### Overall: {verdict} (score: {faithfulness.score:.3f})\n\n"
    for claim, score in zip(faithfulness.claims, faithfulness.per_claim_scores):
        flag = "✅" if score >= faithfulness_scorer.threshold else "❌"
        claims_md += f"{flag} `{score:.3f}` — {claim}\n\n"

    return answer, chunks_md, claims_md


with gr.Blocks(title="Self-Correcting RAG Demo") as demo:
    gr.Markdown(
        "# Self-Correcting RAG with Continual Faithfulness Monitoring\n"
        "Ask a question about LangChain. The system retrieves relevant docs, generates an "
        "answer, then decomposes the answer into individual claims and checks each one "
        "against the retrieved context — catching unsupported or hallucinated details "
        "rather than just trusting the generation."
    )

    with gr.Row():
        query_input = gr.Textbox(
            label="Your question",
            placeholder="e.g. What is long-term memory in LangChain?",
            scale=4,
        )
        submit_btn = gr.Button("Ask", scale=1, variant="primary")

    with gr.Row():
        with gr.Column():
            answer_output = gr.Textbox(label="Generated Answer", lines=6)
            claims_output = gr.Markdown(label="Faithfulness Breakdown")
        with gr.Column():
            chunks_output = gr.Markdown(label="Retrieved Context")

    submit_btn.click(
        fn=answer_question,
        inputs=query_input,
        outputs=[answer_output, chunks_output, claims_output],
    )
    query_input.submit(
        fn=answer_question,
        inputs=query_input,
        outputs=[answer_output, chunks_output, claims_output],
    )

    gr.Examples(
        examples=[
            "What is long-term memory in LangChain?",
            "What tools can an agent use?",
            "What causes a MODEL_RATE_LIMIT error and how do I fix it?",
            "What's the difference between short-term and long-term memory?",
        ],
        inputs=query_input,
    )

if __name__ == "__main__":
    # share=True generates a temporary public link (~72 hours) — set this to True if you
    # want to send someone a live link instead of screen-sharing locally.
    demo.launch(share=False)