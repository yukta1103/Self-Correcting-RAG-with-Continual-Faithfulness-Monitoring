# Self-Correcting RAG: Continual Faithfulness Monitoring

A retrieval-augmented generation system that doesn't just answer questions — it watches its own
answers for hallucination, logs failures, and adapts its retrieval/reranking pipeline over time
based on what actually goes wrong in production.

Most RAG portfolio projects stop at "it retrieves chunks and generates an answer." This one treats
that as the starting point, not the finish line. The interesting engineering problem here is:
**how do you know when a RAG system is quietly getting worse, and how do you fix it without
regressing something else?**

## Why this exists

Static RAG pipelines degrade silently. New documents get added to the corpus, older documents
become outdated or contradicted, query patterns shift, and embeddings that worked well for one
type of question retrieve badly for another. A production RAG system needs to answer three
questions a basic RAG demo never asks:

1. Is this specific answer actually supported by what we retrieved? (faithfulness)
2. Are we systematically failing on some slice of queries or documents? (drift detection)
3. If we change the retrieval pipeline to fix that, did it actually help — or did it just move
   the problem somewhere else? (safe evaluation before promotion)

## Architecture

```
                     ┌─────────────────┐
   query ──────────► │ Hybrid Retriever │ (BM25 + dense embeddings, reciprocal rank fusion)
                     └────────┬─────────┘
                              │ top-k chunks
                              ▼
                     ┌─────────────────┐
                     │    Generator     │ (local LLM, grounded in retrieved context)
                     └────────┬─────────┘
                              │ answer
                              ▼
                     ┌─────────────────┐
                     │  Faithfulness    │ (NLI-based: is the answer entailed by the
                     │    Scorer        │  retrieved chunks, or is it unsupported?)
                     └────────┬─────────┘
                              │ score + flagged failures
                              ▼
                     ┌─────────────────┐
                     │ Feedback Logger  │ (query, chunks, answer, score → jsonl)
                     └────────┬─────────┘
                              │ periodic batch
                              ▼
                     ┌─────────────────┐
                     │ Adaptive Layer   │ (mine hard negatives from failures,
                     │                  │  fine-tune reranker, re-evaluate)
                     └────────┬─────────┘
                              │ candidate pipeline v2
                              ▼
                     ┌─────────────────┐
                     │ Shadow Eval      │ (v2 runs alongside v1 on held-out set;
                     │                  │  promote only if it wins)
                     └─────────────────┘
```

## Build phases

- **Phase 1 (this scaffold):** hybrid retrieval baseline + eval harness. Get "what does good
  even mean here" nailed down before anything adaptive gets built on top of it.
- **Phase 2:** faithfulness/hallucination detector + feedback logging.
- **Phase 3:** adaptive reranker fine-tuned from logged failures (hard-negative mining).
- **Phase 4:** drift dashboard + shadow-deploy-before-promote pipeline versioning.

## Corpus choice

Deliberately avoiding "chat with a PDF." The interesting version of this problem needs a corpus
where documents can *contradict or supersede* each other over time — e.g. a fast-moving research
area, or a set of policy/compliance documents that get revised. That's what makes "is this answer
still true, or was it superseded" a real problem instead of a formality. See
`data/corpus/README.md` for the corpus-selection notes once you've picked one.

## Repo structure

```
src/
  ingestion/    chunking + document loading
  retrieval/    embeddings + hybrid (BM25 + dense) retriever
  generation/   LLM wrapper, grounded prompting
  eval/         retrieval metrics + faithfulness scoring + eval harness
  feedback/     failure logging
  dashboard/    Streamlit monitoring dashboard (phase 4)
scripts/        CLI entry points (build_index, run_eval, ingest)
data/
  corpus/       source documents
  eval_sets/    hand-labeled query -> relevant chunk-ids for retrieval eval
tests/
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/build_index.py --corpus-dir data/corpus
python scripts/run_eval.py --eval-set data/eval_sets/eval_v1.jsonl
```

## Status

Phase 1 in progress: hybrid retriever + eval harness scaffolded and runnable end-to-end on a
placeholder corpus. Faithfulness scoring, adaptive reranking, and the drift dashboard are stubbed
with clear interfaces so they slot in without refactoring the retrieval core.
