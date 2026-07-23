# Building the eval set

`eval_v1.jsonl` (referenced in config.yaml) is a hand-labeled set of queries with the chunk IDs
that should be retrieved for each. One JSON object per line:

```json
{"query": "What changed between v1 and v2 of the policy?", "relevant_chunk_ids": ["policy_v2_2025::chunk0", "policy_v2_2025::chunk1"]}
```

## How to build this without it being busywork

1. Build the index first (`python scripts/build_index.py`).
2. Write 15-30 realistic queries you'd actually ask this corpus.
3. For each query, run retrieval with `--skip-generation` and manually check which chunks
   *should* have been returned by reading the corpus, not just accepting whatever came back —
   otherwise you're grading the system against its own mistakes.
4. Include a few deliberately adversarial queries: ones where the "obvious" retrieval would grab
   an outdated/superseded document, so you have at least a few examples where your hybrid
   retriever needs to get the *right version* of a fact, not just *a* version.

This file is small and hand-crafted on purpose — the point of Phase 1 isn't scale, it's having
a reliable ground truth so later phases (adaptive reranking, drift detection) have something
honest to measure improvement against.
