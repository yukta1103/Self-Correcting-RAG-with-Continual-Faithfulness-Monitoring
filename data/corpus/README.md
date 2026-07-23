# Corpus selection notes

Drop `.txt` or `.md` documents directly in this directory (subfolders are fine — the loader
recurses). Each file is treated as one document.

## What makes a good corpus for this project

The whole point of the "self-correcting" angle is catching cases where retrieval gives a
*plausible but wrong or outdated* answer — so the corpus should have some built-in tension:
documents that get revised, contradict each other across versions, or where recency actually
matters to correctness. Good candidates:

- A set of papers/preprints on a fast-moving research topic, spanning a few years, where later
  papers revise or contradict earlier claims (arXiv is a natural source — check the license/ToS
  for the specific papers you pull).
- Versioned policy or compliance documents (e.g. successive editions of a style guide, an API's
  changelog + docs, or terms-of-service revisions).
- Product documentation across major versions, where behavior changed between versions.

## What to avoid

- A single static, internally-consistent corpus (e.g. one textbook) — there's no "supersession"
  problem to catch, so the faithfulness/drift story has nothing interesting to demonstrate.
- Anything copyrighted that you can't legally redistribute or use for this purpose — for a
  research paper corpus, prefer arXiv preprints (check current arXiv terms) or your own writing.

## Naming convention (optional but useful)

If your documents have versions/dates, encode them in the filename, e.g. `policy_v1_2023.md`,
`policy_v2_2025.md`. The loader picks these up as-is; a later phase can parse dates from
filenames to detect "this chunk comes from a document that's since been superseded."
