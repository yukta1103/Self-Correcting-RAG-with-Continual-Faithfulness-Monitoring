import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever

with open("config.yaml") as f:
    config = yaml.safe_load(f)

with open(config["eval"]["eval_set_path"]) as f:
    eval_examples = [json.loads(l) for l in f if l.strip()]

embedder = Embedder(model_name=config["embedding"]["model_name"])
retriever = HybridRetriever(embedder)
retriever.load(config["index"]["save_dir"])
reranker = CrossEncoderReranker(config["reranking"]["model_path"])

top_k = config["retrieval"]["top_k"]
candidate_k = config["reranking"]["candidate_k"]

for example in eval_examples:
    query = example["query"]
    relevant_ids = set(example["relevant_chunk_ids"])

    baseline = retriever.retrieve(query, top_k=top_k)
    baseline_hit = any(r.chunk.chunk_id in relevant_ids for r in baseline)

    wide = retriever.retrieve(query, top_k=candidate_k)
    reranked = reranker.rerank(query, wide, top_k=top_k)
    reranked_hit = any(r.chunk.chunk_id in relevant_ids for r in reranked)

    flag = "  <-- FLIPPED" if baseline_hit != reranked_hit else ""
    print(f"baseline={baseline_hit!s:5} reranked={reranked_hit!s:5} | {query}{flag}")