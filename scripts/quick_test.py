"""Quick manual sanity check: run several queries and print what got retrieved."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from src.retrieval.embeddings import Embedder
from src.retrieval.hybrid_retriever import HybridRetriever

with open("config.yaml") as f:
    config = yaml.safe_load(f)

embedder = Embedder(model_name=config["embedding"]["model_name"])
retriever = HybridRetriever(embedder)
retriever.load(config["index"]["save_dir"])

queries = [
    "What is long-term memory in LangChain?",
    "How do I set up human-in-the-loop approval for an agent?",
    "What are guardrails and why would I use them?",
    "What tools can an agent use?",
    "What is the Model Context Protocol (MCP)?",
    "What causes a MODEL_RATE_LIMIT error and how do I fix it?",
    "How does LangChain handle streaming responses?",
    "What's the difference between short-term and long-term memory?",
]

for query in queries:
    print("=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)
    results = retriever.retrieve(query, top_k=3)
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] score={r.score:.4f} chunk_id={r.chunk.chunk_id}")
        print(r.chunk.text[:250])
    print()