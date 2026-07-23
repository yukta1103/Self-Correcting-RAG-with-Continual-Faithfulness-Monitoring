import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

print("Step A: loading Embedder...")
from src.retrieval.embeddings import Embedder
embedder = Embedder(model_name=config["embedding"]["model_name"])
print("Step A done.")

print("Step B: loading HybridRetriever index...")
from src.retrieval.hybrid_retriever import HybridRetriever
retriever = HybridRetriever(embedder)
retriever.load(config["index"]["save_dir"])
print("Step B done.")

print("Step C: running a test retrieval...")
results = retriever.retrieve("What is long-term memory?", top_k=3)
print(f"Step C done, got {len(results)} results.")

print("Step D: loading Generator (Qwen 4-bit)...")
from src.generation.generator import Generator
generator = Generator(
    model_name=config["generation"]["model_name"],
    max_new_tokens=config["generation"]["max_new_tokens"],
    temperature=config["generation"]["temperature"],
    load_in_4bit=config["generation"]["load_in_4bit"],
)
print("Step D done.")

print("Step E: generating an answer...")
answer = generator.generate("What is long-term memory?", results)
print(f"Step E done. Answer: {answer[:200]}")

print("Step F: loading FaithfulnessScorer (NLI model)...")
from src.eval.faithfulness import FaithfulnessScorer
scorer = FaithfulnessScorer(
    nli_model_name=config["faithfulness"]["nli_model_name"],
    unsupported_threshold=config["faithfulness"]["unsupported_threshold"],
)
print("Step F done.")

print("Step G: scoring faithfulness...")
result = scorer.score(answer, results)
print(f"Step G done. Score: {result.score}")

print("ALL STEPS COMPLETED SUCCESSFULLY")