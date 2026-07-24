import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

print("Loading Embedder...")
from src.retrieval.embeddings import Embedder
embedder = Embedder(model_name=config["embedding"]["model_name"])
print(f"  Embedder device: {embedder._model.device}")

print("Loading Reranker...")
from src.reranking.reranker import CrossEncoderReranker
reranker = CrossEncoderReranker(config["reranking"]["model_path"])
print(f"  Reranker device: {reranker.model.model.device}")

print("Loading FaithfulnessScorer...")
from src.eval.faithfulness import FaithfulnessScorer
scorer = FaithfulnessScorer(
    nli_model_name=config["faithfulness"]["nli_model_name"],
    unsupported_threshold=config["faithfulness"]["unsupported_threshold"],
)
print(f"  FaithfulnessScorer device: {scorer.model.model.device}")

print("Loading Generator...")
from src.generation.generator import Generator
generator = Generator(
    model_name=config["generation"]["model_name"],
    max_new_tokens=config["generation"]["max_new_tokens"],
    temperature=config["generation"]["temperature"],
    load_in_4bit=config["generation"]["load_in_4bit"],
)
print(f"  Generator device: {generator.model.device}")

import torch
print(f"\nGPU memory allocated after loading all 4 models: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"GPU memory reserved after loading all 4 models: {torch.cuda.memory_reserved() / 1e9:.2f} GB")