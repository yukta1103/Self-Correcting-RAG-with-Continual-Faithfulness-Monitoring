# scripts/inspect_chunks.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.loader import load_corpus
from src.ingestion.chunker import chunk_corpus
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

docs = load_corpus(config["corpus"]["dir"])
chunks = chunk_corpus(docs, config["corpus"]["chunk_size"], config["corpus"]["chunk_overlap"])

target_doc_id = sys.argv[1] if len(sys.argv) > 1 else None
for c in chunks:
    if target_doc_id is None or c.doc_id == target_doc_id:
        print(f"\n{c.chunk_id}")
        print(c.text[:200])