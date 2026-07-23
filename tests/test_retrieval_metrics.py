from src.eval.retrieval_metrics import evaluate_retrieval, precision_at_k, recall_at_k, reciprocal_rank
from src.ingestion.chunker import Chunk
from src.retrieval.hybrid_retriever import RetrievalResult


def _make_result(chunk_id: str) -> RetrievalResult:
    chunk = Chunk(chunk_id=chunk_id, doc_id=chunk_id.split("::")[0], text="dummy")
    return RetrievalResult(chunk=chunk, score=1.0)


def test_precision_and_recall_at_k():
    retrieved = [_make_result(f"doc1::chunk{i}") for i in range(5)]
    relevant = {"doc1::chunk0", "doc1::chunk2", "doc1::chunk9"}  # chunk9 not retrieved

    assert precision_at_k(retrieved, relevant, k=5) == 2 / 5
    assert recall_at_k(retrieved, relevant, k=5) == 2 / 3


def test_reciprocal_rank():
    retrieved = [_make_result(f"doc1::chunk{i}") for i in range(5)]
    relevant = {"doc1::chunk2"}
    assert reciprocal_rank(retrieved, relevant) == 1 / 3


def test_reciprocal_rank_no_hit():
    retrieved = [_make_result(f"doc1::chunk{i}") for i in range(3)]
    relevant = {"doc1::chunk99"}
    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_evaluate_retrieval_aggregates_across_queries():
    all_retrieved = [
        [_make_result("doc1::chunk0"), _make_result("doc1::chunk1")],
        [_make_result("doc2::chunk0"), _make_result("doc2::chunk1")],
    ]
    all_relevant = [{"doc1::chunk0"}, {"doc2::chunk5"}]  # second query: no hit

    metrics = evaluate_retrieval(all_retrieved, all_relevant, k=2)

    assert metrics["n_queries"] == 2
    assert metrics["precision_at_k"] == (0.5 + 0.0) / 2
    assert metrics["mrr"] == (1.0 + 0.0) / 2
