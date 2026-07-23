from src.ingestion.chunker import chunk_document
from src.ingestion.loader import Document


def test_chunk_document_basic_overlap():
    text = " ".join(f"word{i}" for i in range(1000))
    doc = Document(doc_id="doc1", text=text)

    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(c.doc_id == "doc1" for c in chunks)
    assert chunks[0].chunk_id == "doc1::chunk0"

    # Verify overlap: last 20 tokens of chunk0 should appear at the start of chunk1
    chunk0_tokens = chunks[0].text.split()
    chunk1_tokens = chunks[1].text.split()
    assert chunk0_tokens[-20:] == chunk1_tokens[:20]


def test_chunk_document_empty_text():
    doc = Document(doc_id="empty", text="")
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    assert chunks == []


def test_chunk_document_shorter_than_chunk_size():
    doc = Document(doc_id="short", text="just a few words here")
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].text == "just a few words here"


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    import pytest

    doc = Document(doc_id="doc1", text="a b c d e f g")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=10, chunk_overlap=10)
