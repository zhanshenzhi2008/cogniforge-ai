"""document_ids allowlist for RAG search (metadata push-down)."""
from typing import Any, Dict, List, Optional

from services.rag.document_processor import DocumentProcessor
from services.rag.vector_store.base import SearchResult


class _FakeEmbedder:
    def embed(self, text: str):
        return [0.1, 0.2, 0.3]


class _FakeStore:
    def __init__(self):
        self.last_document_ids: Optional[List[str]] = None
        self.search_calls = 0

    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 5,
        filter_kwargs: Optional[Dict[str, Any]] = None,
        document_ids: Optional[List[str]] = None,
        include_vectors: bool = False,
    ):
        self.search_calls += 1
        self.last_document_ids = document_ids
        return [
            SearchResult(
                id="doc_ok_chunk_0",
                text="allowed",
                metadata={"document_id": "doc_ok"},
                score=0.9,
            )
        ]


def test_empty_document_ids_skips_vector_search():
    store = _FakeStore()
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = _FakeEmbedder()
    proc.vector_store = store

    out = proc.search("q", "kb1", top_k=3, document_ids=[])
    assert out == []
    assert store.search_calls == 0


def test_document_ids_passed_to_store():
    store = _FakeStore()
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = _FakeEmbedder()
    proc.vector_store = store

    out = proc.search("q", "kb1", top_k=3, document_ids=["doc_ok", "doc_other"])
    assert len(out) == 1
    assert out[0]["metadata"]["document_id"] == "doc_ok"
    assert store.last_document_ids == ["doc_ok", "doc_other"]
    assert store.search_calls == 1


def test_none_document_ids_means_no_filter():
    store = _FakeStore()
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = _FakeEmbedder()
    proc.vector_store = store

    proc.search("q", "kb1", top_k=3, document_ids=None)
    assert store.last_document_ids is None
