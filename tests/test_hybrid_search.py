"""Hybrid / keyword search fusion (fake store)."""
from typing import Any, Dict, List, Optional

from services.rag.document_processor import DocumentProcessor
from services.rag.vector_store.base import SearchResult


class _Store:
    def search(self, collection_name, query_vector, top_k=5, filter_kwargs=None,
               document_ids=None, include_vectors=False):
        return [
            SearchResult(id="s1", text="semantic only", score=0.9, metadata={"document_id": "d1"}),
            SearchResult(id="both", text="overlap hit", score=0.8, metadata={"document_id": "d2"}),
        ]

    def keyword_search(self, collection_name, query, top_k=5, document_ids=None):
        return [
            SearchResult(id="k1", text="keyword only", score=1.0, metadata={"document_id": "d3"}),
            SearchResult(id="both", text="overlap hit", score=0.7, metadata={"document_id": "d2"}),
        ]


class _Emb:
    def embed(self, text):
        return [0.1, 0.2]


def test_hybrid_fuses_ids():
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = _Emb()
    proc.vector_store = _Store()
    out = proc.search("q", "kb", top_k=5, search_mode="hybrid", hybrid_semantic_weight=0.5, min_score=0)
    ids = {r["chunk_id"] for r in out}
    assert "s1" in ids and "k1" in ids and "both" in ids


def test_keyword_only():
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = _Emb()
    proc.vector_store = _Store()
    out = proc.search("q", "kb", top_k=5, search_mode="keyword", min_score=0)
    assert all(r["chunk_id"] in ("k1", "both") for r in out)
