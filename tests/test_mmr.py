"""Unit tests for self-hosted MMR (no LangChain)."""
from services.rag.mmr import cosine_similarity, mmr_fetch_k, mmr_select
from services.rag.document_processor import DocumentProcessor
from services.rag.vector_store.base import SearchResult


def test_cosine_identical():
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9


def test_mmr_fetch_k_bounds():
    assert mmr_fetch_k(5) == 20
    assert mmr_fetch_k(1) == 11
    assert mmr_fetch_k(20) == 50


def test_mmr_prefers_diversity_when_lambda_low():
    # q ~ a; b near a; c orthogonal but lower relevance
    q = [1.0, 0.0]
    a = [1.0, 0.0]
    b = [0.99, 0.01]
    c = [0.0, 1.0]
    items = ["a", "b", "c"]
    vectors = [a, b, c]
    scores = [0.99, 0.98, 0.55]

    # High lambda → relevance: a then b
    by_rel = mmr_select(q, items, vectors, top_k=2, lambda_mult=1.0, relevance_scores=scores)
    assert by_rel == ["a", "b"]

    # Low lambda → diversity: a then c (b too similar to a)
    by_div = mmr_select(q, items, vectors, top_k=2, lambda_mult=0.0, relevance_scores=scores)
    assert by_div[0] == "a"
    assert by_div[1] == "c"


def test_processor_mmr_uses_larger_fetch():
    class Store:
        def __init__(self):
            self.last_top_k = None
            self.last_include = None

        def search(self, collection_name, query_vector, top_k=5, filter_kwargs=None,
                   document_ids=None, include_vectors=False):
            self.last_top_k = top_k
            self.last_include = include_vectors
            return [
                SearchResult(id="1", text="a", score=0.9, metadata={}, vector=[1.0, 0.0]),
                SearchResult(id="2", text="b", score=0.89, metadata={}, vector=[0.99, 0.01]),
                SearchResult(id="3", text="c", score=0.5, metadata={}, vector=[0.0, 1.0]),
            ]

    class Emb:
        def embed(self, text):
            return [1.0, 0.0]

    store = Store()
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = Emb()
    proc.vector_store = store

    out = proc.search("q", "kb", top_k=2, use_mmr=True, mmr_lambda=0.0)
    assert store.last_top_k == mmr_fetch_k(2)
    assert store.last_include is True
    assert [r["chunk_id"] for r in out] == ["1", "3"]


def test_processor_without_mmr_keeps_top_k():
    class Store:
        def __init__(self):
            self.last_top_k = None

        def search(self, collection_name, query_vector, top_k=5, filter_kwargs=None,
                   document_ids=None, include_vectors=False):
            self.last_top_k = top_k
            return [
                SearchResult(id="1", text="a", score=0.9, metadata={}),
                SearchResult(id="2", text="b", score=0.8, metadata={}),
            ]

    class Emb:
        def embed(self, text):
            return [0.1]

    store = Store()
    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.embedder = Emb()
    proc.vector_store = store

    out = proc.search("q", "kb", top_k=2, use_mmr=False)
    assert store.last_top_k == 2
    assert len(out) == 2
