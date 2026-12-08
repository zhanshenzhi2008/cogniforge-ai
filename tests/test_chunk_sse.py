"""Chunk metrics + preview stream events."""
from services.rag.chunk_metrics import compute_chunk_metrics
from services.rag.document_processor import DocumentProcessor


def test_adjacent_overlap_metrics():
    texts = ["hello world", "world again", "unrelated"]
    m = compute_chunk_metrics(texts)
    assert m["total_chunks"] == 3
    assert m["overlapping_pairs"] >= 1


def test_preview_chunks_events_emits_chunks(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("alpha beta gamma delta epsilon zeta " * 20, encoding="utf-8")

    proc = DocumentProcessor.__new__(DocumentProcessor)
    proc.chunk_size = 40
    proc.chunk_overlap = 10
    # avoid real embedder/store init
    events = list(
        DocumentProcessor.preview_chunks_events(
            proc,
            file_path=str(p),
            chunk_size=40,
            chunk_overlap=10,
            max_chunks=5,
        )
    )
    kinds = [e[0] for e in events]
    assert "phase" in kinds
    assert "chunk" in kinds
    assert "metrics" in kinds
    assert any(e[0] == "phase" and e[1].get("phase") == "done" for e in events)
