"""Chunk-side quality metrics (no LangChain)."""
from __future__ import annotations

from typing import List, Sequence


def _adjacent_overlap_chars(a: str, b: str) -> int:
    """Longest suffix of a that is a prefix of b (character overlap)."""
    if not a or not b:
        return 0
    max_n = min(len(a), len(b))
    for n in range(max_n, 0, -1):
        if a[-n:] == b[:n]:
            return n
    return 0


def compute_chunk_metrics(texts: Sequence[str], min_overlap: int = 1) -> dict:
    """Adjacent-pair overlap stats for a full chunk list."""
    n = len(texts)
    if n == 0:
        return {
            "total_chunks": 0,
            "avg_chars": 0.0,
            "overlapping_pairs": 0,
            "overlap_ratio": 0.0,
        }
    lengths = [len(t) for t in texts]
    avg = sum(lengths) / n
    pairs = 0
    for i in range(n - 1):
        if _adjacent_overlap_chars(texts[i], texts[i + 1]) >= min_overlap:
            pairs += 1
    denom = max(n - 1, 1)
    return {
        "total_chunks": n,
        "avg_chars": round(avg, 2),
        "overlapping_pairs": pairs,
        "overlap_ratio": round(pairs / denom, 4),
    }
