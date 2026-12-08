"""Maximal Marginal Relevance — pure Python, no LangChain."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, TypeVar

T = TypeVar("T")


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def clamp_lambda(lambda_mult: float) -> float:
    if lambda_mult < 0.0:
        return 0.0
    if lambda_mult > 1.0:
        return 1.0
    return float(lambda_mult)


def mmr_fetch_k(top_k: int) -> int:
    """Candidate pool size before MMR selection."""
    k = max(1, int(top_k))
    return min(max(k * 4, k + 10), 50)


def mmr_select(
    query_vector: Sequence[float],
    items: Sequence[T],
    vectors: Sequence[Sequence[float]],
    top_k: int,
    lambda_mult: float = 0.5,
    relevance_scores: Optional[Sequence[float]] = None,
) -> List[T]:
    """Greedy MMR: λ·sim(q,d) − (1−λ)·max sim(d, selected).

    relevance_scores: optional precomputed sim(q,d); if None, compute cosine.
    """
    n = len(items)
    if n == 0 or top_k <= 0:
        return []
    if len(vectors) != n:
        raise ValueError("items and vectors length mismatch")
    if relevance_scores is not None and len(relevance_scores) != n:
        raise ValueError("relevance_scores length mismatch")

    lam = clamp_lambda(lambda_mult)
    if top_k >= n:
        return list(items)

    rel: List[float]
    if relevance_scores is None:
        rel = [cosine_similarity(query_vector, v) for v in vectors]
    else:
        rel = [float(s) for s in relevance_scores]

    selected: List[int] = []
    remaining = set(range(n))

    while remaining and len(selected) < top_k:
        best_i = None
        best_score = float("-inf")
        for i in remaining:
            diversity_pen = 0.0
            if selected:
                diversity_pen = max(
                    cosine_similarity(vectors[i], vectors[j]) for j in selected
                )
            score = lam * rel[i] - (1.0 - lam) * diversity_pen
            if score > best_score:
                best_score = score
                best_i = i
        if best_i is None:
            break
        selected.append(best_i)
        remaining.remove(best_i)

    return [items[i] for i in selected]
