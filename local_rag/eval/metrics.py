"""Lightweight retrieval metrics for labeled eval sets."""

from __future__ import annotations


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit = relevant.intersection(ranked[:k])
    return len(hit) / len(relevant)


def precision_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    top = ranked[:k]
    if not top:
        return 0.0
    return len(relevant.intersection(top)) / len(top)


def mrr(relevant: set[str], ranked: list[str]) -> float:
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    import math

    def dcg(ids: list[str]) -> float:
        score = 0.0
        for i, doc in enumerate(ids[:k], start=1):
            rel = 1.0 if doc in relevant else 0.0
            score += rel / math.log2(i + 1)
        return score

    ideal = dcg(sorted(relevant)[:k] if relevant else [])
    if ideal <= 0:
        return 0.0
    return dcg(ranked) / ideal
