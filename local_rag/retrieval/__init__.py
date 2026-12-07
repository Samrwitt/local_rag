"""Hybrid retrieval: filename, FTS5, dense, metadata filters, RRF, rerank."""

from local_rag.retrieval.verified import retrieve_verified


def search(
    query: str,
    *,
    k: int = 5,
    kind: str | None = None,
    country: str | None = None,
    year: str | None = None,
    city: str | None = None,
    filters: dict | None = None,
) -> dict:
    """Public retrieval contract used by the query router / API."""
    filters = filters or {}
    return retrieve_verified(
        query,
        k=k,
        kind=kind or filters.get("kind"),
        country=country or filters.get("country"),
        year=year or filters.get("year"),
        city=city or filters.get("city"),
    )


__all__ = ["retrieve_verified", "search"]
