"""Embedding facades (MiniLM text + optional CLIP)."""

from local_rag.embedding.service import embed, embed_query, embed_texts

__all__ = ["embed", "embed_query", "embed_texts"]
