"""Optional LLM providers — never required for retrieval answers."""

from local_rag.llm.providers import complete, gemini_configured

__all__ = ["complete", "gemini_configured"]
