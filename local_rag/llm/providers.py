"""Thin optional LLM facade over Gemini and OpenAI-compatible endpoints."""

from __future__ import annotations

import os

from local_rag.answer import call_llm, llm_request_body
from local_rag.gemini import call_gemini, gemini_configured


def complete(
    prompt: str,
    sources: list[dict] | None = None,
    *,
    provider: str = "auto",
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    """Optional polish only. Retrieval answers must not depend on this."""
    hits = sources or []
    mode = (provider or "auto").lower()
    if mode == "auto":
        mode = "gemini" if gemini_configured() else "none"
    if mode in {"gemini", "ai"}:
        return call_gemini(prompt, hits)
    if mode in {"llm", "openai"}:
        url = base_url or os.environ.get("SHELF_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        mdl = model or os.environ.get("SHELF_LLM_MODEL", "qwen3:4b-instruct")
        key = api_key if api_key is not None else os.environ.get("SHELF_LLM_API_KEY", "")
        body = llm_request_body(prompt, hits, mdl)
        return call_llm(url, mdl, key or "", body)
    return ""
