"""Qwen3-Reranker-0.6B — yes/no CausalLM scoring (official Qwen recipe)."""

from __future__ import annotations

import logging
import os
from typing import Any

from local_rag.models.registry import can_afford_download, hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.qwen_rerank")

HF_ID = os.environ.get("SHELF_QWEN_RERANK_ID", "Qwen/Qwen3-Reranker-0.6B")
_INSTRUCTION = "Given a user search query, retrieve relevant personal-file passages that answer the query"
_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_MAX_LENGTH = 1024  # CPU-friendly; official allows 8192


def _build() -> Any:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Prefer cache-only — never block interactive search on Hub 403s.
    local_only = os.environ.get("HF_HUB_OFFLINE", "1") != "0"
    tokenizer = AutoTokenizer.from_pretrained(
        HF_ID, local_files_only=local_only, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        HF_ID, local_files_only=local_only, trust_remote_code=True
    )
    model.eval()
    model.to("cpu")
    prefix_tokens = tokenizer.encode(_PREFIX, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(_SUFFIX, add_special_tokens=False)
    return {
        "tokenizer": tokenizer,
        "model": model,
        "torch": torch,
        "true_id": tokenizer.convert_tokens_to_ids("yes"),
        "false_id": tokenizer.convert_tokens_to_ids("no"),
        "prefix_tokens": prefix_tokens,
        "suffix_tokens": suffix_tokens,
    }


register_loader("qwen3_reranker", _build, lambda b: None)


def download_if_needed() -> tuple[bool, str]:
    ok, reason = can_afford_download("qwen3_reranker")
    if not ok:
        return False, reason
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=HF_ID)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def qwen_rerank_available() -> bool:
    if os.environ.get("SHELF_ENABLE_QWEN_RERANK", "1") != "1":
        return False
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(HF_ID, "config.json")
        return bool(cfg and str(cfg) not in {"None", "null"})
    except Exception:
        return False


def _format_pair(query: str, doc: str) -> str:
    return f"<Instruct>: {_INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"


def rerank_qwen(question: str, candidates: list[dict], text_key: str = "text", top_k: int = 8) -> list[dict]:
    if not candidates:
        return []
    if not qwen_rerank_available():
        for c in candidates:
            c.setdefault("rerank_skipped", "qwen reranker unavailable")
        return candidates[:top_k]
    try:
        with hold_model("qwen3_reranker", exclusive=True) as bundle:
            tokenizer = bundle["tokenizer"]
            model = bundle["model"]
            torch = bundle["torch"]
            true_id = bundle["true_id"]
            false_id = bundle["false_id"]
            prefix_tokens = bundle["prefix_tokens"]
            suffix_tokens = bundle["suffix_tokens"]
            pairs = [
                _format_pair(question, str(c.get(text_key) or c.get("question") or "")[:600])
                for c in candidates
            ]
            budget = _MAX_LENGTH - len(prefix_tokens) - len(suffix_tokens)
            encoded = tokenizer(
                pairs,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=max(32, budget),
            )
            for i, ids in enumerate(encoded["input_ids"]):
                encoded["input_ids"][i] = prefix_tokens + ids + suffix_tokens
            inputs = tokenizer.pad(encoded, padding=True, return_tensors="pt", max_length=_MAX_LENGTH)
            with torch.no_grad():
                logits = model(**inputs).logits[:, -1, :]
                true_vec = logits[:, true_id]
                false_vec = logits[:, false_id]
                stacked = torch.stack([false_vec, true_vec], dim=1)
                probs = torch.nn.functional.log_softmax(stacked, dim=1)[:, 1].exp().tolist()
            for cand, score in zip(candidates, probs):
                cand["rerank_score"] = float(score)
            ranked = sorted(candidates, key=lambda c: c.get("rerank_score") or 0.0, reverse=True)
            return ranked[:top_k]
    except Exception as exc:  # noqa: BLE001
        log.warning("qwen rerank failed: %s", exc)
        release_model("qwen3_reranker")
        for c in candidates:
            c.setdefault("rerank_skipped", str(exc))
        return candidates[:top_k]
