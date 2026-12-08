"""Shared settings that must not import torch."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _resolve_roots() -> tuple[Path, Path]:
    """Return (writable app root, read-only bundle root).

    Dev/source: both are the project root.
    PyInstaller onedir: app root is next to the executable (writable data/);
    bundle root is sys._MEIPASS (static/, models/).
    """
    if getattr(sys, "frozen", False):
        app = Path(sys.executable).resolve().parent
        bundle = Path(getattr(sys, "_MEIPASS", app))
        return app, bundle
    root = Path(__file__).resolve().parents[1]
    return root, root


ROOT, BUNDLE_ROOT = _resolve_roots()
DATA_DIR = ROOT / "data"
STATIC_DIR = BUNDLE_ROOT / "static"
if not STATIC_DIR.is_dir():
    STATIC_DIR = ROOT / "static"
MODELS_DIR = BUNDLE_ROOT / "models"
if not MODELS_DIR.is_dir():
    MODELS_DIR = ROOT / "models"

def _data_file(*parts: str) -> Path:
    """Prefer writable data/, fall back to bundled read-only copy (PyInstaller)."""
    local = DATA_DIR.joinpath(*parts)
    if local.is_file() or local.is_dir():
        return local
    bundled = BUNDLE_ROOT.joinpath("data", *parts)
    return bundled if (bundled.is_file() or bundled.is_dir()) else local


KB_PATH = _data_file("kb", "curated_qa.json")
EVAL_PATH = _data_file("eval", "sample_questions.json")
SYNONYM_PATH = _data_file("kb", "synonyms.json")

# Optional Gemini (loaded from process env / .env by envload, or user_settings)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

_DEFAULT_HF_ID = "sentence-transformers/all-MiniLM-L6-v2"
BUNDLED_MINILM = MODELS_DIR / "all-MiniLM-L6-v2"


def resolve_embed_model() -> str:
    """Prefer LOCAL_RAG_EMBED_MODEL, then bundled MiniLM folder, then HF id."""
    env = (os.environ.get("LOCAL_RAG_EMBED_MODEL") or "").strip()
    if env:
        return env
    if (BUNDLED_MINILM / "config.json").is_file():
        return str(BUNDLED_MINILM)
    return _DEFAULT_HF_ID


ACTIVE_MODEL_ID = resolve_embed_model()
MODEL_ID = ACTIVE_MODEL_ID

# Recommended baseline for Amharic/English once reindexed.
MULTILINGUAL_BASELINE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Candidate encoders to benchmark (download only when explicitly requested).
EMBEDDING_CANDIDATES = {
    "minilm_en": {
        "id": "sentence-transformers/all-MiniLM-L6-v2",
        "purpose": "Current index / English baseline",
        "dim": 384,
    },
    "minilm_multilingual": {
        "id": MULTILINGUAL_BASELINE,
        "purpose": "Multilingual baseline for Am/En",
        "dim": 384,
    },
    "bge_m3": {
        "id": "BAAI/bge-m3",
        "purpose": "Multilingual retrieval (dense)",
        "dim": 1024,
    },
    "e5_multilingual": {
        "id": "intfloat/multilingual-e5-base",
        "purpose": "Query-to-passage retrieval",
        "dim": 768,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
    "roberta_amharic": {
        "id": "rasyosef/roberta-base-amharic",
        "purpose": "Amharic-oriented encoder (experimental pooling)",
        "dim": 768,
        "experimental": True,
    },
}

RERANKER_CANDIDATES = {
    "bge_reranker_v2_m3": "BAAI/bge-reranker-v2-m3",
    "gte_multilingual": "Alibaba-NLP/gte-multilingual-reranker-base",
}

RETRIEVE_CANDIDATES = 30
RERANK_TOP_K = 8
RRF_K = 60
MIN_CONFIDENCE = 0.42
ENABLE_RERANKER = os.environ.get("LOCAL_RAG_ENABLE_RERANKER", "0") == "1"
RERANKER_ID = os.environ.get(
    "LOCAL_RAG_RERANKER",
    RERANKER_CANDIDATES["bge_reranker_v2_m3"],
)

ACCEPTANCE_TARGETS = {
    "recall_at_5": 0.95,
    "top1_accuracy": 0.90,
    "intent_accuracy": 0.90,
    "ood_detection": 0.95,
    "source_traceability": 1.0,
}
