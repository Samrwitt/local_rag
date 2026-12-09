"""Lazy, exclusive model loading — at most one heavy AI model resident."""

from local_rag.models.registry import (
    ModelHandle,
    available_models,
    get_model,
    hardware_budget,
    release_all,
    release_model,
    status as model_status,
)

# Side-effect imports register loaders.
from local_rag.models import docling_extract as _docling  # noqa: F401
from local_rag.models import ocr_engine as _ocr  # noqa: F401
from local_rag.models import qwen_embed as _qwen_embed  # noqa: F401
from local_rag.models import qwen_rerank as _qwen_rerank  # noqa: F401
from local_rag.models import florence as _florence  # noqa: F401
from local_rag.models import siglip as _siglip  # noqa: F401
from local_rag.models import geoclip_model as _geoclip  # noqa: F401

__all__ = [
    "ModelHandle",
    "available_models",
    "get_model",
    "hardware_budget",
    "release_all",
    "release_model",
    "model_status",
]
