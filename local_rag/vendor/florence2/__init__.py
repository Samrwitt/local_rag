"""Vendored Florence-2 remote code, patched for transformers 5.x + CPU Shelf."""

from local_rag.vendor.florence2.configuration_florence2 import Florence2Config
from local_rag.vendor.florence2.modeling_florence2 import Florence2ForConditionalGeneration
from local_rag.vendor.florence2.processing_florence2 import Florence2Processor

__all__ = [
    "Florence2Config",
    "Florence2ForConditionalGeneration",
    "Florence2Processor",
]
