"""Per-kind processing pipelines → standardized FileRecord."""

from local_rag.processing.models import FileRecord
from local_rag.processing.pipeline import process

__all__ = ["FileRecord", "process"]
