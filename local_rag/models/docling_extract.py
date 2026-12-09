"""Docling-backed document extraction with lazy exclusive loading.

Falls back gracefully when Docling is not installed or conversion fails.
Original files are never modified. Output is plain text + structure hints
for Shelf's existing Extracted / chunking pipeline.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from local_rag.models.registry import can_afford_download, hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.docling")

DOCLING_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".md", ".markdown", ".csv", ".txt"}


def _build_converter() -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # CPU laptop: disable heavy vision enrichment by default; OCR only when needed.
    pdf_opts = PdfPipelineOptions()
    pdf_opts.do_ocr = os.environ.get("SHELF_DOCLING_OCR", "1") == "1"
    pdf_opts.do_table_structure = True
    # Keep memory bounded.
    try:
        pdf_opts.images_scale = 1.0
        pdf_opts.generate_page_images = False
        pdf_opts.generate_picture_images = False
    except Exception:
        pass

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
        }
    )


def _unload_converter(instance: Any) -> None:
    del instance


register_loader("docling", _build_converter, _unload_converter)


def docling_available() -> bool:
    if os.environ.get("SHELF_ENABLE_DOCLING", "1") != "1":
        return False
    try:
        import docling  # noqa: F401
    except ImportError:
        return False
    return True


def extract_with_docling(path: Path) -> tuple[str, dict[str, Any], list[str]] | None:
    """Return (text, enrichment, warnings) or None to signal caller fallback."""
    if not docling_available():
        return None
    if path.suffix.lower() not in DOCLING_EXTS:
        return None

    ok, reason = can_afford_download("docling")
    # can_afford gates disk for *download*; already-installed packages still run.
    if not ok and "deferred" in reason:
        return None

    warnings: list[str] = []
    enrichment: dict[str, Any] = {
        "extractor": "docling",
        "extractor_version": _docling_version(),
    }
    try:
        with hold_model("docling", exclusive=True) as converter:
            result = converter.convert(str(path))
            document = result.document
            # Markdown preserves headings/tables better for chunking/provenance.
            text = document.export_to_markdown()
            if not text or not text.strip():
                text = document.export_to_text()
            pages = getattr(document, "num_pages", None) or getattr(document, "page_count", None)
            if callable(pages):
                try:
                    pages = pages()
                except Exception:
                    pages = None
            enrichment["pages"] = pages
            enrichment["extraction_quality"] = "ok" if (text and text.strip()) else "empty"
            # Lightweight structure census for structured reasoning.
            try:
                tables = list(getattr(document, "tables", []) or [])
                enrichment["table_count"] = len(tables)
            except Exception:
                pass
            if not text or not str(text).strip():
                warnings.append("docling produced empty text")
                return None
            return str(text), enrichment, warnings
    except Exception as exc:  # noqa: BLE001 — always fall back
        log.warning("docling failed on %s: %s", path, exc)
        release_model("docling")
        warnings.append(f"docling failed: {exc}")
        return None


def _docling_version() -> str:
    try:
        import docling

        return str(getattr(docling, "__version__", "unknown"))
    except Exception:
        return "unknown"
