"""Smoke tests for approved model stack (lazy load / unload / offline fallback)."""

from __future__ import annotations

import unittest
from pathlib import Path


class ModelStackTests(unittest.TestCase):
    def test_hardware_budget_and_registry(self):
        from local_rag.models.registry import available_models, hardware_budget, release_all, status

        budget = hardware_budget()
        self.assertIn("cpus", budget)
        self.assertTrue(budget.get("exclusive_load"))
        catalog = available_models()
        self.assertIn("docling", catalog)
        self.assertIn("qwen3_embedding", catalog)
        self.assertTrue(catalog["qwen3_vl"].get("deferred"))
        release_all()
        self.assertEqual(status()["loaded"], {})

    def test_minilm_offline_embedding_always_works(self):
        from local_rag.embedder import active_embedding_backend, embed_texts

        # Default path must not require Qwen.
        import os

        os.environ.pop("SHELF_USE_QWEN_EMBED", None)
        os.environ["SHELF_EMBED_BACKEND"] = "minilm"
        self.assertEqual(active_embedding_backend(), "minilm_onnx")
        vecs = embed_texts(["italy trip photos"])
        self.assertEqual(vecs.shape[0], 1)
        self.assertEqual(vecs.shape[1], 384)

    def test_docling_available_flag(self):
        from local_rag.models.docling_extract import docling_available

        # Package installed in this environment.
        self.assertTrue(docling_available())

    def test_ocr_backends_report(self):
        from local_rag.models.ocr_engine import paddle_available, rapid_available
        from local_rag.vision import _ocr_languages, _tessdata_dir

        self.assertTrue(paddle_available() or rapid_available())
        tess = _tessdata_dir()
        self.assertIsNotNone(tess)
        langs = _ocr_languages()
        self.assertIn("eng", langs)
        self.assertIn("amh", langs)

    def test_ollama_default_model(self):
        from local_rag.ollama import DEFAULT_MODEL

        from local_rag.local_ai import selected_model

        self.assertEqual(DEFAULT_MODEL, selected_model())
        self.assertEqual(DEFAULT_MODEL, "qwen3.5:0.8b")

    def test_fast_index_defaults_on_medium_ram(self):
        import os

        from local_rag.models.florence import florence_available
        from local_rag.ops.hardware import apply_env_defaults, detect_resources

        # Florence is opt-in (not default-on).
        os.environ.pop("SHELF_ENABLE_FLORENCE", None)
        self.assertFalse(florence_available())

        # Medium/low profiles apply fast-index env when unset.
        detect_resources.cache_clear()
        for key in (
            "SHELF_FAST_INDEX",
            "SHELF_ENABLE_PADDLEOCR",
            "SHELF_DOCLING_OCR",
            "SHELF_PROCESS_WORKERS",
        ):
            os.environ.pop(key, None)
        applied = apply_env_defaults()
        profile = applied["resources"]["profile"]
        if profile in {"low", "medium"}:
            self.assertEqual(os.environ.get("SHELF_FAST_INDEX"), "1")
            self.assertEqual(os.environ.get("SHELF_ENABLE_FLORENCE"), "0")
            self.assertEqual(os.environ.get("SHELF_ENABLE_PADDLEOCR"), "0")


if __name__ == "__main__":
    unittest.main()
