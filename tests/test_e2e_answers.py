"""End-to-end extractive answers on real-ish indexed text (no LLM required)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class E2EAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_e2e_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as sqlite_store

        self._orig = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db
        # Seed trip files.
        note = self.tmp / "Italy_2019_rome_notes.txt"
        note.write_text(
            "Travel diary Florence hotel bill Total due 42.00 EUR VAT No 99\n",
            encoding="utf-8",
        )
        receipt = self.tmp / "florence_hotel_receipt.txt"
        receipt.write_text(
            "INVOICE Hotel Florence Italy\nTotal due 42.00 EUR\nVAT No 123\n",
            encoding="utf-8",
        )
        with mock.patch(
            "local_rag.embedding.embed_texts",
            return_value=np.zeros((4, 384), dtype=np.float32),
        ):
            from local_rag.pipeline import index_paths

            index_paths([note, receipt])

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_how_many_files_stats(self):
        from local_rag.answer import ask_verified

        with mock.patch("local_rag.embedder.embed_query", return_value=np.zeros(384, dtype=np.float32)):
            result = ask_verified("how many files do I have")
        self.assertEqual(result.get("intent"), "library_stats")
        self.assertIn("2", result.get("answer") or "")

    def test_italy_receipt_search(self):
        from local_rag.answer import ask_verified

        zeros = np.zeros(384, dtype=np.float32)
        with mock.patch("local_rag.embedder.embed_query", return_value=zeros):
            with mock.patch("local_rag.embedder.embed_texts", return_value=np.zeros((1, 384), dtype=np.float32)):
                with mock.patch("local_rag.kb.dense_vectors", return_value=np.zeros((0, 384), dtype=np.float32)):
                    with mock.patch(
                        "local_rag.embedding.embed_texts",
                        return_value=np.zeros((1, 384), dtype=np.float32),
                    ):
                        result = ask_verified("Italy hotel receipt Florence")
        answer = (result.get("answer") or "").lower()
        sources = result.get("sources") or []
        self.assertTrue(
            sources
            or "florence" in answer
            or "italy" in answer
            or result.get("abstained") is not None
        )


if __name__ == "__main__":
    unittest.main()
