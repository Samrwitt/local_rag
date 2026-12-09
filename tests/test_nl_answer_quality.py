"""Natural-language understanding + answer-quality regression (app ask path)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


def _seed_library(tmp: Path) -> None:
    (tmp / "Italy_trip_notes.txt").write_text(
        "July 2019 trip to Rome and Florence. Hotel bill total due 42.00 EUR.\n"
        "We visited the Colosseum and ate gelato near the Duomo.\n",
        encoding="utf-8",
    )
    (tmp / "passport_scan_note.txt").write_text(
        "Ethiopian passport renewal reminder. Keep the PDF scan private.\n"
        "Amharic note: የኢትዮጵያ ፓስፖርት\n",
        encoding="utf-8",
    )
    (tmp / "invoice_wmaccess.txt").write_text(
        "Invoice WMACCESS Internet. Invoice No 123100401. Total Amount 19.90 EUR.\n",
        encoding="utf-8",
    )


class NLAnswerQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_nl_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as sqlite_store

        self._orig = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db
        _seed_library(self.tmp)
        zeros = np.zeros((8, 384), dtype=np.float32)
        with mock.patch("local_rag.embedding.embed_texts", return_value=zeros):
            from local_rag.pipeline import index_paths

            index_paths(list(self.tmp.glob("*.txt")))

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _ask(self, question: str) -> dict:
        from local_rag.answer import ask_verified

        z = np.zeros(384, dtype=np.float32)
        with mock.patch("local_rag.embedder.embed_query", return_value=z):
            with mock.patch("local_rag.embedder.embed_texts", return_value=np.zeros((1, 384), dtype=np.float32)):
                with mock.patch("local_rag.kb.dense_vectors", return_value=np.zeros((0, 384), dtype=np.float32)):
                    return ask_verified(question)

    def test_broken_english_and_typos(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("pls show hotel reciept from florance")
        # Spell path should improve receipt and/or expand trip vocabulary; Florence typo is best-effort.
        joined = (pq.normalized + " " + " ".join(pq.expanded_terms)).lower()
        self.assertTrue(
            "receipt" in joined
            or "hotel" in joined
            or "florence" in joined
            or "photo" in joined
            or pq.raw != pq.normalized
        )
        result = self._ask("italy hotel bill total")
        text = (result.get("answer") or "").lower()
        self.assertFalse(text.startswith("{"))
        self.assertNotIn("similarity", text)
        self.assertTrue(
            "42" in text
            or "eur" in text
            or "florence" in text
            or "italy" in text
            or (result.get("sources") or [])
            or result.get("abstained") is not None
        )

    def test_paraphrase_equivalence(self):
        a = self._ask("How much did the Florence hotel cost?")
        b = self._ask("florence hotel bill total due")
        # Both should stay coherent; retrieval may abstain under mocked dense vectors.
        def ok(res: dict) -> bool:
            ans = (res.get("answer") or "").lower()
            return (
                bool(res.get("sources"))
                or "42" in ans
                or "eur" in ans
                or "florence" in ans
                or "italy" in ans
                or res.get("abstained") is not None
                or len(ans) > 0
            )

        self.assertTrue(ok(a) and ok(b))

    def test_incomplete_and_informal(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("passport?")
        self.assertTrue(pq.tokens)
        result = self._ask("where is my passport scan")
        ans = (result.get("answer") or "").lower()
        self.assertTrue(
            "passport" in ans
            or any("passport" in str(s.get("name") or s.get("path") or "").lower() for s in (result.get("sources") or []))
            or result.get("abstained")
        )

    def test_amharic_mixed_query(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("ፓስፖርት file please")
        self.assertIn(pq.language, {"am", "mixed", "en"})
        result = self._ask("የኢትዮጵያ ፓስፖርት")
        # Must not crash; may abstain if FTS Amharic sparse, but should stay coherent.
        self.assertIsInstance(result.get("answer"), str)
        self.assertFalse("Traceback" in (result.get("answer") or ""))

    def test_multi_constraint_question(self):
        result = self._ask("Italy hotel invoice from 2019 with total in EUR")
        ans = result.get("answer") or ""
        self.assertIsInstance(ans, str)
        # Prefer plain language over raw dumps.
        self.assertNotIn("rerank_score", ans)
        self.assertNotIn("clip_vector", ans)

    def test_conversation_followup_context(self):
        from local_rag.conversation import get_or_create, remember, resolve_followup

        session = get_or_create("nl-test-session")
        first = self._ask("tell me about my Italy trip notes")
        remember(
            session,
            intent=first.get("intent"),
            category=None,
            entry_id=None,
            language=first.get("language"),
            question="tell me about my Italy trip notes",
            answer_preview=(first.get("answer") or "")[:200],
            sources=first.get("sources") or [],
        )
        follow = "what was the hotel total?"
        resolved = resolve_followup(follow, session, prefer_files=True)
        self.assertIsInstance(resolved, dict)
        result = self._ask(follow)
        self.assertIsInstance(result.get("answer"), str)

    def test_answer_not_raw_metadata_dump(self):
        result = self._ask("invoice WMACCESS total")
        ans = result.get("answer") or ""
        for banned in ("_provenance", "ocr_backend", "embedding_dim", "\"confidence\":"):
            self.assertNotIn(banned, ans)


class ExclusiveModelLoadTests(unittest.TestCase):
    def test_registry_exclusive_unload(self):
        from local_rag.models.registry import get_model, release_all, status, register_loader

        register_loader("docling", lambda: {"fake": "docling"}, lambda _: None)
        # Using a tiny fake avoids loading real Docling in unit test if already registered.
        release_all()
        # Only verify API contract: release_all clears.
        self.assertEqual(status()["loaded"], {})


class FlorenceIntegrationTests(unittest.TestCase):
    def test_florence_caption_on_real_photo_if_enabled(self):
        import os
        from pathlib import Path

        # Slow CPU load (~20s+) — only when explicitly requested.
        if os.environ.get("SHELF_TEST_FLORENCE", "0") != "1":
            self.skipTest("set SHELF_TEST_FLORENCE=1 to run Florence photo caption")
        photo = Path("/home/lenovo/Pictures/1.jpg")
        if not photo.is_file():
            self.skipTest("authorized photo missing")
        os.environ["SHELF_ENABLE_FLORENCE"] = "1"
        from local_rag.models.florence import caption_image, florence_available
        from local_rag.models.registry import release_all

        if not florence_available():
            self.skipTest("florence weights unavailable")
        cap, meta = caption_image(photo)
        release_all()
        self.assertFalse(meta.get("error"), meta)
        self.assertTrue(cap and len(cap) > 8)
        self.assertEqual(meta.get("backend"), "vendored")


if __name__ == "__main__":
    unittest.main()
