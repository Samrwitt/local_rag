"""Phase 05 search / FTS / RRF smoke tests."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class SearchRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_search_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as sqlite_store

        self._orig = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fts_phrase_and_email(self):
        from local_rag import store
        from local_rag.store.sqlite_store import _fts_query

        q = _fts_query('find "exact phrase" and desk@hotel.it please')
        self.assertIn('"exact phrase"', q)
        self.assertIn('"desk@hotel.it"', q)

        note = self.tmp / "memo.txt"
        note.write_text("Travel memo with exact phrase inside and desk@hotel.it contact\n", encoding="utf-8")
        with mock.patch(
            "local_rag.embedding.embed_texts",
            return_value=np.zeros((2, 384), dtype=np.float32),
        ):
            from local_rag.pipeline import index_paths

            index_paths([note])
        hits = store.fts_search('"exact phrase"', k=5)
        self.assertTrue(any("memo" in (h.get("name") or "").lower() for h in hits))
        hits2 = store.fts_search("desk@hotel.it", k=5)
        self.assertTrue(any("memo" in (h.get("name") or "").lower() for h in hits2))

    def test_rrf_fusion_order(self):
        from local_rag.hybrid import reciprocal_rank_fusion

        a = [("doc1", 1.0), ("doc2", 0.5), ("doc3", 0.1)]
        b = [("doc3", 1.0), ("doc1", 0.4)]
        fused = reciprocal_rank_fusion([a, b], k=60)
        ids = [doc for doc, _ in fused]
        self.assertEqual(ids[0], "doc1")
        self.assertIn("doc3", ids)

    def test_metadata_filter_browse(self):
        from local_rag import library, store

        path = self.tmp / "Italy_2019_rome_notes.txt"
        path.write_text("Rome trip notes\n", encoding="utf-8")
        store.register_stub(
            {
                "path": str(path),
                "name": path.name,
                "kind": "text",
                "status": "active",
                "country": "Italy",
                "captured_at": "2019-07-01T00:00:00",
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
                "category": "document",
            }
        )
        cards = library.filter_library(country="Italy", year="2019")
        self.assertTrue(any(c.get("country") == "Italy" for c in cards))


if __name__ == "__main__":
    unittest.main()
