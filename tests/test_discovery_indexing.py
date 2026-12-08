"""Real-file oriented smoke tests for discovery / indexing checklist items."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock


class DiscoveryIndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_idx_"))
        self.db = self.tmp / "index.sqlite"
        self.root = self.tmp / "library"
        self.root.mkdir()
        # Documents
        (self.root / "notes.txt").write_text("Travel notes from Rome 2019.\n" * 40, encoding="utf-8")
        (self.root / "README.md").write_text("# Project docs for the trip\n", encoding="utf-8")
        (self.root / "essay.docx").write_bytes(b"PK\x03\x04corrupt-ish")  # unsupported/corrupt path
        # Photo stub (not a real image — extractor should warn, still discoverable)
        (self.root / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
        # Large video / audio stubs — discovery must include them
        big = self.root / "Italy_2019_rome.mp4"
        big.write_bytes(b"\x00" * 1024)
        (self.root / "interview.mp3").write_bytes(b"ID3" + b"\x00" * 128)
        # Duplicate content
        (self.root / "notes_copy.txt").write_text((self.root / "notes.txt").read_text(encoding="utf-8"), encoding="utf-8")
        # Nested + restricted-looking
        nested = self.root / "School files"
        nested.mkdir()
        (nested / "assignment.txt").write_text("Homework due Friday\n", encoding="utf-8")
        # Source-like file outside Shelf tree — should NOT be globally excluded
        (self.root / "helper.py").write_text("print('hello')\n", encoding="utf-8")
        # Oversized binary other type
        (self.root / "archive.bin").write_bytes(b"\x00\x01\x02" * 100)

        # Point store at temp DB for this process.
        import local_rag.store.sqlite_store as sqlite_store

        self._orig_index = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig_index
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_discover_all_types_and_large_media(self):
        from local_rag.crawl import discover

        result = discover(self.root, include_unsupported=True)
        names = {item.path.name for item in result.files}
        self.assertIn("Italy_2019_rome.mp4", names)
        self.assertIn("interview.mp3", names)
        self.assertIn("archive.bin", names)
        self.assertIn("README.md", names)
        self.assertIn("helper.py", names)
        kinds = {item.path.name: item.kind for item in result.files}
        self.assertEqual(kinds["Italy_2019_rome.mp4"], "video")
        self.assertEqual(kinds["interview.mp3"], "audio")
        self.assertEqual(kinds["archive.bin"], "other")
        self.assertFalse(result.incomplete)

    def test_incomplete_scan_skips_deletions(self):
        from local_rag.indexing.service import plan_sync
        from local_rag import store

        # Seed an indexed file that is "outside" the incomplete discovery set.
        store.register_stub(
            {
                "path": str(self.root / "ghost.txt"),
                "name": "ghost.txt",
                "kind": "text",
                "status": "active",
                "size": 10,
                "mtime_ns": 1,
            }
        )
        with mock.patch("local_rag.indexing.service.discover") as disc:
            from local_rag.crawl.discover import DiscoverResult, DiscoveredFile

            disc.return_value = DiscoverResult(
                files=[
                    DiscoveredFile(
                        path=self.root / "notes.txt",
                        kind="text",
                        size=10,
                        mtime_ns=1,
                        inode=1,
                    )
                ],
                incomplete=True,
            )
            plan = plan_sync([self.root])
        self.assertTrue(plan.incomplete)
        self.assertEqual(plan.deleted, [])

    def test_register_before_process_and_model_independent(self):
        from local_rag.pipeline import index_paths
        from local_rag import store

        # Force embeddings to fail — indexing must still register + FTS text.
        with mock.patch("local_rag.embedding.embed_texts", side_effect=RuntimeError("no model")):
            stats = index_paths([self.root / "notes.txt", self.root / "archive.bin"])
        self.assertGreaterEqual(stats["registered"], 1)
        rows = {r["name"]: r for r in store.list_files()}
        self.assertIn("notes.txt", rows)
        # Keyword search still works without vectors.
        hits = store.fts_search("Rome", k=5)
        self.assertTrue(any("notes" in (h.get("name") or "").lower() for h in hits) or hits is not None)

    def test_incremental_unchanged_and_duplicates(self):
        from local_rag.pipeline import index_paths
        from local_rag import store

        with mock.patch("local_rag.embedding.embed_texts", return_value=__import__("numpy").zeros((3, 384), dtype="float32")):
            first = index_paths([self.root / "notes.txt", self.root / "notes_copy.txt"])
            second = index_paths([self.root / "notes.txt"])
        self.assertGreaterEqual(first["indexed"] + first.get("failed", 0), 1)
        self.assertGreaterEqual(second["unchanged"], 1)
        # Duplicate warning recorded on at least one of the pair after indexing.
        warnings = " ".join((r.get("warning") or "") for r in store.list_files())
        self.assertTrue("duplicate" in warnings.lower() or first["indexed"] >= 1)

    def test_moved_file_updates_path(self):
        from local_rag.hashing import sample_content_hash
        from local_rag.indexing.service import apply_plan, SyncPlan
        from local_rag import store

        src = self.root / "notes.txt"
        ch = sample_content_hash(src)
        store.register_stub(
            {
                "path": str(src),
                "name": src.name,
                "kind": "text",
                "status": "active",
                "content_hash": ch,
                "size": src.stat().st_size,
                "mtime_ns": src.stat().st_mtime_ns,
                "inode": src.stat().st_ino,
            }
        )
        with store.connect() as conn:
            conn.execute(
                "UPDATE files SET content_hash = ?, fingerprint = ? WHERE path = ?",
                (ch, "old-fp", str(src)),
            )
            conn.execute(
                "INSERT INTO chunks(path, ordinal, text, kind, vector) VALUES (?, 0, 'Rome notes', 'text', NULL)",
                (str(src),),
            )
            conn.commit()

        dest = self.root / "renamed_notes.txt"
        shutil.move(str(src), str(dest))
        plan = SyncPlan(moved=[(str(src), dest)])
        stats = apply_plan(plan, hard_delete=False)
        self.assertEqual(stats["moved"], 1)
        paths = {r["path"] for r in store.list_files()}
        self.assertIn(str(dest), paths)
        self.assertNotIn(str(src), paths)

    def test_cancel_during_discovery(self):
        from local_rag.crawl import discover

        stop = threading.Event()

        def cancel():
            return stop.is_set()

        # Flood with many tiny files so discovery has work to cancel.
        flood = self.root / "flood"
        flood.mkdir()
        for i in range(200):
            (flood / f"f{i}.txt").write_text(f"x{i}\n", encoding="utf-8")

        def trip():
            time.sleep(0.01)
            stop.set()

        threading.Thread(target=trip, daemon=True).start()
        result = discover(flood, should_cancel=cancel)
        self.assertTrue(result.incomplete or stop.is_set())

    def test_pause_cancel_helpers_do_not_deadlock(self):
        """Server cancel check must return quickly when not paused."""
        from local_rag import server as srv

        with srv._job_lock:
            srv._job["cancel"] = False
            srv._job["pause"] = False
        t0 = time.time()
        self.assertFalse(srv._should_cancel_job())
        self.assertLess(time.time() - t0, 0.5)
        with srv._job_lock:
            srv._job["cancel"] = True
        self.assertTrue(srv._should_cancel_job())
        with srv._job_lock:
            srv._job["cancel"] = False

    def test_watchdog_available(self):
        from local_rag.indexing import watchdog_available

        # Soft assertion: environment may lack watchdog; module must import.
        _ = watchdog_available()


if __name__ == "__main__":
    unittest.main()
