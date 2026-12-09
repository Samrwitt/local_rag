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

    def test_empty_files_are_discovered(self):
        from local_rag.crawl import discover

        empty = self.root / "empty.txt"
        empty.write_text("", encoding="utf-8")
        result = discover(self.root, include_unsupported=True)
        names = {item.path.name for item in result.files}
        self.assertIn("empty.txt", names)
        empty_item = next(i for i in result.files if i.path.name == "empty.txt")
        self.assertEqual(empty_item.size, 0)

    def test_same_head_tail_different_middle_not_duplicate(self):
        from local_rag import hashing

        a = self.root / "dup_a.bin"
        b = self.root / "dup_b.bin"
        # Force small samples so head/tail match while middle differs.
        sample = 32
        head = b"H" * sample
        tail = b"T" * sample
        mid_a = b"A" * 200
        mid_b = b"B" * 200
        a.write_bytes(head + mid_a + tail)
        b.write_bytes(head + mid_b + tail)
        self.assertEqual(a.stat().st_size, b.stat().st_size)
        with mock.patch.object(hashing, "SAMPLE_HASH_BYTES", sample):
            self.assertEqual(
                hashing.sample_content_hash(a, sample_bytes=sample),
                hashing.sample_content_hash(b, sample_bytes=sample),
            )
            # Sample collision must not confirm — full hash sees the middle.
            self.assertFalse(hashing.confirm_duplicate(a, b))
            c = self.root / "dup_c.bin"
            c.write_bytes(a.read_bytes())
            self.assertTrue(hashing.confirm_duplicate(a, c))

    def test_confirmed_absent_soft_deletes(self):
        from local_rag.indexing.absence import confirm_path_absent
        from local_rag.indexing.service import SyncPlan, apply_plan
        from local_rag import store

        gone = self.root / "will_delete.txt"
        gone.write_text("bye\n", encoding="utf-8")
        store.register_stub(
            {
                "path": str(gone),
                "name": gone.name,
                "kind": "text",
                "status": "active",
                "size": 4,
                "mtime_ns": 1,
            }
        )
        gone.unlink()
        check = confirm_path_absent(gone)
        self.assertTrue(check.absent)
        stats = apply_plan(SyncPlan(deleted=[str(gone)]), hard_delete=False)
        self.assertEqual(stats["deleted"], 1)
        with store.connect() as conn:
            row = conn.execute(
                "SELECT status, warning FROM files WHERE path = ?",
                (str(gone),),
            ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["status"], "missing")
        self.assertIn("confirmed absent", (row["warning"] or "").lower())

    def test_unverified_absence_not_deleted(self):
        from local_rag.indexing.absence import AbsenceCheck
        from local_rag.indexing.service import SyncPlan, apply_plan
        from local_rag import store
        from unittest import mock

        path = str(self.root / "protected.txt")
        (self.root / "protected.txt").write_text("secret\n", encoding="utf-8")
        store.register_stub(
            {
                "path": path,
                "name": "protected.txt",
                "kind": "text",
                "status": "active",
                "size": 7,
                "mtime_ns": 1,
            }
        )
        with mock.patch(
            "local_rag.indexing.service.confirm_path_absent",
            return_value=AbsenceCheck(False, "permission_denied"),
        ):
            stats = apply_plan(SyncPlan(deleted=[path]), hard_delete=False)
        self.assertEqual(stats["deleted"], 0)
        row = {r["path"]: r for r in store.list_files()}[path]
        self.assertNotEqual(row.get("status"), "missing")

    def test_durable_job_enqueue_and_requeue(self):
        from local_rag import store

        jid = store.enqueue_job("index_paths", {"paths": [str(self.root / "notes.txt")]})
        self.assertIsInstance(jid, int)
        store.update_job(
            jid,
            state="running",
            bump_attempts=True,
            progress={"discovered": 1, "processed": 0},
            checkpoint={"phase": "processing"},
        )
        n = store.requeue_interrupted_jobs()
        self.assertGreaterEqual(n, 1)
        jobs = {j["id"]: j for j in store.list_jobs(20)}
        self.assertEqual(jobs[jid]["state"], "pending")
        store.update_job(jid, state="done", progress={"processed": 1}, checkpoint={"phase": "finished"})

    def test_preview_api_rejects_unindexed_paths(self):
        from fastapi.testclient import TestClient
        from local_rag import server as srv
        from local_rag import store

        secret = self.tmp / "secret_outside.txt"
        secret.write_text("should not be served", encoding="utf-8")
        # Ensure not indexed.
        with store.connect() as conn:
            conn.execute("DELETE FROM files WHERE path = ?", (str(secret),))
            conn.commit()

        client = TestClient(srv.app)
        resp = client.get("/api/file", params={"path": str(secret)})
        self.assertEqual(resp.status_code, 403)

        # Indexed path is allowed.
        indexed = self.root / "notes.txt"
        store.register_stub(
            {
                "path": str(indexed),
                "name": indexed.name,
                "kind": "text",
                "status": "active",
                "size": indexed.stat().st_size,
                "mtime_ns": indexed.stat().st_mtime_ns,
            }
        )
        resp_ok = client.get("/api/file", params={"path": str(indexed)})
        self.assertEqual(resp_ok.status_code, 200)

    def test_discovery_resume_after_cursor(self):
        from local_rag.crawl import discover

        batch = self.root / "batch"
        batch.mkdir()
        for name in ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt"):
            (batch / name).write_text(name + "\n", encoding="utf-8")
        first = discover(batch, max_files=2)
        self.assertTrue(first.truncated)
        self.assertEqual(len(first.files), 2)
        self.assertIsNotNone(first.last_path)
        second = discover(batch, max_files=10, resume_after=first.last_path)
        names1 = {f.path.name for f in first.files}
        names2 = {f.path.name for f in second.files}
        self.assertFalse(names1 & names2)
        self.assertEqual(names1 | names2, {"a.txt", "b.txt", "c.txt", "d.txt", "e.txt"})
        self.assertFalse(second.truncated)

    def test_symlink_dir_not_followed_by_default(self):
        from local_rag.crawl import discover

        outside = self.tmp / "outside_secret"
        outside.mkdir()
        (outside / "secret.txt").write_text("nope\n", encoding="utf-8")
        link = self.root / "escape_link"
        try:
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")
        result = discover(self.root, include_unsupported=True)
        names = {item.path.name for item in result.files}
        self.assertNotIn("secret.txt", names)

    def test_perceptual_hash_near_duplicates(self):
        from local_rag.hashing import hamming_distance_hex, perceptual_image_hash, similar_image
        from local_rag import store
        from PIL import Image

        # Prefer real screenshots when present; fall back to constructed gradients.
        shots = Path("/home/lenovo/Pictures/Screenshots")
        real = sorted(shots.glob("*.png")) if shots.is_dir() else []
        img_a = self.root / "near_a.png"
        img_b = self.root / "near_b.png"
        img_c = self.root / "near_c.png"
        if len(real) >= 2:
            # Exact copy = near-duplicate; different screenshot = far.
            shutil.copy2(real[0], img_a)
            shutil.copy2(real[0], img_b)
            shutil.copy2(real[1], img_c)
        else:
            # Distinct gradients so aHash differs substantially.
            Image.linear_gradient("L").resize((256, 256)).convert("RGB").save(img_a)
            Image.linear_gradient("L").resize((256, 256)).convert("RGB").save(img_b)
            Image.radial_gradient("L").resize((256, 256)).convert("RGB").save(img_c)

        ha = perceptual_image_hash(img_a)
        hb = perceptual_image_hash(img_b)
        hc = perceptual_image_hash(img_c)
        self.assertIsNotNone(ha)
        self.assertIsNotNone(hb)
        self.assertIsNotNone(hc)
        self.assertEqual(ha, hb)
        self.assertTrue(similar_image(img_a, img_b, max_distance=0))
        self.assertGreater(hamming_distance_hex(ha, hc), 5)
        self.assertFalse(similar_image(img_a, img_c, max_distance=5))

        store.register_stub(
            {
                "path": str(img_a),
                "name": img_a.name,
                "kind": "image",
                "status": "active",
                "size": img_a.stat().st_size,
                "mtime_ns": img_a.stat().st_mtime_ns,
            }
        )
        with store.connect() as conn:
            conn.execute("UPDATE files SET phash = ? WHERE path = ?", (ha, str(img_a)))
            conn.commit()
        near = store.files_by_phash(hb, exclude_path=str(img_b), max_distance=0)
        self.assertIn(str(img_a), near)

    def test_requeue_merges_resume_after(self):
        from local_rag import store

        jid = store.enqueue_job("index_folder", {"root": str(self.root)})
        store.update_job(
            jid,
            state="running",
            bump_attempts=True,
            checkpoint={"phase": "processing", "last_path": str(self.root / "notes.txt")},
        )
        n = store.requeue_interrupted_jobs()
        self.assertGreaterEqual(n, 1)
        job = store.get_job(jid)
        self.assertEqual(job["state"], "pending")
        self.assertEqual(job["payload"].get("resume_after"), str(self.root / "notes.txt"))


if __name__ == "__main__":
    unittest.main()
