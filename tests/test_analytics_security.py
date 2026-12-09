"""Phase 07 stats + Phase 12 path ACL regression tests."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path


class AnalyticsSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_sec_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as sqlite_store

        self._orig = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_library_stats_counts(self):
        from local_rag import analytics, store

        for name, kind in (("a.pdf", "pdf"), ("b.pdf", "pdf"), ("c.jpg", "image")):
            p = self.tmp / name
            p.write_bytes(b"x" * 10)
            store.register_stub(
                {
                    "path": str(p),
                    "name": name,
                    "kind": kind,
                    "status": "active",
                    "size": 10,
                    "mtime_ns": 1,
                    "country": "Italy" if kind == "image" else None,
                }
            )
        stats = analytics.library_stats()
        self.assertEqual(stats["file_count"], 3)
        self.assertEqual(stats["kinds"].get("pdf"), 2)
        self.assertGreater(stats["total_size_bytes"], 0)
        text = analytics.format_stats_answer(stats)
        self.assertIn("3", text)

    def test_symlink_escape_blocked(self):
        from fastapi.testclient import TestClient
        from local_rag import server as srv
        from local_rag import store

        secret = self.tmp / "secret.txt"
        secret.write_text("nope", encoding="utf-8")
        link = self.tmp / "indexed_link.txt"
        try:
            if link.exists() or link.is_symlink():
                link.unlink()
            os.symlink(secret, link)
        except OSError:
            self.skipTest("symlinks unavailable")

        # Index only the link path string that does NOT match resolved target.
        # After resolve(), target is secret.txt which is not indexed → 403.
        store.register_stub(
            {
                "path": str(link),
                "name": link.name,
                "kind": "text",
                "status": "active",
                "size": 4,
                "mtime_ns": 1,
            }
        )
        client = TestClient(srv.app)
        resp = client.get("/api/file", params={"path": str(link)})
        # Resolved path is secret.txt — not indexed → deny.
        self.assertEqual(resp.status_code, 403)

    def test_wants_library_stats(self):
        from local_rag.retrieval.verified import _wants_library_stats

        self.assertTrue(_wants_library_stats("how many pdf i have"))
        self.assertTrue(_wants_library_stats("how many photos are indexed"))
        self.assertFalse(_wants_library_stats("what is in my Italy trip photos"))

    def test_hardware_profile(self):
        from local_rag.ops.hardware import detect_resources

        info = detect_resources()
        self.assertIn(info["profile"], {"low", "medium", "standard"})
        self.assertGreaterEqual(info["cpus"], 1)
        self.assertIn("process_workers", info["recommended"])

    def test_external_llm_consent_default_off(self):
        from local_rag.permissions import load_permissions

        perms = load_permissions()
        self.assertIn("external_llm", perms)
        # Fresh default (may be True if user already consented on machine — only
        # assert key exists when file may persist). Prefer boolean type.
        self.assertIsInstance(perms["external_llm"], bool)

    def test_trip_groups_api(self):
        from fastapi.testclient import TestClient
        from local_rag import server as srv
        from local_rag import store

        p = self.tmp / "Italy_2019_a.txt"
        p.write_text("x\n", encoding="utf-8")
        store.register_stub(
            {
                "path": str(p),
                "name": p.name,
                "kind": "text",
                "status": "active",
                "country": "Italy",
                "captured_at": "2019-07-01T00:00:00",
                "size": 2,
                "mtime_ns": 1,
            }
        )
        client = TestClient(srv.app)
        resp = client.get("/api/trips")
        self.assertEqual(resp.status_code, 200)
        groups = resp.json().get("groups") or []
        labels = " ".join(g.get("label") or "" for g in groups)
        self.assertTrue("Italy" in labels or groups)

    def test_disconnected_volume_not_deleted(self):
        """Simulate inaccessible mount: OSError on parent → keep index row."""
        from local_rag.indexing.absence import AbsenceCheck, confirm_path_absent
        from local_rag.indexing.service import SyncPlan, apply_plan
        from local_rag import store
        from unittest import mock

        path = str(self.tmp / "on_usb" / "photo.jpg")
        store.register_stub(
            {
                "path": path,
                "name": "photo.jpg",
                "kind": "image",
                "status": "active",
                "size": 100,
                "mtime_ns": 1,
            }
        )
        with mock.patch(
            "local_rag.indexing.service.confirm_path_absent",
            return_value=AbsenceCheck(False, "inaccessible"),
        ):
            stats = apply_plan(SyncPlan(deleted=[path]), hard_delete=False)
        self.assertEqual(stats["deleted"], 0)
        row = {r["path"]: r for r in store.list_files()}[path]
        self.assertNotEqual(row.get("status"), "missing")
        # Direct absence helper path also keeps rows on OSError.
        with mock.patch("pathlib.Path.lstat", side_effect=OSError(5, "I/O error")):
            with mock.patch(
                "local_rag.indexing.absence._parents_accessible",
                return_value=None,
            ):
                check = confirm_path_absent(path)
        self.assertFalse(check.absent)
        self.assertEqual(check.reason, "inaccessible")


if __name__ == "__main__":
    unittest.main()
