"""Task 136 — concurrent background indexing + interactive chat."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class ConcurrentIndexChatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_conc_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as ss

        self._orig = ss.INDEX_PATH
        ss.INDEX_PATH = self.db
        # Realistic mix: docs + images + short media-ish stubs
        for i in range(12):
            (self.tmp / f"note_{i:02d}.txt").write_text(
                f"Travel diary Florence hotel bill {i} Total due 42.00 EUR\n",
                encoding="utf-8",
            )
        (self.tmp / "readme_extra.md").write_text("# shelf concurrent test\n", encoding="utf-8")

    def tearDown(self):
        import local_rag.store.sqlite_store as ss

        ss.INDEX_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_progress_exposes_searchable_speed_chat_ready(self):
        from local_rag.server import _empty_progress, _set_progress
        import local_rag.server as srv

        with srv._job_lock:
            srv._job["progress"] = _empty_progress()
            srv._job["state"] = "running"
        _set_progress(
            {
                "discovered": 20,
                "processed": 6,
                "unchanged": 0,
                "pending": 14,
                "searchable": 6,
                "stage": "extracting",
                "files_per_min": 12.5,
                "eta_seconds": 70,
                "chat_ready": True,
            }
        )
        with srv._job_lock:
            prog = dict(srv._job["progress"])
        self.assertEqual(prog["searchable"], 6)
        self.assertEqual(prog["stage"], "extracting")
        self.assertEqual(prog["files_per_min"], 12.5)
        self.assertTrue(prog["chat_ready"])
        cov = srv._indexing_coverage()
        self.assertTrue(cov["indexing"])
        self.assertIn("still running", (cov.get("note") or "").lower())

    def test_interactive_throttles_workers_and_yields(self):
        from local_rag.ops import interactive as ix

        ix.end_interactive(hold_s=0)
        with ix._lock:
            ix._interactive_depth = 0
            ix._interactive_until = 0.0
        self.assertEqual(ix.effective_process_workers(4), 4)
        with ix.interactive_session(hold_s=0.4):
            self.assertTrue(ix.is_interactive())
            self.assertEqual(ix.effective_process_workers(4), 1)
            t0 = time.monotonic()
            # Background thread waits while interactive.
            done = threading.Event()

            def worker():
                ix.wait_while_interactive(poll_s=0.05, max_wait_s=2.0)
                done.set()

            threading.Thread(target=worker, daemon=True).start()
            time.sleep(0.15)
            self.assertFalse(done.is_set())
        self.assertTrue(done.wait(2.0))
        self.assertGreaterEqual(time.monotonic() - t0, 0.15)

    def test_query_while_indexing_does_not_block_and_sees_partial(self):
        import os

        from fastapi.testclient import TestClient
        from local_rag import server as srv
        from local_rag.pipeline import index_paths

        # Keep this test offline/CPU-light — do not cold-load Qwen rerank.
        os.environ["SHELF_ENABLE_QWEN_RERANK"] = "0"
        os.environ["SHELF_ENABLE_FLORENCE"] = "0"
        os.environ["SHELF_ENABLE_GEOCLIP"] = "0"

        files = sorted(self.tmp.glob("*.txt"))[:8]
        # Seed a few searchable files first.
        with mock.patch(
            "local_rag.embedding.embed_texts",
            return_value=np.zeros((16, 384), np.float32),
        ):
            index_paths(files[:3])

        # Simulate running job with remaining work.
        with srv._job_lock:
            srv._job["state"] = "running"
            srv._job["progress"] = {
                **srv._empty_progress(),
                "discovered": 20,
                "searchable": 3,
                "pending": 17,
                "processed": 3,
                "chat_ready": True,
            }

        client = TestClient(srv.app)
        z = np.zeros(384, np.float32)
        t0 = time.perf_counter()
        with mock.patch("local_rag.embedder.embed_query", return_value=z):
            with mock.patch(
                "local_rag.embedder.embed_texts",
                return_value=np.zeros((1, 384), np.float32),
            ):
                with mock.patch(
                    "local_rag.kb.dense_vectors", return_value=np.zeros((0, 384), np.float32)
                ):
                    with mock.patch(
                        "local_rag.rerank.rerank",
                        side_effect=lambda q, hits, **kw: hits,
                    ):
                        resp = client.post(
                            "/api/query",
                            json={"question": "Florence hotel bill", "k": 5, "mode": "local"},
                        )
        latency = time.perf_counter() - t0
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("answer", data)
        self.assertTrue(data.get("indexing", {}).get("indexing"))
        self.assertLess(latency, 25.0)

        # Asking with no match while indexing must not hard-claim nonexistence alone.
        with mock.patch("local_rag.embedder.embed_query", return_value=z):
            with mock.patch(
                "local_rag.kb.dense_vectors", return_value=np.zeros((0, 384), np.float32)
            ):
                with mock.patch(
                    "local_rag.rerank.rerank",
                    side_effect=lambda q, hits, **kw: hits,
                ):
                    miss = client.post(
                        "/api/query",
                        json={"question": "zzzzqwxnonexistent999", "k": 3, "mode": "local"},
                    ).json()
        ans = (miss.get("answer") or "").lower()
        if miss.get("indexing", {}).get("pending", 0) > 0:
            self.assertTrue(
                "indexing" in ans or "searchable" in ans or "still" in ans or miss.get("abstained")
            )

        with srv._job_lock:
            srv._job["state"] = "idle"

    def test_incremental_file_searchable_without_restart(self):
        from local_rag import store
        from local_rag.pipeline import index_paths

        a = self.tmp / "alpha_unique_xyz.txt"
        b = self.tmp / "beta_unique_xyz.txt"
        a.write_text("alpha_unique_xyz content\n", encoding="utf-8")
        b.write_text("beta_unique_xyz content\n", encoding="utf-8")
        with mock.patch(
            "local_rag.embedding.embed_texts",
            return_value=np.zeros((4, 384), np.float32),
        ):
            index_paths([a])
        hits1 = store.fts_search("alpha_unique_xyz", k=5)
        self.assertTrue(any("alpha" in (h.get("name") or "") for h in hits1))
        hits_pre = store.fts_search("beta_unique_xyz", k=5)
        self.assertFalse(any("beta" in (h.get("name") or "") for h in hits_pre))
        with mock.patch(
            "local_rag.embedding.embed_texts",
            return_value=np.zeros((4, 384), np.float32),
        ):
            index_paths([b])
        hits2 = store.fts_search("beta_unique_xyz", k=5)
        self.assertTrue(any("beta" in (h.get("name") or "") for h in hits2))

    def test_info_uses_count_not_full_scan_contract(self):
        from fastapi.testclient import TestClient
        from local_rag import server as srv

        client = TestClient(srv.app)
        t0 = time.perf_counter()
        resp = client.get("/api/info")
        self.assertEqual(resp.status_code, 200)
        self.assertLess(time.perf_counter() - t0, 5.0)
        self.assertIn("indexed_files", resp.json())


if __name__ == "__main__":
    unittest.main()
