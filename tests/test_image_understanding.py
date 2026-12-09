"""Phase 04 image understanding — heuristic tags + vision-failure resilience."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class ImageUnderstandingTests(unittest.TestCase):
    def setUp(self) -> None:
        import os

        # Keep unit tests fast — Florence is verified separately (SHELF_TEST_FLORENCE=1).
        os.environ["SHELF_ENABLE_FLORENCE"] = "0"
        os.environ["SHELF_ENABLE_GEOCLIP"] = "0"
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_img_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as sqlite_store

        self._orig = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_heuristic_screenshot_tag(self):
        from local_rag.vision import heuristic_scene_tags, scene_text_block

        path = Path("Screenshot from 2026.png")
        tags = heuristic_scene_tags(path)
        self.assertTrue(any(t[0] == "screenshot" for t in tags))
        block = scene_text_block(tags)
        self.assertIn("inferred", block.lower())

    def test_image_index_survives_vision_failure(self):
        from local_rag.pipeline import index_paths
        from local_rag import store
        from PIL import Image

        img = self.tmp / "hotel_receipt.jpg"
        Image.new("RGB", (48, 48), color=(200, 200, 200)).save(img)
        with mock.patch("local_rag.embedding.embed_texts", side_effect=RuntimeError("no embed")):
            with mock.patch("local_rag.vision.run_ocr", side_effect=RuntimeError("ocr down")):
                with mock.patch("local_rag.vision.clip_scene_tags", return_value=[]):
                    with mock.patch("local_rag.vision.clip_image_embedding", return_value=None):
                        stats = index_paths([img])
        self.assertGreaterEqual(stats["registered"], 1)
        rows = {r["name"]: r for r in store.list_files()}
        self.assertIn("hotel_receipt.jpg", rows)

    def test_real_screenshot_heuristic_if_present(self):
        from local_rag.vision import heuristic_scene_tags

        shots = Path("/home/lenovo/Pictures/Screenshots")
        files = sorted(shots.glob("*.png")) if shots.is_dir() else []
        if not files:
            self.skipTest("no screenshots")
        tags = heuristic_scene_tags(files[0])
        self.assertTrue(any(t[0] == "screenshot" for t in tags))


if __name__ == "__main__":
    unittest.main()
