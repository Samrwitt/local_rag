"""Phase 02 metadata enrichment tests (offline geo, AV meta, provenance)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class MetadataEnrichmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_meta_"))
        self.db = self.tmp / "index.sqlite"
        import local_rag.store.sqlite_store as sqlite_store

        self._orig_index = sqlite_store.INDEX_PATH
        sqlite_store.INDEX_PATH = self.db

    def tearDown(self) -> None:
        import local_rag.store.sqlite_store as sqlite_store

        sqlite_store.INDEX_PATH = self._orig_index
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_nearest_city_rome_approx(self):
        from local_rag.geo import country_at, nearest_city

        # Near Vatican / central Rome
        lat, lon = 41.90, 12.45
        country = country_at(lat, lon)
        self.assertEqual(country, "Italy")
        near = nearest_city(lat, lon, country=country)
        self.assertIsNotNone(near)
        self.assertEqual(near["city"], "Rome")
        self.assertEqual(near["precision"], "city_approx")
        self.assertLess(near["distance_km"], 50)
        # Far ocean — abstain
        self.assertIsNone(nearest_city(0.0, 0.0, max_km=50))

    def test_gps_city_flows_into_place(self):
        from local_rag.place import interpret_place

        info = interpret_place("", path_name="photo.jpg", gps_country="Italy", gps_city="Rome")
        self.assertEqual(info.country, "Italy")
        self.assertEqual(info.city, "Rome")
        self.assertIn(info.place_source, {"gps", "both"})

    def test_image_raw_enrichment_and_provenance(self):
        from local_rag.processing import process
        from PIL import Image

        img = self.tmp / "shot.jpg"
        Image.new("RGB", (32, 32), color=(120, 40, 40)).save(img, quality=90)
        with mock.patch("local_rag.vision.run_ocr", return_value=("", "ocr skipped")):
            with mock.patch("local_rag.vision.clip_scene_tags", return_value=[]):
                record = process(img)
        self.assertIn("raw", record.enrichment)
        self.assertIn("filesystem", record.enrichment["raw"])
        self.assertIn("_provenance", record.enrichment)
        self.assertEqual(record.enrichment["raw"]["filesystem"]["name"], "shot.jpg")

    def test_video_ffprobe_fields_soft(self):
        from local_rag.extract import _extract_video

        stub = self.tmp / "clip.mp4"
        stub.write_bytes(b"\x00" * 64)
        # Soft: may or may not have ffprobe; must not crash and should keep raw.
        result = _extract_video(stub)
        self.assertEqual(result.kind, "video")
        self.assertIn("raw", result.enrichment)
        self.assertIn("av", result.enrichment)

    def test_process_preserves_filename_year(self):
        from local_rag.processing import process

        note = self.tmp / "Italy_2019_notes.txt"
        note.write_text("Hotel bill Florence\nTotal due 42.00 EUR\nVAT No 1\n", encoding="utf-8")
        record = process(note)
        self.assertTrue((record.captured_at or "").startswith("2019"))
        self.assertEqual(record.time_source, "filename")
        self.assertTrue(record.country == "Italy" or record.city)


if __name__ == "__main__":
    unittest.main()
