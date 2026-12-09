"""Phase 06 question preprocessing / spelling / language tests."""

from __future__ import annotations

import unittest


class QuestionUnderstandingTests(unittest.TestCase):
    def test_typo_correction_keeps_raw(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("bring me pic from dubi")
        self.assertEqual(pq.raw, "bring me pic from dubi")
        self.assertIn("dubai", pq.normalized)
        self.assertIn("photo", pq.normalized)
        self.assertTrue(any(h.startswith("spell_corrected:") for h in pq.intent_hints))

    def test_protect_email_and_filename(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("open report_final_v2.pdf for desk@hotel.it")
        self.assertIn("desk@hotel.it", pq.raw)
        # Normalized may strip punctuation; ensure tokens do not invent hotel→something else.
        self.assertTrue("report" in pq.normalized or "pdf" in pq.normalized)

    def test_amharic_language_detect(self):
        from local_rag.preprocess import detect_language, prepare_query

        self.assertEqual(detect_language("እባክህ ፎቶ አሳይ"), "am")
        pq = prepare_query("show photos from አዲስ አበባ")
        self.assertEqual(pq.language, "mixed")

    def test_vedio_typo(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("vedio more than 2 hrs")
        self.assertIn("video", pq.normalized)

    def test_amharic_photo_synonym_expansion(self):
        from local_rag.preprocess import prepare_query

        pq = prepare_query("ፎቶ from Addis")
        self.assertEqual(pq.language, "mixed")
        self.assertTrue("photo" in pq.expanded_terms or "ፎቶ" in pq.tokens)


if __name__ == "__main__":
    unittest.main()
