"""Intent classification + answer-validation for content questions."""

from __future__ import annotations

import unittest

from local_rag.answer_format import organize_answer
from local_rag.content_inspect import (
    detect_text_language,
    enrich_hit,
    extraction_direct_answer,
)
from local_rag.question_intent import (
    INTENT_EXTRACTION,
    INTENT_LANGUAGE,
    INTENT_RETRIEVAL,
    INTENT_SUMMARIZE,
    answer_addresses_question,
    classify_question,
    is_filename_list_answer,
)
from local_rag.server import _should_polish_with_llm


class TestQuestionIntent(unittest.TestCase):
    def test_passport_number_is_extraction(self):
        plan = classify_question("What is my passport number?")
        self.assertEqual(plan.intent, INTENT_EXTRACTION)
        self.assertTrue(plan.needs_content)
        self.assertTrue(plan.needs_llm)

    def test_language_question(self):
        plan = classify_question("What language is my cost sharing letter on?")
        self.assertEqual(plan.intent, INTENT_LANGUAGE)
        self.assertTrue(plan.needs_language_id)

    def test_find_file_is_retrieval(self):
        plan = classify_question("find files named passport")
        self.assertEqual(plan.intent, INTENT_RETRIEVAL)
        self.assertFalse(plan.needs_llm)

    def test_summarize(self):
        plan = classify_question("summarize the meeting notes")
        self.assertEqual(plan.intent, INTENT_SUMMARIZE)

    def test_filename_list_rejected_for_extraction(self):
        listing = (
            "Here’s the best match I found: a photo called “passport.jpg”. "
            "You can open it below."
        )
        self.assertTrue(is_filename_list_answer(listing))
        self.assertFalse(
            answer_addresses_question("What is my passport number?", listing)
        )
        self.assertTrue(
            answer_addresses_question(
                "What is my passport number?",
                "Your passport number is EP1234567 [1].",
            )
        )

    def test_polish_forced_for_passport(self):
        result = {
            "intent": "file_lookup",
            "answer": "Here’s the best match I found: passport.jpg",
            "stages": {},
        }
        self.assertTrue(_should_polish_with_llm(result, "What is my passport number?"))

    def test_language_detect_amharic(self):
        det = detect_text_language("ይህ የወጪ ማጋራት ደብዳቤ ነው ለተማሪው")
        self.assertEqual(det["language"], "amharic")

    def test_language_detect_english(self):
        det = detect_text_language("This cost sharing letter confirms tuition payment.")
        self.assertEqual(det["language"], "english")

    def test_extraction_from_ocr_text_not_filename(self):
        hits = [
            {
                "name": "passport.jpg",
                "path": "/tmp/passport.jpg",
                "text": (
                    "Federal Democratic Republic Of Ethiopia\n"
                    "PASSPORT\nPassport No.\nEP7211588\nSurname TESFAY\n"
                    "Given Name\nSAMRAWIT KA\n"
                    "P<ETHTESFAY<<SAMRAWIT<KAHSAY<<<<<<<<<<<<<<<<\n"
                ),
            }
        ]
        ans = extraction_direct_answer("What is my passport number?", hits)
        self.assertIsNotNone(ans)
        self.assertIn("EP7211588", ans or "")
        self.assertIn("passport.jpg", ans or "")

        given = extraction_direct_answer("what is the given name inn the passport", hits)
        self.assertIsNotNone(given)
        self.assertIn("samrawit", (given or "").lower())
        self.assertNotIn("EP7211588", given or "")
        surname = extraction_direct_answer("what is the surname in the passport", hits)
        self.assertIsNotNone(surname)
        self.assertIn("tesfay", (surname or "").lower())
        self.assertNotIn("EP7211588", surname or "")

    def test_enrich_skips_ocr_when_chunks_rich(self):
        hit = {
            "name": "passport.jpg",
            "path": "/nonexistent/passport.jpg",
            "kind": "image",
            "text": "x" * 20,
            "preview": (
                "PASSPORT\nPassport No.\nEP7211588\n" + ("detail " * 40)
            ),
        }
        out = enrich_hit(hit, force=True)
        self.assertFalse(out.get("ocr_on_demand"))
        self.assertIn("EP7211588", out.get("text") or "")

    def test_expiry_extraction_organized(self):
        plan = classify_question("when does the passport expire?")
        self.assertEqual(plan.intent, INTENT_EXTRACTION)
        hits = [
            {
                "name": "passport.jpg",
                "path": "/tmp/passport.jpg",
                "text": (
                    "Date of Issue\n31 MAY 22\n"
                    "Date of Expiry\n30 MAY 27\n"
                    "P<ETHTESFAY<<SAMRAWIT<KAHSAY<<<<<<<<<<<<<<<<\n"
                ),
            }
        ]
        ans = extraction_direct_answer("when does the passport expire?", hits)
        self.assertIsNotNone(ans)
        self.assertIn("2027", ans or "")
        self.assertIn("Source: passport.jpg", ans or "")
        self.assertNotIn("Based on", ans or "")

    def test_organize_strips_verbose_llm_style(self):
        messy = (
            "Based on the provided document text, specifically the "
            "\"Date of Expiry\" field found in the metadata of the passport image "
            "(source [1]), the passport expires on **30 MAY 27**.\n\n"
            "[1] passport.jpg | document | 2026-09-30T21:42:34 | Ethiopia"
        )
        clean = organize_answer(
            messy,
            question="when does the passport expire?",
            sources=[{"name": "passport.jpg"}],
        )
        self.assertNotIn("Based on", clean)
        self.assertNotIn("| document |", clean)
        self.assertIn("30 MAY 27", clean)
        self.assertIn("Source: passport.jpg", clean)


if __name__ == "__main__":
    unittest.main()
