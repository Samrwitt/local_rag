"""Phase 03 document / OCR / structured extraction tests."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path


class DocumentOcrTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shelf_doc_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_structured_money_and_dates(self):
        from local_rag.structured import extract_structured_fields, structured_enrichment

        text = "Invoice dated 2019-07-15\nTotal due 42.00 EUR\nContact: desk@hotel.it"
        hits = extract_structured_fields(text)
        names = {h.name for h in hits}
        self.assertIn("money", names)
        self.assertIn("date", names)
        self.assertIn("email", names)
        bundle = structured_enrichment(text)
        self.assertGreaterEqual(bundle["structured_count"], 3)
        self.assertTrue(any(h.start < h.end for h in hits))

    def test_heading_aware_chunking(self):
        from local_rag.chunking import chunk_text

        text = "# Trip overview\n\nWe flew to Rome.\n\n## Hotel\n\nChecked in at noon.\n\n## Receipts\n\nPaid 42.00 EUR."
        chunks = chunk_text(text, size=80, overlap=10)
        self.assertGreaterEqual(len(chunks), 2)
        joined = "\n".join(chunks)
        self.assertIn("Trip overview", joined)
        self.assertIn("Hotel", joined)

    def test_process_text_gets_structured_fields(self):
        from local_rag.processing import process

        path = self.tmp / "bill.txt"
        path.write_text(
            "HOTEL INVOICE\nFlorence Italy\nDate 2019/07/15\nTotal due $120.50\n",
            encoding="utf-8",
        )
        record = process(path)
        fields = record.enrichment.get("structured_fields") or {}
        self.assertIn("money", fields)
        self.assertTrue(record.country == "Italy" or record.city)

    def test_real_docx_or_pdf_if_present(self):
        from local_rag.processing import process

        candidates = [
            Path("/home/lenovo/Documents/code.docx"),
            Path("/home/lenovo/Downloads/Ethiopian ePassport Portal Document.pdf"),
        ]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            self.skipTest("no authorized real document available")
        record = process(found)
        self.assertEqual(record.name, found.name)
        self.assertIn(record.kind, {"pdf", "docx", "other", "text"})
        # Registry-quality: process never raises; warnings ok for corrupt/locked.
        self.assertIsInstance(record.warnings, list)

    def test_xlsx_cell_values_and_coverage(self):
        from openpyxl import Workbook
        from local_rag.extract import _extract_xlsx
        path = self.tmp / "values.xlsx"
        book = Workbook()
        book.active.append(["Amount"])
        book.active.append([10])
        book.active.append([32.5])
        book.save(path)
        book.close()
        result = _extract_xlsx(path)
        self.assertEqual(result.kind, "xlsx")
        self.assertIn("A2:10", result.text)
        self.assertIn("A3:32.5", result.text)
        self.assertIn("all sheets", result.enrichment["spreadsheet"]["coverage"])
        self.assertNotIn("numeric_sum", result.enrichment["spreadsheet"])


if __name__ == "__main__":
    unittest.main()
