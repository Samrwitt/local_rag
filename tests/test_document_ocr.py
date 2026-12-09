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

    def test_xlsx_numeric_summary(self):
        from local_rag.extract import _extract_xlsx
        import zipfile
        from xml.etree import ElementTree as ET

        # Minimal XLSX with shared string + numeric cells.
        path = self.tmp / "totals.xlsx"
        ss_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        shared = ET.Element(f"{ss_ns}sst")
        si = ET.SubElement(shared, f"{ss_ns}si")
        ET.SubElement(si, f"{ss_ns}t").text = "Amount"
        sheet = ET.Element(f"{ss_ns}worksheet")
        sheet_data = ET.SubElement(sheet, f"{ss_ns}sheetData")
        row1 = ET.SubElement(sheet_data, f"{ss_ns}row", r="1")
        c1 = ET.SubElement(row1, f"{ss_ns}c", r="A1", t="s")
        ET.SubElement(c1, f"{ss_ns}v").text = "0"
        row2 = ET.SubElement(sheet_data, f"{ss_ns}row", r="2")
        c2 = ET.SubElement(row2, f"{ss_ns}c", r="A2")
        ET.SubElement(c2, f"{ss_ns}v").text = "10"
        row3 = ET.SubElement(sheet_data, f"{ss_ns}row", r="3")
        c3 = ET.SubElement(row3, f"{ss_ns}c", r="A3")
        ET.SubElement(c3, f"{ss_ns}v").text = "32.5"
        content_types = (
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            "</Types>"
        )
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("xl/sharedStrings.xml", ET.tostring(shared, encoding="unicode"))
            zf.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet, encoding="unicode"))
            zf.writestr(
                "xl/workbook.xml",
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<sheets><sheet name=\"Sheet1\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>",
            )
        result = _extract_xlsx(path)
        self.assertEqual(result.kind, "xlsx")
        stats = (result.enrichment or {}).get("spreadsheet") or {}
        self.assertEqual(stats.get("numeric_count"), 2)
        self.assertAlmostEqual(float(stats.get("numeric_sum") or 0), 42.5)


if __name__ == "__main__":
    unittest.main()
