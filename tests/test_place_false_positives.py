"""Regression: README / engineering docs must not become Italy trip records."""

from __future__ import annotations

from pathlib import Path

from local_rag.place import interpret_place
from local_rag.pipeline import should_skip_index


README_SNIPPET = """
# Shelf

## How indexing works
local_rag embeds files with sentence-transformers into index.sqlite.

## Product rules
Try a query like "my trip to Italy in 2019". Example receipt and hotel booking
tables are for demos. Set GEMINI_API_KEY to enable Gemini.
"""


def test_readme_does_not_get_italy_or_receipt():
    info = interpret_place(README_SNIPPET, path_name="README.md")
    assert info.country is None
    assert info.city is None
    assert "receipt" not in info.roles
    assert "booking" not in info.roles
    assert "hotel" not in info.roles


def test_real_receipt_still_tagged():
    text = "INVOICE\nVAT No 123\nTotal due 42.00 EUR\nHotel bill Florence"
    info = interpret_place(text, path_name="florence_hotel_receipt.pdf")
    assert "receipt" in info.roles
    assert info.country == "Italy" or info.city


def test_gateway_comparison_not_receipt():
    text = "Payment gateway comparison\nVendor pricing API benchmark\nFee 2.50 USD"
    info = interpret_place(text, path_name="Travel_Deal_Payment_Gateway_Comparison.docx")
    assert "receipt" not in info.roles
    assert "memo" not in info.roles


def test_skip_project_readme():
    root = Path(__file__).resolve().parents[1]
    assert should_skip_index(root / "README.md", explicit=True)
    assert should_skip_index(root / "local_rag" / "place.py", explicit=False)


if __name__ == "__main__":
    test_readme_does_not_get_italy_or_receipt()
    test_real_receipt_still_tagged()
    test_gateway_comparison_not_receipt()
    test_skip_project_readme()
    print("ok")
