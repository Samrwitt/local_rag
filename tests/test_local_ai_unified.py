"""Tests for unified multimodal local AI routing (no model download required)."""

from __future__ import annotations

import unittest

from local_rag.ai_tools import execute_tool
from local_rag.local_ai import needs_multimodal, selected_model


class TestLocalAiRouting(unittest.TestCase):
    def test_skip_filename_and_count(self):
        self.assertFalse(needs_multimodal("How many PDF files are indexed?"))
        self.assertFalse(needs_multimodal("Calculate 12 * 4"))
        self.assertFalse(
            needs_multimodal(
                "show files named passport",
                {"intent": "file_metadata", "stages": {"file_metadata": True}},
            )
        )

    def test_allow_deep_questions(self):
        self.assertTrue(needs_multimodal("Summarize the contract in plain English"))
        self.assertTrue(
            needs_multimodal(
                "What does this scanned letter say?",
                {"intent": "file_content", "stages": {"file_content": True}},
            )
        )

    def test_selected_model_prefers_qwen35(self):
        mid = selected_model(None, ["qwen3:4b-instruct", "qwen3.5:0.8b", "qwen3.5:2b"])
        self.assertEqual(mid, "qwen3.5:0.8b")

    def test_calculate_tool(self):
        self.assertEqual(execute_tool("calculate", {"expression": "7*8+2"}), "58")
        self.assertIn("error", execute_tool("calculate", {"expression": "__import__('os')"}))

    def test_unknown_tool_rejected(self):
        self.assertIn("unknown tool", execute_tool("rm_rf", {}))


if __name__ == "__main__":
    unittest.main()
