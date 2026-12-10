"""Rename / move / mkdir planning and apply (temp dirs only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_rag.file_actions import RenameOp, apply_renames, plan_renames


class TestFileActionsOrg(unittest.TestCase):
    def test_plan_mkdir(self):
        ops = plan_renames('create folder ShelfTestOrg in /tmp')
        self.assertTrue(ops)
        self.assertEqual(ops[0].action, "mkdir")
        self.assertTrue(ops[0].dest_dir.endswith("ShelfTestOrg"))

    def test_plan_move_uses_indexed_file(self):
        files = [
            {
                "path": "/tmp/demo/passport.jpg",
                "name": "passport.jpg",
            }
        ]
        with mock.patch("local_rag.file_actions._indexed_files", return_value=files):
            ops = plan_renames("move passport.jpg to Archive")
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0].action, "move")
        self.assertEqual(ops[0].old_name, "passport.jpg")
        self.assertIn("Archive", ops[0].dest_dir)

    def test_apply_mkdir_and_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "note.txt"
            src.write_text("hello", encoding="utf-8")
            dest_dir = root / "Sorted"
            ops = [
                RenameOp(
                    path=str(root),
                    old_name=root.name,
                    new_name="Sorted",
                    action="mkdir",
                    dest_dir=str(dest_dir),
                ),
                RenameOp(
                    path=str(src),
                    old_name="note.txt",
                    new_name="note.txt",
                    action="move",
                    dest_dir=str(dest_dir),
                ),
            ]
            from local_rag.crawl.config import CrawlConfig
            with mock.patch("local_rag.file_actions.can_modify_files", return_value=True), mock.patch(
                "local_rag.crawl.config.load_crawl_config",
                return_value=CrawlConfig(authorized_roots=[str(root)]),
            ):
                with mock.patch("local_rag.file_actions.store.move_file_path"):
                    result = apply_renames(ops)
            self.assertTrue(result["ok"], result)
            self.assertTrue(dest_dir.is_dir())
            self.assertTrue((dest_dir / "note.txt").is_file())
            self.assertFalse(src.exists())


if __name__ == "__main__":
    unittest.main()
