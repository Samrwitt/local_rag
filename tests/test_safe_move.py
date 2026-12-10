"""Destination conflicts cannot overwrite data even after preview/revalidation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from local_rag.safe_move import rename_no_replace
from local_rag import file_actions
from local_rag.crawl.config import CrawlConfig


class SafeMoveTests(unittest.TestCase):
    def test_atomic_conflict_and_success(self):
        with tempfile.TemporaryDirectory() as folder:
            source, dest = Path(folder) / 'source', Path(folder) / 'dest'
            source.write_bytes(b'original')
            dest.write_bytes(b'other')
            with self.assertRaises(FileExistsError):
                rename_no_replace(source, dest)
            self.assertEqual(source.read_bytes(), b'original')
            self.assertEqual(dest.read_bytes(), b'other')
            dest.unlink()
            rename_no_replace(source, dest)
            self.assertFalse(source.exists())
            self.assertEqual(dest.read_bytes(), b'original')

    def test_conflict_created_after_validation_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, dest = root / 'source.txt', root / 'dest.txt'
            source.write_text('original')
            def concurrent_creation(src, dst):
                dst.write_text('concurrent content')
                rename_no_replace(src, dst)
            with patch('local_rag.file_actions.can_modify_files', return_value=True), patch(
                'local_rag.crawl.config.load_crawl_config', return_value=CrawlConfig(authorized_roots=[folder])
            ), patch('local_rag.path_access.store.connect') as connect, patch(
                'local_rag.file_actions.rename_no_replace', side_effect=concurrent_creation
            ), patch('local_rag.file_actions.store.move_file_path') as sync:
                connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
                result = file_actions.apply_renames([file_actions.RenameOp(str(source), source.name, dest.name)])
            self.assertFalse(result['ok'])
            self.assertEqual(source.read_text(), 'original')
            self.assertEqual(dest.read_text(), 'concurrent content')
            sync.assert_not_called()
