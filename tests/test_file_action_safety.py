"""Exercise confirmed file operations through the API, on temporary files only."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from local_rag import file_actions, server
from local_rag.crawl.config import CrawlConfig


class FileActionSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'original.txt'
        self.source.write_text('preserve this')
        self.sid = self.id()
        self.patches = [
            patch('local_rag.server.load_permissions', return_value={'file_modify': True}),
            patch('local_rag.file_actions.can_modify_files', return_value=True),
            patch('local_rag.crawl.config.load_crawl_config', return_value=CrawlConfig(authorized_roots=[str(self.root)])),
            patch('local_rag.path_access.store.connect'),
            patch('local_rag.file_actions.store.move_file_path'),
        ]
        for p in self.patches:
            p.start()
        # No indexed paths; authorization comes only from this temporary root.
        file_actions.store.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None

    def tearDown(self):
        file_actions.clear_pending(self.sid)
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def request(self, items=None, confirm=False):
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
                return await client.post('/api/files/rename', json={
                    'session_id': self.sid, 'items': items or [], 'confirm': confirm})
        return asyncio.run(send())

    def op(self, name='renamed.txt', **extra):
        return {'path': str(self.source), 'new_name': name, **extra}

    def test_confirmation_requires_preview(self):
        self.assertEqual(self.request([self.op()], True).status_code, 409)
        self.assertTrue(self.source.exists())

    def test_confirmation_cannot_replace_preview(self):
        self.assertEqual(self.request([self.op()]).status_code, 200)
        self.assertEqual(self.request([self.op('other.txt')], True).status_code, 409)
        self.assertTrue(self.source.exists())

    def test_preview_confirm_and_index_sync(self):
        self.assertEqual(self.request([self.op()]).status_code, 200)
        response = self.request(confirm=True)
        self.assertTrue(response.json()['ok'], response.text)
        self.assertEqual((self.root / 'renamed.txt').read_text(), 'preserve this')
        file_actions.store.move_file_path.assert_called_once()
        self.assertEqual(self.request(confirm=True).status_code, 400)

    def test_changed_symlink_destination_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            dest = self.root / 'target'
            dest.mkdir()
            self.request([self.op(action='move', dest_dir=str(dest))])
            dest.rmdir()
            dest.symlink_to(outside, target_is_directory=True)
            self.assertEqual(self.request(confirm=True).status_code, 403)
            self.assertTrue(self.source.exists())
            self.assertFalse((Path(outside) / self.source.name).exists())

    def test_unknown_action_does_not_rename(self):
        result = file_actions.apply_renames([file_actions.RenameOp(str(self.source), self.source.name, 'changed.txt', action='delete')])
        self.assertFalse(result['ok'])
        self.assertTrue(self.source.exists())

    def test_dangling_symlink_is_not_overwritten(self):
        dest = self.root / 'renamed.txt'
        dest.symlink_to(self.root / 'absent.txt')
        preview = self.request([self.op()])
        self.assertFalse(preview.json()['ok'])
        self.assertTrue(preview.json()['conflicts'])
        self.assertEqual(self.request(confirm=True).status_code, 400)
        self.assertTrue(dest.is_symlink())
        self.assertTrue(self.source.exists())

    def test_chat_apply_rejects_unapproved_source(self):
        with tempfile.TemporaryDirectory() as outside:
            source = Path(outside) / 'private.txt'
            source.write_text('private')
            result = file_actions.apply_renames([file_actions.RenameOp(str(source), source.name, 'changed.txt')])
            self.assertFalse(result['ok'])
            self.assertTrue(source.exists())
