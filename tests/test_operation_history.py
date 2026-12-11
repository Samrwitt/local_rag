"""Real temporary filesystem + real SQLite journal/index recovery and undo."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from local_rag import store
from local_rag.crawl.config import CrawlConfig
from local_rag.file_actions import RenameOp, apply_renames, plan_renames
from local_rag.operation_history import history, recover, undo


class OperationHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = [patch('local_rag.store.sqlite_store.INDEX_PATH', self.root / 'index.sqlite'),
                        patch('local_rag.crawl.config.load_crawl_config', return_value=CrawlConfig(authorized_roots=[str(self.root)])),
                        patch('local_rag.file_actions.can_modify_files', return_value=True)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def seed(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Controlled copy of actual repository documentation, not an original mutation.
        text = (Path(__file__).resolve().parents[1] / 'workflow/MODEL_STACK.md').read_text()
        path.write_text(text)
        store.register_stub({'path':str(path), 'name':path.name, 'kind':'text', 'status':'active'})
        with store.connect() as c:
            c.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)', (str(path),text,'text'))
            c.commit()
        return path

    def test_move_history_index_chat_and_undo(self):
        src = self.seed(self.root / 'original.md')
        chat = store.create_chat(title='Documents')
        store.attach_paths(chat['id'], [str(src)])
        result = apply_renames([RenameOp(str(src), src.name, 'renamed.md')])
        self.assertTrue(result['ok'], result)
        item = history()[0]
        self.assertEqual(item['state'], 'done')
        self.assertEqual(store.list_chat_paths(chat['id']), [str(self.root/'renamed.md')])
        with self.assertRaises(ValueError):
            undo(item['id'], confirm=True)
        self.assertTrue(undo(item['id'])['needs_confirm'])
        self.assertEqual(undo(item['id'], confirm=True)['state'], 'undone')
        self.assertTrue(src.exists())
        self.assertEqual(store.list_chat_paths(chat['id']), [str(src)])

    def test_folder_copy_and_safe_undo_preserves_original(self):
        src = self.root / 'Project'
        original = self.seed(src / 'sub' / 'notes.md')
        result = apply_renames([RenameOp(str(src), src.name, src.name, 'copy', str(self.root/'Archive'))])
        self.assertTrue(result['ok'], result)
        copied = self.root / 'Archive' / 'Project' / 'sub' / 'notes.md'
        self.assertEqual(copied.read_bytes(), original.read_bytes())
        self.assertIn(str(copied), [r['path'] for r in store.list_files()])
        item = history()[0]
        undo(item['id'])
        undone = undo(item['id'], confirm=True)
        self.assertTrue(original.exists())
        self.assertFalse(copied.exists())
        self.assertNotIn(str(copied), [r['path'] for r in store.list_files()])
        self.assertTrue((Path(undone['recovery_path'])/'sub'/'notes.md').exists())

    def test_changed_output_refuses_undo(self):
        src = self.seed(self.root / 'before.md')
        apply_renames([RenameOp(str(src),src.name,'after.md')])
        item = history()[0]
        (self.root/'after.md').write_text('new user edits')
        with self.assertRaises(ValueError):
            undo(item['id'])
        self.assertEqual((self.root/'after.md').read_text(), 'new user edits')

    def test_index_failure_is_recoverable(self):
        src = self.seed(self.root / 'before.md')
        with patch('local_rag.operation_history.sync_paths', side_effect=RuntimeError('interrupted indexing')):
            result = apply_renames([RenameOp(str(src), src.name, 'after.md')])
        self.assertFalse(result['ok'])
        self.assertEqual(history()[0]['state'], 'needs_recovery')
        self.assertTrue((self.root/'after.md').exists())
        self.assertEqual(recover()[0]['state'], 'done')
        self.assertIn(str(self.root/'after.md'), [r['path'] for r in store.list_files()])

    def test_folder_rename_syncs_descendant_chunks(self):
        folder = self.root/'Old'
        self.seed(folder/'nested'/'real.md')
        result = apply_renames([RenameOp(str(folder),folder.name,'New')])
        self.assertTrue(result['ok'], result)
        with store.connect() as c:
            paths = [r[0] for r in c.execute('SELECT path FROM chunks')]
        self.assertEqual(paths, [str(self.root/'New'/'nested'/'real.md')])

    def test_explicit_folder_copy_plan(self):
        src = self.root/'Folder'
        src.mkdir()
        ops = plan_renames(f'copy folder "{src}" to "{self.root / "Target"}"')
        self.assertEqual(ops[0].action, 'copy')

    def test_batch_arrangement_undo_uses_reverse_order(self):
        from local_rag.file_actions import handle_rename_query, clear_pending
        src = self.seed(self.root/'original.md')
        destdir = self.root/'Sorted'
        result = apply_renames([RenameOp(str(self.root),self.root.name,'Sorted','mkdir',str(destdir)),
                                RenameOp(str(src),src.name,src.name,'move',str(destdir))])
        self.assertTrue(result['ok'], result)
        preview = handle_rename_query('undo last arrangement',session_id='undo-test')
        self.assertTrue(preview['needs_confirm'], preview)
        result = handle_rename_query('yes',session_id='undo-test')
        self.assertFalse(result['abstained'],result)
        self.assertTrue(src.exists())
        self.assertFalse(destdir.exists())
        clear_pending('undo-test')

    def test_interrupted_undo_recovers_index(self):
        src = self.seed(self.root/'before.md')
        apply_renames([RenameOp(str(src),src.name,'after.md')])
        item = history()[0]
        undo(item['id'])
        with patch('local_rag.operation_history.sync_paths', side_effect=RuntimeError('interrupt')):
            with self.assertRaises(RuntimeError):
                undo(item['id'],confirm=True)
        self.assertTrue(src.exists())
        self.assertEqual(recover()[0]['state'],'undone')
        self.assertIn(str(src),[r['path'] for r in store.list_files()])

    def test_content_names_and_type_organization_use_actual_scope(self):
        first=self.seed(self.root/'unhelpful.md')
        second=self.seed(self.root/'second.txt')
        with store.connect() as conn:
            conn.execute('UPDATE chunks SET text=? WHERE path=?',('# Archive retention review\nDetails here.',str(first)))
            conn.commit()
        rows=store.list_files()
        names=plan_renames('rename these files based on content',files=rows)
        self.assertTrue(any(op.new_name=='archive_retention_review.md' for op in names))
        types=plan_renames('organize these files by type',files=rows)
        self.assertEqual({Path(op.dest_dir).name for op in types},{'MD','TXT'})
        self.assertTrue(apply_renames(types)['ok'])
        self.assertTrue((self.root/'MD'/'unhelpful.md').exists())
        self.assertTrue((self.root/'TXT'/'second.txt').exists())

    def test_unsupported_move_does_not_turn_into_rename(self):
        from unittest.mock import patch
        rows=[{'path':str(self.root/'Downloads'/'paper.txt'),'name':'paper.txt'}]
        with patch('local_rag.file_actions._indexed_files',return_value=rows):
            self.assertEqual(plan_renames('move all files from downloads into finance'),[])

    def test_conversation_cancel_clears_pending_plan(self):
        from local_rag.file_actions import set_pending,handle_rename_query,get_pending
        source=self.seed(self.root/'original.md')
        set_pending('cancel-test',[RenameOp(str(source),source.name,'renamed.md')])
        handle_rename_query('cancel',session_id='cancel-test')
        self.assertEqual(get_pending('cancel-test'),[])
        self.assertTrue(source.exists())

    def test_copy_undo_archive_does_not_block_undo_of_created_parent(self):
        source=self.seed(self.root/'original.md')
        from local_rag.operation_history import execute
        created=execute(RenameOp(str(self.root),self.root.name,'Archive','mkdir'))
        copied=execute(RenameOp(str(source),source.name,source.name,'copy',str(self.root/'Archive')))
        preview=undo(copied['id'])
        target=Path(preview['new_path'])
        self.assertNotIn(self.root/'Archive',target.parents)
        undo(copied['id'],confirm=True)
        self.assertEqual(target.read_bytes(),source.read_bytes())
        undo(created['id']);undo(created['id'],confirm=True)
        self.assertFalse((self.root/'Archive').exists())
        self.assertTrue(target.exists())

    def test_interrupted_copy_undo_recovers_recorded_archive_outside_created_parent(self):
        source=self.seed(self.root/'original.md')
        from local_rag.operation_history import execute
        execute(RenameOp(str(self.root),self.root.name,'Archive','mkdir'))
        copied=execute(RenameOp(str(source),source.name,source.name,'copy',str(self.root/'Archive')))
        preview=undo(copied['id'])
        with patch('local_rag.operation_history.unregister_owned_copy',side_effect=OSError('injected index interruption')):
            with self.assertRaises(OSError):undo(copied['id'],confirm=True)
        archived=Path(preview['new_path']);self.assertTrue(archived.exists())
        recovered=recover()
        item=next(item for item in recovered if item['id']==copied['id'])
        self.assertEqual(item['state'],'undone')
        self.assertEqual(item['recovery_path'],str(archived))
        self.assertEqual(archived.read_bytes(),source.read_bytes())
