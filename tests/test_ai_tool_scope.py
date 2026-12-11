"""Model tool calls cannot widen the current chat's file scope."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from local_rag import store
from local_rag.ai_tools import scoped_tool_executor, execute_tool


class AiToolScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_patch = patch('local_rag.store.sqlite_store.INDEX_PATH', self.root / 'index.sqlite')
        self.db_patch.start()
        self.allowed = self.root / 'attached' / 'notes.txt'
        self.private = self.root / 'private' / 'notes.txt'
        for path, text in ((self.private, 'PRIVATE-MARKER'), (self.allowed, 'ATTACHED-MARKER')):
            store.register_stub({'path': str(path), 'name': path.name, 'kind': 'image', 'status': 'active'})
            with store.connect() as conn:
                conn.execute('INSERT INTO chunks(path, ordinal, text, kind) VALUES (?, 0, ?, ?)', (str(path), text, 'image'))
                conn.commit()
        self.run_tool = scoped_tool_executor({str(self.allowed)})

    def tearDown(self):
        self.db_patch.stop()
        self.tmp.cleanup()

    def test_document_name_resolution_scoped_before_limit(self):
        result = self.run_tool('document_retrieve', {'path': 'notes.txt'})
        self.assertIn('ATTACHED-MARKER', result)
        self.assertNotIn('PRIVATE-MARKER', result)

    def test_explicit_private_path_denied(self):
        result = self.run_tool('document_retrieve', {'path': str(self.private)})
        self.assertNotIn('PRIVATE-MARKER', result)
        # A fuzzy filename fallback may return the attached document, never private text.

    def test_metadata_scoped(self):
        result = self.run_tool('metadata_filter', {})
        self.assertEqual(result.count('notes.txt'), 1)

    def test_image_uses_existing_enrichment_schema_and_scope(self):
        result = self.run_tool('image_inspect', {'path': 'notes.txt'})
        self.assertIn('ATTACHED-MARKER', result)
        self.assertNotIn('PRIVATE-MARKER', result)
        self.assertNotIn('error', result)

    def test_empty_scope_returns_no_records(self):
        run = scoped_tool_executor(set())
        for name, args in [('document_retrieve', {'path': 'notes.txt'}), ('image_inspect', {'path': 'notes.txt'}), ('metadata_filter', {})]:
            result = run(name, args)
            self.assertNotIn('ATTACHED-MARKER', result)
            self.assertNotIn('PRIVATE-MARKER', result)
            self.assertNotIn('1. notes.txt', result)

    def test_model_cannot_override_scope(self):
        result = self.run_tool('document_retrieve', {'path': 'notes.txt', 'allowed_paths': [str(self.private)]})
        self.assertIn('ATTACHED-MARKER', result)
        self.assertNotIn('PRIVATE-MARKER', result)

    def test_search_receives_scope_and_context_resets(self):
        with patch('local_rag.retrieval.verified.retrieve_verified', return_value={'sources': []}) as retrieve:
            self.run_tool('file_search', {'query': 'notes'})
            self.assertEqual(retrieve.call_args.kwargs['allowed_paths'], frozenset({str(self.allowed)}))
            execute_tool('file_search', {'query': 'notes'})
            self.assertIsNone(retrieve.call_args.kwargs['allowed_paths'])

    def test_model_cannot_invent_record_deduplication(self):
        result={'coverage':{},'complete':True,'results':[],'answer':'checked','calculated':True}
        with patch('local_rag.collection_analysis.analyze',return_value=result) as analyze:
            run=scoped_tool_executor({str(self.allowed)},question='average Score across all files')
            run('collection_analysis',{'operation':'mean','field':'Score','record_keys':['Student']})
            self.assertEqual(analyze.call_args.args[0].record_keys,[])
            run=scoped_tool_executor({str(self.allowed)},question='average Score, deduplicate by Student')
            run('collection_analysis',{'operation':'mean','field':'Score','record_keys':['Student']})
            self.assertEqual(analyze.call_args.args[0].record_keys,['Student'])
