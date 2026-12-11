"""Reusable lexical preprocessing preserves ranking, scope and invalidation."""
import unittest
from unittest.mock import patch
import numpy as np
from local_rag.lexical import BM25Index
from local_rag.vector_index import DenseIndex


class LexicalCacheTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {'id': 1, 'path': '/attached/notes.txt', 'text': 'inspection interval 47 days'},
            {'id': 2, 'path': '/private/notes.txt', 'text': 'private inspection interval 20 days'},
        ]
        self.index = DenseIndex([], self.rows, np.zeros((0, 384)))

    def test_same_snapshot_reuses_build(self):
        with patch.object(BM25Index, 'build', autospec=True, wraps=BM25Index.build) as build:
            first = self.index.lexical_index(self.rows)
            second = self.index.lexical_index(self.rows)
            self.assertIs(first, second)
            self.assertEqual(build.call_count, 1)

    def test_scope_change_rebuilds_without_leaking(self):
        all_index = self.index.lexical_index(self.rows)
        scoped = self.index.lexical_index(self.rows[:1], {'/attached/notes.txt'})
        self.assertIsNot(all_index, scoped)
        self.assertEqual([hit[0] for hit in scoped.search(['inspection'], [], 10)], ['doc:1'])
        empty = self.index.lexical_index([], set())
        self.assertEqual(empty.search(['inspection'], [], 10), [])

    def test_new_snapshot_does_not_reuse_old_content(self):
        old = self.index.lexical_index(self.rows)
        new = DenseIndex([], [], np.zeros((0, 384)))
        fresh = new.lexical_index([])
        self.assertIsNot(old, fresh)
        self.assertEqual(fresh.search(['inspection'], [], 10), [])

    def test_cached_results_equal_fresh_build(self):
        from local_rag.lexical import LexDoc
        docs = [LexDoc(f"doc:{row['id']}", f"notes.txt\n{row['text']}", {}) for row in self.rows]
        fresh = BM25Index()
        fresh.build(docs)
        cached = self.index.lexical_index(self.rows)
        self.assertEqual(cached.search(['inspection', 'interval'], ['ins', 'ter'], 10),
                         fresh.search(['inspection', 'interval'], ['ins', 'ter'], 10))


class LexicalInvalidationTests(unittest.TestCase):
    def test_in_place_chunk_edit_invalidates_snapshot(self):
        import tempfile
        from pathlib import Path
        from local_rag import store, vector_index
        with tempfile.TemporaryDirectory() as folder, patch(
            'local_rag.store.sqlite_store.INDEX_PATH', Path(folder) / 'index.sqlite'
        ):
            vector_index.invalidate()
            with store.connect() as conn:
                conn.execute("INSERT INTO chunks(path, ordinal, text, kind) VALUES ('/note.txt', 0, 'oldmarker', 'text')")
                conn.commit()
            first = vector_index.get_index()
            self.assertTrue(first.lexical_index(first.rows).search(['oldmarker'], [], 10))
            with store.connect() as conn:
                conn.execute("UPDATE chunks SET text='newmarker'")
                conn.commit()
            second = vector_index.get_index()
            self.assertIsNot(first, second)
            self.assertFalse(second.lexical_index(second.rows).search(['oldmarker'], [], 10))
            self.assertTrue(second.lexical_index(second.rows).search(['newmarker'], [], 10))
            with store.connect() as conn:
                conn.execute('DELETE FROM chunks')
                conn.commit()
            self.assertEqual(len(vector_index.get_index().rows), 0)
            vector_index.invalidate()

    def test_scoped_snapshot_does_not_materialize_other_chat_rows(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from local_rag import store,vector_index
        with tempfile.TemporaryDirectory() as folder,patch('local_rag.store.sqlite_store.INDEX_PATH',Path(folder)/'index.sqlite'):
            with store.connect() as conn:
                for i in range(30):conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(f'/scope/{i}.txt',f'snapshot marker {i}','text'))
                conn.commit()
            vector_index.invalidate()
            chosen={'/scope/7.txt'}
            scoped=vector_index.get_index(allowed_paths=chosen)
            self.assertEqual([row['path'] for row in scoped.rows],list(chosen))
            self.assertIs(scoped,vector_index.get_index(allowed_paths=chosen))
            self.assertEqual(vector_index.get_index(allowed_paths=set()).rows,[])
            self.assertEqual(len(vector_index.get_index().rows),30)
            vector_index.invalidate()

    def test_legacy_snapshot_reuse_keeps_scores_and_scope_without_database_read(self):
        import numpy as np
        from unittest.mock import patch
        from local_rag import store
        rows=[{'id':i,'path':f'/source/{i}.txt','ordinal':0,'text':'calibration interval marker',
               'kind':'text','captured_at':None,'country':None,'city':None,'roles':None,'vector':None} for i in range(4)]
        with patch('local_rag.store.sqlite_store.connect') as connect:
            connect.return_value.__enter__.return_value.execute.return_value.fetchall.return_value=rows
            baseline=store.search('calibration interval',None,allowed_paths={'/source/2.txt'})
        with patch('local_rag.store.sqlite_store.connect',side_effect=AssertionError('snapshot must avoid SQL')):
            reused=store.search('calibration interval',None,allowed_paths={'/source/2.txt'},_snapshot_rows=rows)
        self.assertEqual(baseline,reused)
        self.assertEqual([row['path'] for row in reused],['/source/2.txt'])
