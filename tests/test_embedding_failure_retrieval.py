"""Search must remain usable with missing, failed, or incompatible embeddings."""
import tempfile
import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from local_rag import store, vector_index
from local_rag.preprocess import prepare_query
from local_rag.retrieval.verified import _doc_candidates


class EmbeddingFailureRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_patch = patch('local_rag.store.sqlite_store.INDEX_PATH', self.root / 'index.sqlite')
        self.db_patch.start()
        vector_index.invalidate()
        self.path = str(self.root / 'maintenance_record.txt')
        Path(self.path).write_text('Inspection interval is 47 days. Replacement code ZX-731.')
        store.register_stub({'path': self.path, 'name': Path(self.path).name, 'kind': 'text', 'status': 'active'})
        with store.connect() as conn:
            conn.execute('INSERT INTO chunks(path, ordinal, text, kind, vector) VALUES (?, 0, ?, ?, NULL)',
                         (self.path, Path(self.path).read_text(), 'text'))
            conn.commit()

    def tearDown(self):
        vector_index.invalidate()
        self.db_patch.stop()
        self.tmp.cleanup()

    def candidates(self, question, allowed=None):
        with patch('local_rag.embedder.embed_query', side_effect=RuntimeError('model unavailable')):
            return _doc_candidates(question, prepare_query(question), 8, allowed_paths=allowed)

    def test_filename_without_vectors_or_model(self):
        _, _, legacy, _, metadata = self.candidates('find maintenance_record.txt')
        self.assertTrue(legacy)
        self.assertEqual(metadata[legacy[0][0]]['path'], self.path)

    def test_explicit_filename_ignores_appended_conversation_label(self):
        question = 'find maintenance_record.txt'
        resolved = question + ' [referring to maintenance_record.txt]'
        with patch('local_rag.embedder.embed_query', side_effect=AssertionError('exact lookup must not embed')):
            _, _, legacy, _, metadata = _doc_candidates(resolved, prepare_query(resolved), 8, original_question=question)
        self.assertEqual([metadata[key]['path'] for key, _ in legacy], [self.path])

    def test_written_content_without_vectors_or_model(self):
        _, lexical, _, _, metadata = self.candidates('What is the inspection interval?')
        self.assertTrue(lexical)
        self.assertIn('47 days', metadata[lexical[0][0]]['text'])

    def test_scope_still_enforced_during_failure(self):
        self.assertTrue(all(not part for part in self.candidates('inspection', allowed=set())))

    def test_legacy_search_without_vectors(self):
        hits = store.search('maintenance_record.txt', None)
        self.assertTrue(hits)
        self.assertEqual(hits[0]['path'], self.path)

    def test_model_failure_with_existing_vector(self):
        with store.connect() as conn:
            conn.execute('UPDATE chunks SET vector=?', (np.ones(384, dtype=np.float32).tobytes(),))
            conn.commit()
        _, lexical, legacy, _, _ = self.candidates('maintenance_record.txt inspection')
        self.assertTrue(lexical)
        self.assertTrue(legacy)

    def test_dimension_mismatch_keeps_lexical_results(self):
        with store.connect() as conn:
            conn.execute('UPDATE chunks SET vector=?', (np.ones(384, dtype=np.float32).tobytes(),))
            conn.commit()
        with patch('local_rag.embedder.embed_query', return_value=np.ones(128, dtype=np.float32)):
            _, lexical, legacy, _, _ = _doc_candidates('maintenance_record.txt inspection', prepare_query('maintenance_record.txt inspection'), 8)
        self.assertTrue(lexical)
        self.assertTrue(legacy)

    def test_query_api_returns_source_when_embedding_fails(self):
        import httpx
        from local_rag import server

        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
                return await client.post('/api/query', json={'question': 'find maintenance_record.txt', 'mode': 'local'})

        with patch('local_rag.embedder.embed_query', side_effect=RuntimeError('model unavailable')), patch(
            'local_rag.kb.dense_vectors', return_value=np.zeros((0, 384))), patch(
            'local_rag.server.get_ai_status', return_value={'reachable': False}), patch.dict(
            'os.environ', {'SHELF_ENABLE_QWEN_RERANK': '0'}):
            response = asyncio.run(send())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn(self.path, [source['path'] for source in response.json()['sources']])

    def test_mixed_and_corrupt_vectors_preserve_lexical_search(self):
        with store.connect() as conn:
            conn.execute('UPDATE chunks SET vector=?', (np.ones(384, dtype=np.float32).tobytes(),))
            for ordinal, blob in [(1, np.ones(128, dtype=np.float32).tobytes()), (2, b'bad')]:
                conn.execute('INSERT INTO chunks(path, ordinal, text, kind, vector) VALUES (?, ?, ?, ?, ?)',
                             (self.path, ordinal, 'inspection record', 'text', blob))
            conn.commit()
        with patch('local_rag.embedder.embed_query', return_value=np.ones(384, dtype=np.float32)):
            _, lexical, legacy, _, metadata = _doc_candidates('maintenance_record.txt inspection', prepare_query('maintenance_record.txt inspection'), 8)
        self.assertTrue(lexical)
        self.assertTrue(legacy)
        self.assertEqual(len(metadata), 3)

    def test_single_attached_file_factual_answer_without_model(self):
        import asyncio
        import httpx
        from local_rag import server
        chat=store.create_chat(title='Known document')
        store.attach_paths(chat['id'],[self.path])
        async def ask(question):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                return await client.post('/api/query',json={'chat_id':chat['id'],'question':question,'mode':'local'})
        with patch('local_rag.embedder.embed_query',side_effect=RuntimeError('unavailable')),patch.dict('os.environ',{'SHELF_ENABLE_QWEN_RERANK':'0'}):
            response=asyncio.run(ask('What is the replacement code?'))
            missing=asyncio.run(ask('What is the nonexistent reference code?'))
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn('ZX-731',response.json()['answer'])
        self.assertEqual(response.json()['llm_skipped'],'indexed_content_extraction')
        self.assertTrue(missing.json()['abstained'])
        self.assertIn('verify',missing.json()['answer'])
        self.assertNotIn('ZX-731',missing.json()['answer'])
        self.assertEqual(missing.json()['sources'],[])
        self.assertLess(len(missing.json()['answer']),120)
