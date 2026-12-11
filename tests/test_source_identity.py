"""Saved supporting sources remain the same file after rename/copy/path reuse."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx
from local_rag import store,server
from local_rag.crawl.config import CrawlConfig
from local_rag.file_actions import RenameOp
from local_rag.operation_history import execute,undo
from local_rag.provenance_ids import legacy_source_id


class SourceIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.patches=[patch('local_rag.store.sqlite_store.INDEX_PATH',self.root/'index.sqlite'),
                      patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(self.root)])),
                      patch('local_rag.embedder.embed_query',side_effect=RuntimeError('offline'))]
        for item in self.patches:item.start()
        self.source=self.root/'notes.txt';self.source.write_text('Controlled document.\nCalibration profile: low-power\n')
        self.register(self.source)
        self.chat=store.create_chat(title='Identity verification');store.attach_paths(self.chat['id'],[str(self.source)])
    def tearDown(self):
        for item in reversed(self.patches):item.stop()
        from local_rag.vector_index import invalidate
        invalidate();self.tmp.cleanup()
    def register(self,path):
        store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
        with store.connect() as conn:conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),path.read_text(),'text'));conn.commit()
    def request(self,method,path,**kwargs):
        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                return await client.request(method,path,**kwargs)
        return asyncio.run(run())
    def source_id(self):
        with store.connect() as conn:return conn.execute('SELECT source_uid FROM files WHERE path=?',(str(self.source),)).fetchone()[0]

    def test_factual_source_uid_survives_rename_and_old_path_reuse(self):
        first=self.request('POST','/api/query',json={'question':'What is the calibration profile?','chat_id':self.chat['id'],'mode':'local'})
        self.assertEqual(first.status_code,200,first.text);sid=first.json()['sources'][0]['source_id']
        self.assertEqual(sid,self.source_id())
        original=self.source.read_bytes();item=execute(RenameOp(str(self.source),self.source.name,'renamed.txt'))
        self.source.write_text('Foreign replacement with unrelated contents.');self.register(self.source)
        response=self.request('GET','/api/file',params={'path':str(self.source),'source_id':sid})
        self.assertEqual(response.status_code,200,response.text);self.assertEqual(response.content,original)
        second=self.request('POST','/api/query',json={'question':'What is the calibration profile?','chat_id':self.chat['id'],'mode':'local'}).json()
        self.assertEqual(second['sources'][0]['source_id'],sid)
        self.assertEqual(second['sources'][0]['name'],'renamed.txt')
        self.source.unlink()
        with self.assertRaises(ValueError):undo(item['id'])
        self.assertTrue((self.root/'renamed.txt').exists())
        # Remove only the test-owned replacement's stale registry entry.
        from local_rag.operation_history import unregister_owned_copy
        unregister_owned_copy(self.source)
        undo(item['id']);undo(item['id'],confirm=True)
        self.assertEqual(self.source_id(),sid)
        self.assertEqual(self.request('GET','/api/file',params={'source_id':sid}).content,original)

    def test_copy_gets_independent_identity_and_legacy_move_preserves_hash(self):
        sid=self.source_id();item=execute(RenameOp(str(self.source),self.source.name,self.source.name,'copy',str(self.root/'Copy')))
        with store.connect() as conn:copy_sid=conn.execute('SELECT source_uid FROM files WHERE path=?',(item['new_path'],)).fetchone()[0]
        self.assertNotEqual(sid,copy_sid)
        with store.connect() as conn:conn.execute('UPDATE files SET source_uid=NULL WHERE path=?',(str(self.source),));conn.commit()
        legacy=legacy_source_id(str(self.source));moved=execute(RenameOp(str(self.source),self.source.name,'legacy-renamed.txt'))
        response=self.request('GET','/api/source',params={'source_id':legacy,'path':str(self.source)})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['path'],moved['new_path'])

    def test_missing_identity_cannot_fall_back_to_unrelated_replacement(self):
        sid=self.source_id();moved=execute(RenameOp(str(self.source),self.source.name,'moved.txt'))
        store.mark_file_status(moved['new_path'],'missing')
        self.source.write_text('Unrelated new file.');self.register(self.source)
        response=self.request('GET','/api/file',params={'source_id':sid,'path':str(self.source)})
        self.assertEqual(response.status_code,404)
        self.assertEqual(self.request('GET','/api/file',params={'source_id':'invented','path':'/etc/passwd'}).status_code,404)

    def test_language_followup_does_not_replace_file_operation_confirmation(self):
        text='This is an English document for the project team. The review has been completed and the results are available for the next meeting.'
        self.source.write_text(text)
        with store.connect() as conn:conn.execute('UPDATE chunks SET text=? WHERE path=?',(text,str(self.source)));conn.commit()
        reply=self.request('POST','/api/query',json={'question':'What language is notes.txt written in?','chat_id':self.chat['id'],'mode':'local'})
        self.assertIn('English',reply.json()['answer'])
        with patch('local_rag.server.load_permissions',return_value={'file_modify':True}),patch('local_rag.file_actions.can_modify_files',return_value=True):
            preview=self.request('POST','/api/query',json={'question':f'rename "{self.source}" to "renamed.txt"','chat_id':self.chat['id'],'mode':'local'}).json()
        self.assertTrue(preview['needs_confirm'],preview)
        self.assertEqual(preview['rename_plan'][0]['new_name'],'renamed.txt')
        self.assertFalse(preview.get('needs_clarification',False))
        with patch('local_rag.server.load_permissions',return_value={'file_modify':True}),patch('local_rag.file_actions.can_modify_files',return_value=True):
            reserved=self.request('POST','/api/query',json={'question':f'rename \"{self.source}\" to \"total.txt\"','chat_id':self.chat['id'],'mode':'local'}).json()
        self.assertTrue(reserved['needs_confirm'],reserved)
        self.assertEqual(reserved['rename_plan'][0]['new_name'],'total.txt')
        from local_rag.file_actions import clear_pending
        clear_pending(self.chat['id'])
