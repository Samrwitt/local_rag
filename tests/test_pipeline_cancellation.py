"""Parallel cancellation counts work that really completed and drains active writes."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from local_rag import store,pipeline


class PipelineCancellationTests(unittest.TestCase):
    def test_both_inflight_results_accounted_when_cancel_requested(self):
        with tempfile.TemporaryDirectory() as folder,patch('local_rag.store.sqlite_store.INDEX_PATH',Path(folder)/'index.sqlite'):
            root=Path(folder);items=[]
            for name in ('first.txt','second.txt'):
                path=root/name;path.write_text('actual small file');store.register_stub({'path':str(path),'name':name,'kind':'text','status':'active'});items.append(SimpleNamespace(path=path,size=path.stat().st_size,kind='text'))
            started=threading.Barrier(2);cancel=threading.Event()
            def write(path,fp):
                started.wait(timeout=5)
                if path.name=='first.txt':cancel.set()
                else:time.sleep(.03)
                store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
                with store.connect() as conn:conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),'actually indexed','text'));conn.commit()
            counters=pipeline._empty_counters();counters['discovered']=2
            with patch('local_rag.pipeline._index_one',side_effect=write),patch('local_rag.ops.interactive.effective_process_workers',return_value=2),patch('local_rag.ops.interactive.wait_while_interactive'):
                actual=pipeline._process_batch(items,counters,emit=lambda _:None,progress=lambda _:None,cancelled=cancel.is_set)
            with store.connect() as conn:committed=conn.execute('SELECT COUNT(DISTINCT path) FROM chunks').fetchone()[0]
            self.assertEqual(actual,committed)
            self.assertEqual(actual,2)
            self.assertEqual(counters['processed'],2)
            self.assertEqual(counters['pending'],0)

    def test_soft_threshold_reports_actual_result_before_returning(self):
        with tempfile.TemporaryDirectory() as folder,patch('local_rag.store.sqlite_store.INDEX_PATH',Path(folder)/'index.sqlite'):
            root=Path(folder);items=[];finished=[]
            for name in ('a.txt','b.txt'):
                path=root/name;path.write_text('small text');store.register_stub({'path':str(path),'name':name,'kind':'text','status':'active'});items.append(SimpleNamespace(path=path,size=10,kind='text'))
            def complete(path,fp):time.sleep(.03);finished.append(path)
            counters=pipeline._empty_counters();counters['discovered']=2
            with patch('local_rag.pipeline._index_one',side_effect=complete),patch('local_rag.pipeline.PROCESS_TIMEOUT_S',.001),patch('local_rag.ops.interactive.effective_process_workers',return_value=2),patch('local_rag.ops.interactive.wait_while_interactive'):
                indexed=pipeline._process_batch(items,counters,emit=lambda _:None,progress=lambda _:None,cancelled=lambda:False)
            self.assertEqual(indexed,2);self.assertEqual(len(finished),2);self.assertEqual(counters['failed'],0)
