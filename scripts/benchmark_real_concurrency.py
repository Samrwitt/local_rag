"""Concurrent real-corpus indexing on authorized temporary copies; aggregate output.

Private source paths/text never appear in results. Interactive controls use public
fixtures. Pause/cancel/restart are included in measured effective throughput.
"""
from __future__ import annotations
import asyncio
from collections import Counter
import json
import hashlib
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import tempfile
import threading
import time
from unittest.mock import patch
import httpx


def stats(values):
    return {'samples':len(values),'median_ms':round(statistics.median(values),3) if values else None,
            'p95_ms':round(sorted(values)[math.ceil(.95*len(values))-1],3) if values else None}


def select_sources(store,limit=200):
    from local_rag.path_access import authorized_local_path
    selected=[];total_bytes=0;repo=Path(__file__).resolve().parents[1]
    targets={'text':100,'docx':30,'pdf':30,'pptx':15,'xlsx':15,'image':10}
    with store.connect() as conn:
        for kind,maximum in targets.items():
            count=0
            for row in conn.execute("SELECT path,kind,size FROM files WHERE kind=? AND chars BETWEEN 100 AND 8000 AND size BETWEEN 1 AND 1500000 AND status NOT IN ('missing','error')",(kind,)):
                source=Path(row['path'])
                if repo in source.parents or not source.is_file():continue
                if kind=='text' and source.suffix.lower() not in {'.txt','.md','.rst','.log'}:continue
                if any(word in source.name.casefold() for word in ('credential','secret','token','.env')):continue
                if total_bytes+int(row['size'] or 0)>50000000:continue
                try:authorized_local_path(str(source))
                except Exception:continue
                selected.append(dict(row));total_bytes+=int(row['size'] or 0);count+=1
                if count>=maximum or len(selected)>=limit:break
    if len(selected)<50:raise RuntimeError('Fewer than 50 eligible authorized real files; substantial benchmark not attempted')
    return selected,total_bytes


def main():
    from local_rag import store,server
    from local_rag.store import sqlite_store
    from local_rag.crawl.config import CrawlConfig
    from local_rag.pipeline import index_paths
    selected,original_bytes=select_sources(store)
    with tempfile.TemporaryDirectory(prefix='shelf_real_concurrency_') as folder:
        root=Path(folder);os.environ['SHELF_CONFIG_DIR']=str(root/'config');copies=[];content_hashes=set()
        for i,item in enumerate(selected):
            path=root/f"{item['kind']}-{i:04d}{Path(item['path']).suffix.lower()}";shutil.copyfile(item['path'],path);copies.append(path)
            with path.open('rb') as stream:content_hashes.add(hashlib.file_digest(stream,'sha256').hexdigest())
        control=root/'interactive-control.md';shutil.copyfile(Path(__file__).resolve().parents[1]/'workflow/MODEL_STACK.md',control)
        factual=root/'interactive-fact.txt';factual.write_text('Session code: CHECK-829\nReview state: complete')
        scores=root/'interactive-scores.csv';scores.write_text('Score\n3\n7\n11\n')
        with patch.object(sqlite_store,'INDEX_PATH',root/'index.sqlite'),patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(root)])),patch('local_rag.pipeline.PROCESS_BATCH_SIZE',2):
            seed=index_paths([control,factual,scores]);chats={}
            for label,path in [('search',control),('written',factual),('analysis',scores)]:
                chat=store.create_chat(title='Public concurrency '+label);store.attach_paths(chat['id'],[str(path)]);chats[label]=chat['id']
            progress=[];outcome={}
            def callback(value):
                clean={key:value.get(key,0) for key in ('processed','registered','pending','failed','unchanged','searchable')}
                progress.append((time.monotonic(),clean))
                with server._job_lock:server._job.update(state='running',progress=dict(value))
            def reset():
                with server._job_lock:server._job.update(state='running',pause=False,cancel=False)
            def worker(label):
                try:outcome[label]=index_paths(copies,should_cancel=server._should_cancel_job,on_progress=callback)
                except Exception as exc:outcome[label]={'error_type':type(exc).__name__}
            async def control_job(action):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    response=await client.post('/api/index/'+action)
                    if response.status_code!=200 or not response.json().get('ok'):raise RuntimeError('Index control failed: '+action)
                    return response.json()
            async def queries(repeats,delay=0):
                times={key:[] for key in ('search','written','analysis','navigation')};correct=Counter();observed_progress=[]
                questions={'search':'find interactive-control.md','written':'What is the session code?','analysis':'total Score across all files'}
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    for _ in range(repeats):
                        for label in times:
                            start=time.perf_counter()
                            if label=='navigation':response=await client.get('/api/library',params={'chat_id':chats['search']})
                            else:response=await client.post('/api/query',json={'question':questions[label],'chat_id':chats[label],'mode':'local'})
                            times[label].append((time.perf_counter()-start)*1000);body=response.json()
                            if label=='search':ok=any(source.get('path')==str(control) for source in body.get('sources',[]))
                            elif label=='written':ok='CHECK-829' in body.get('answer','') and body.get('grounding',{}).get('valid')
                            elif label=='analysis':ok=bool(body.get('results')) and body['results'][0].get('sum')=='21'
                            else:ok=response.status_code==200 and body.get('total')==1
                            correct[label]+=int(bool(ok) and response.status_code==200)
                        job=(await client.get('/api/job')).json();observed_progress.append(job.get('progress',{}).get('processed',0))
                        if delay:await asyncio.sleep(delay)
                return {label:{**stats(values),'correct':correct[label]} for label,values in times.items()},observed_progress
            idle,_=asyncio.run(queries(20))
            started=time.monotonic();cpu=time.process_time();reset();thread=threading.Thread(target=worker,args=('first_job',),daemon=True);thread.start()
            active,api_progress=asyncio.run(queries(20,.1))
            pause_started=time.monotonic();asyncio.run(control_job('pause'));paused,_=asyncio.run(queries(20));pause_seconds=time.monotonic()-pause_started
            before=max((item['processed'] for _,item in progress),default=0);asyncio.run(control_job('resume'))
            deadline=time.monotonic()+15
            while thread.is_alive() and time.monotonic()<deadline and max((item['processed'] for _,item in progress),default=0)<=before:time.sleep(.05)
            resumed=max((item['processed'] for _,item in progress),default=0)>before
            cancel_start=time.monotonic();asyncio.run(control_job('cancel'));thread.join(timeout=90);cancel_seconds=time.monotonic()-cancel_start
            if thread.is_alive():raise RuntimeError('Real indexing did not stop after current file; benchmark incomplete')
            reset();second=threading.Thread(target=worker,args=('incremental_restart',),daemon=True);second.start()
            restart_start=time.monotonic();deadline=restart_start+240
            while second.is_alive() and time.monotonic()<deadline:second.join(timeout=.5)
            timed_out=second.is_alive()
            if timed_out:
                asyncio.run(control_job('cancel'));second.join(timeout=90)
                if second.is_alive():raise RuntimeError('Incremental restart still active after cancellation')
            elapsed=time.monotonic()-started;cpu_used=time.process_time()-cpu
            with server._job_lock:server._job.update(state='done',pause=False,cancel=False)
            with store.connect() as conn:
                chunks=conn.execute('SELECT COUNT(*) FROM chunks WHERE path IN (SELECT value FROM json_each(?))',(json.dumps([str(path) for path in copies]),)).fetchone()[0]
                indexed_paths=conn.execute('SELECT COUNT(DISTINCT path) FROM chunks WHERE path IN (SELECT value FROM json_each(?))',(json.dumps([str(path) for path in copies]),)).fetchone()[0]
            print(json.dumps({'selected_files':len(copies),'distinct_file_contents':len(content_hashes),'selected_kinds':dict(Counter(item['kind'] for item in selected)),'copied_bytes':original_bytes,
                'seed':seed,'idle':idle,'active_indexing':active,'paused_indexing':paused,'resume_made_progress':resumed,
                'cancel_join_seconds':round(cancel_seconds,3),'intentional_pause_seconds':round(pause_seconds,3),'jobs':outcome,
                'incremental_restart_timed_out':timed_out,'native_indexed_paths':indexed_paths,'native_chunks':chunks,'progress_callbacks':len(progress),
                'api_progress_observed':bool(api_progress) and max(api_progress)>0,'workload_seconds':round(elapsed,3),
                'effective_files_per_second':round(indexed_paths/elapsed,3),'process_cpu_seconds':round(cpu_used,3),
                'process_cpu_percent_one_core':round(cpu_used/elapsed*100,1),'peak_python_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                'limitations':'Authorized private originals copied read-only; aggregate output only. Effective throughput includes interactive requests, pause, cancellation and incremental restart. Process CPU/RSS exclude an external model runtime. No human UI responsiveness or OCR ground truth claim.'},indent=2))


if __name__=='__main__':main()
