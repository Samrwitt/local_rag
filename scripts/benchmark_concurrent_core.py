"""Actual native extraction/MiniLM indexing with concurrent API requests on copies.

No original mutations or model downloads. One-file batches make overlap visible;
this is a small deterministic concurrency workload, not a large corpus benchmark.
"""
import asyncio
import json
import os
import resource
import statistics
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch
import httpx


def summary(values):
    ordered=sorted(values)
    return {'samples':len(values),'median_ms':round(statistics.median(values),3),
            'p95_ms':round(ordered[max(0,int(__import__('math').ceil(.95*len(values)))-1)],3)}


def main():
    from local_rag import server,store
    from local_rag.store import sqlite_store
    from local_rag.crawl.config import CrawlConfig
    from local_rag.pipeline import index_paths
    with tempfile.TemporaryDirectory(prefix='shelf_concurrent_real_') as folder:
        root=Path(folder);os.environ['SHELF_CONFIG_DIR']=str(root/'config')
        content=(Path(__file__).resolve().parents[1]/'workflow/MODEL_STACK.md').read_text()
        paths=[]
        for i in range(30):
            path=root/f'sample-{i}.md';path.write_text(content+f'\nVerification record {i}.\n');paths.append(path)
        with patch.object(sqlite_store,'INDEX_PATH',root/'index.sqlite'),patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(root)])),patch('local_rag.pipeline.PROCESS_BATCH_SIZE',1):
            seed=index_paths(paths[:6])
            results={};progress=[]
            with server._job_lock:
                server._job['cancel']=False;server._job['pause']=False
            should_cancel=server._should_cancel_job
            async def control(action):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    response=await client.post('/api/index/'+action)
                    if response.status_code!=200 or not response.json().get('ok'):raise RuntimeError('Control failed: '+action)
                    return response.json()
            def update(value):
                progress.append((time.monotonic(),dict(value)))
                with server._job_lock:
                    server._job['state']='running';server._job['progress']=dict(value)
            def worker():
                results['background']=index_paths(paths[6:],should_cancel=should_cancel,on_progress=update)
            async def requests(active=False):
                values=[];source_ok=0;stage_examples=[]
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    for i in range(20):
                        start=time.perf_counter()
                        response=await client.post('/api/query',json={'question':'find sample-0.md','mode':'local'})
                        values.append((time.perf_counter()-start)*1000)
                        source_ok+=int(response.status_code==200 and any(s.get('name')=='sample-0.md' for s in response.json().get('sources',[])))
                        if i in {0,19}:stage_examples.append(response.json().get('timings_ms',{}))
                        if active:await asyncio.sleep(.05)
                return {**summary(values),'source_correct':source_ok,'stage_examples_ms':stage_examples}
            idle=asyncio.run(requests())
            started=time.monotonic();cpu=time.process_time()
            thread=threading.Thread(target=worker);thread.start()
            active=asyncio.run(requests(True))
            asyncio.run(control('pause'));paused=asyncio.run(requests())
            processed_before_resume=max((p.get('processed',0) for _,p in progress),default=0)
            asyncio.run(control('resume'))
            resume_deadline=time.monotonic()+5
            while thread.is_alive() and time.monotonic()<resume_deadline and max((p.get('processed',0) for _,p in progress),default=0)<=processed_before_resume:time.sleep(.05)
            resumed=max((p.get('processed',0) for _,p in progress),default=0)>processed_before_resume
            cancel_started=time.monotonic();asyncio.run(control('cancel'));thread.join(timeout=15)
            cancel_latency=time.monotonic()-cancel_started
            elapsed=time.monotonic()-started;cpu_used=time.process_time()-cpu
            if thread.is_alive():raise RuntimeError('Index worker did not stop after cancellation')
            with server._job_lock:server._job['state']='done'
            unchanged=index_paths(paths[:6])
            print(json.dumps({'seed':seed,'idle':idle,'active_indexing':active,'paused_indexing':paused,
                'resume_made_progress':resumed,'cancel_join_seconds':round(cancel_latency,3),'background':results.get('background'),
                'progress_updates':len(progress),'processed_during_workload':max((p.get('processed',0) for _,p in progress),default=0),
                'workload_seconds':round(elapsed,3),'process_cpu_seconds':round(cpu_used,3),
                'process_cpu_percent_one_core':round(cpu_used/elapsed*100,1),
                'unchanged_reindex':unchanged,'peak_python_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                'limitations':'Small copied-document workload; batch=1; includes intentional pause and cancellation. Not OCR/model-answer concurrency or human responsiveness acceptance.'},indent=2))


if __name__=='__main__':main()
