"""Frozen public natural-prose API probes; no private paths/text in output.

Minimum aspects are reproducible checks, not semantic correctness judgments.
Use --split development while implementing; holdout only for the final frozen run.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import tempfile
import time
from unittest.mock import patch
import httpx


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['development','holdout','all'],default='development');ap.add_argument('--label',default='baseline');ap.add_argument('--base-url',default='http://127.0.0.1:11436');ap.add_argument('--legacy-selection',action='store_true');ap.add_argument('--real-documents',action='store_true');ap.add_argument('--dataset',type=Path);args=ap.parse_args()
    raw=(args.dataset or Path(__file__).resolve().parents[1]/'data/eval/generalization_v1.json').read_bytes();data=json.loads(raw)
    if args.real_documents:
        repo=Path(__file__).resolve().parents[1]
        data={'documents':{name:(repo/path).read_text() for name,path in [('testing.md','workflow/TESTING.md'),('models.md','workflow/MODEL_STACK.md')]},
              'cases':[
                  {'id':'real_acceptance','split':'holdout','files':['testing.md'],'question':'Explain how human review fits into acceptance testing. Is passing automated tests enough?',
                   'expected_all':['human'],'sources':['testing.md']},
                  {'id':'real_model_tradeoff','split':'holdout','files':['models.md'],'question':'Explain which text embedding model is preferred on this laptop and the practical resource constraint behind that choice.',
                   'expected_all':['MiniLM'],'expected_any':['RAM','memory','GiB'],'sources':['models.md']} ]}
        raw=json.dumps(data,sort_keys=True).encode()
    from local_rag import server,store,vector_index
    from local_rag.crawl.config import CrawlConfig
    with tempfile.TemporaryDirectory(prefix='shelf_general_public_') as folder:
        root=Path(folder);os.environ['SHELF_CONFIG_DIR']=str(root/'config')
        with patch('local_rag.store.sqlite_store.INDEX_PATH',root/'index.sqlite'),patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(root)])),patch('local_rag.server.get_ai_status',return_value={'reachable':True,'model_ready':True,'phase':'ready'}):
            vector_index.invalidate();paths={}
            for name,text in data['documents'].items():
                path=root/name;path.write_text(text);paths[name]=str(path)
                store.register_stub({'path':str(path),'name':name,'kind':'text','status':'active'})
                with store.connect() as conn:
                    conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),text,'text'));conn.commit()
            async def run():
                rows=[]
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    for case in data['cases']:
                        if args.split!='all' and args.split!=case['split']:continue
                        chat=store.create_chat(title='Public reasoning probe');store.attach_paths(chat['id'],[paths[n] for n in case['files']])
                        start=time.perf_counter();response=await client.post('/api/query',json={'question':case['question'],'chat_id':chat['id'],'mode':'ollama','llm_base_url':args.base_url,'llm_model':'qwen3.5:0.8b'})
                        body=response.json();answer=body.get('answer','');sources=sorted({s.get('name') for s in body.get('sources',[])})
                        checks={'http_ok':response.status_code==200,'source_set':sources==sorted(case['sources'])}
                        if case.get('abstain'):checks['abstain']=bool(body.get('abstained'))
                        else:
                            checks['minimum_aspects']=all(w.casefold() in answer.casefold() for w in case.get('expected_all',[])) and (not case.get('expected_any') or any(w.casefold() in answer.casefold() for w in case['expected_any']))
                            checks['not_abstained']=not bool(body.get('abstained'))
                        rows.append({'id':case['id'],'split':case['split'],'checks':checks,'passed':all(checks.values()),'seconds':round(time.perf_counter()-start,3),'answer':answer,'sources':sources,'claims':len(body.get('claims',[])),'grounding':body.get('grounding'),'failure':body.get('failure'),'execution':body.get('execution')})
                return rows
            work_started=time.perf_counter();cpu_started=time.process_time()
            if args.legacy_selection:
                from local_rag.grounding import answer_with_evidence
                from local_rag.content_inspect import enrich_hits_for_question
                def legacy(question,hits,**kwargs):
                    return answer_with_evidence(question,enrich_hits_for_question(question,hits,max_files=2),base_url=kwargs['base_url'],model=kwargs['model'])
                with patch('local_rag.question_execution.execute_question',side_effect=legacy):rows=asyncio.run(run())
            else:rows=asyncio.run(run())
            durations=sorted(r['seconds'] for r in rows)
            print(json.dumps({'label':args.label,'dataset_sha256':hashlib.sha256(raw).hexdigest(),'split':args.split,'passed':sum(r['passed'] for r in rows),'cases':len(rows),'median_seconds':statistics.median(durations),'p95_seconds':durations[max(0,__import__('math').ceil(.95*len(durations))-1)],'query_cpu_seconds':round(time.process_time()-cpu_started,3),'query_wall_seconds':round(time.perf_counter()-work_started,3),'peak_python_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'results':rows,'limitations':'Public authored probes, one request each. Exact aspects/source sets are minimum checks, not independent human semantic review. Holdout must not drive code or prompt tuning.'},indent=2))


if __name__=='__main__':main()
