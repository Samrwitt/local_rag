"""Reusable public-fixture API evaluation; model use is explicit, never downloads.

Outputs public expected/observed answers and aggregate metrics. This is authored
acceptance data, not an independent human evaluation or private-corpus accuracy.
"""
from __future__ import annotations
import argparse
import asyncio
import csv
import json
import math
import os
import resource
import statistics
import tempfile
import time
from decimal import Decimal,InvalidOperation
from pathlib import Path
from unittest.mock import patch
import httpx


def edit_distance(left,right):
    previous=list(range(len(right)+1))
    for i,a in enumerate(left,1):
        current=[i]
        for j,b in enumerate(right,1):current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(a!=b)))
        previous=current
    return previous[-1]


def ocr_accuracy(expected,observed):
    import unicodedata
    expected=' '.join(unicodedata.normalize('NFKC',expected).casefold().split())
    observed=' '.join(unicodedata.normalize('NFKC',observed).casefold().split())
    return {'normalized_character_error_rate':edit_distance(expected,observed)/max(1,len(expected)),
            'normalized_word_error_rate':edit_distance(expected.split(),observed.split())/max(1,len(expected.split())),
            'normalization':'NFKC, casefold, collapsed whitespace','reference_characters':len(expected),
            'reference_words':len(expected.split())}


def make_document(path, spec):
    kind=spec['kind'];text=spec.get('text','')
    if 'rows' in spec:
        if path.suffix=='.xlsx':
            from openpyxl import Workbook
            book=Workbook();sheet=book.active
            for row in spec['rows']:sheet.append(row)
            book.save(path);book.close()
        else:
            with path.open('w',newline='') as stream:csv.writer(stream).writerows(spec['rows'])
    elif kind=='pdf':
        lines=[line.replace('\\','\\\\').replace('(','\\(').replace(')','\\)') for line in text.splitlines()]
        stream=('BT /F1 12 Tf 60 780 Td 18 TL '+ ' T* '.join('('+line+') Tj' for line in lines)+' ET').encode('latin-1')
        objects=[b'<< /Type /Catalog /Pages 2 0 R >>',b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                 b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
                 b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
                 b'<< /Length '+str(len(stream)).encode()+b' >>\nstream\n'+stream+b'\nendstream']
        data=bytearray(b'%PDF-1.4\n');offsets=[0]
        for i,obj in enumerate(objects,1):
            offsets.append(len(data));data.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
        xref=len(data);data.extend(f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode())
        for offset in offsets[1:]:data.extend(f'{offset:010d} 00000 n \n'.encode())
        data.extend(f'trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode());path.write_bytes(data)
    elif kind=='docx':
        from docx import Document
        book=Document()
        for line in text.splitlines():book.add_paragraph(line)
        book.save(path)
    elif kind=='pptx':
        from pptx import Presentation
        from pptx.util import Inches
        book=Presentation()
        for content in spec['slides']:
            slide=book.slides.add_slide(book.slide_layouts[6]);box=slide.shapes.add_textbox(Inches(1),Inches(1),Inches(8),Inches(5));box.text=content
        book.save(path)
    elif kind=='image':
        from PIL import Image,ImageDraw,ImageFont
        image=Image.new('RGB',(1250,400),'white');draw=ImageDraw.Draw(image)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',30)
        draw.multiline_text((35,30),text,fill='black',font=font,spacing=18);image.save(path)
    else:path.write_text(text)


def equivalent(actual, expected):
    if isinstance(expected,dict):return isinstance(actual,dict) and all(key in actual and equivalent(actual[key],value) for key,value in expected.items())
    if isinstance(expected,list):return actual==expected
    try:return Decimal(str(actual))==Decimal(str(expected))
    except InvalidOperation:return str(actual)==str(expected)


def evaluate(case, response):
    answer=response.get('answer','');checks={}
    if case.get('contains'):checks['minimum_answer_aspects']=all(value.casefold() in answer.casefold() for value in case['contains'])
    if 'sources' in case:
        observed={item.get('name') for item in response.get('sources',[]) if item.get('path')}
        checks['source_accuracy']=observed==set(case['sources'])
    if case.get('abstain'):checks['insufficient_evidence']=bool(response.get('abstained'))
    if case.get('clarify'):checks['clarification']=bool(response.get('needs_clarification'))
    if 'expected_results' in case:
        rows=response.get('results',[])
        checks['numeric_correctness']=len(rows)==len(case['expected_results']) and all(any(equivalent(row,expected) for row in rows) for expected in case['expected_results'])
    claims=response.get('claims',[]);evidence={item['evidence_id']:item for item in response.get('evidence',[])}
    if not case.get('retrieval_only') and not case.get('clarify'):
        checks['grounding_contract']=bool(response.get('grounding',{}).get('valid')) and all(
            ref in evidence for claim in claims for ref in claim.get('evidence_ids',[]))
        quoted=[claim for claim in claims if claim.get('kind')=='directly_stated']
        if quoted:checks['quote_fidelity']=all(claim['text']==evidence[claim['evidence_ids'][0]]['quote'] for claim in quoted)
    return checks


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--with-model',action='store_true');parser.add_argument('--repetitions',type=int,default=1)
    parser.add_argument('--base-url',default='http://127.0.0.1:11435');args=parser.parse_args()
    if not 1<=args.repetitions<=100:parser.error('repetitions must be 1–100')
    dataset=json.loads((Path(__file__).resolve().parents[1]/'data/eval/core_v1_cases.json').read_text())
    from local_rag import store,server,extract
    from local_rag.store import sqlite_store
    from local_rag.crawl.config import CrawlConfig
    extractors={'text':extract._extract_text,'pdf':extract._extract_pdf,'docx':extract._extract_docx,'pptx':extract._extract_pptx,'xlsx':extract._extract_xlsx,'image':extract._extract_image}
    with tempfile.TemporaryDirectory(prefix='shelf_public_eval_') as folder:
        root=Path(folder);os.environ['SHELF_CONFIG_DIR']=str(root/'config')
        with patch.object(sqlite_store,'INDEX_PATH',root/'index.sqlite'),patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(root)])),patch('local_rag.server.get_ai_status',return_value={'reachable':args.with_model,'model_ready':args.with_model,'phase':'ready' if args.with_model else 'disabled'}):
            extracted={};paths={}
            for name,spec in dataset['documents'].items():
                path=root/name;make_document(path,spec);paths[name]=str(path)
                started=time.perf_counter();ocr={}
                if spec['kind']=='image':
                    from local_rag.models import ocr_engine
                    original_ocr=ocr_engine.run_best_ocr
                    def capture(*args,**kwargs):
                        answer=original_ocr(*args,**kwargs);ocr['text']=answer[0];ocr['backend']=answer[2];return answer
                    with patch('local_rag.models.ocr_engine.run_best_ocr',side_effect=capture):result=extractors[spec['kind']](path)
                else:result=extractors[spec['kind']](path)
                extracted[name]={'characters':len(result.text or ''),'seconds':round(time.perf_counter()-started,3),'warnings':len(result.warnings)}
                if ocr:
                    extracted[name]['ocr_accuracy']=ocr_accuracy(spec['text'],ocr['text'])
                    extracted[name]['ocr_backend']=ocr['backend']
                store.register_stub({'path':str(path),'name':name,'kind':spec['kind'],'status':'active'})
                with store.connect() as conn:
                    for ordinal,offset in enumerate(range(0,len(result.text or ''),1500)):
                        conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,?,?,?)',(str(path),ordinal,result.text[offset:offset+1500],spec['kind']))
                    conn.commit()
            async def run():
                results=[]
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    for case in dataset['cases']:
                        if case.get('mode')=='ollama' and not args.with_model:continue
                        chat=store.create_chat(title='Public core evaluation '+case['id']);store.attach_paths(chat['id'],[paths[name] for name in case['files']])
                        samples=[];checks=[];response={};model_calls=0;cache_hits=0;inference=[]
                        for _ in range(args.repetitions):
                            for question in case.get('turns',[case.get('question')]):
                                start=time.perf_counter();raw=await client.post('/api/query',json={'question':question,'chat_id':chat['id'],'mode':case.get('mode','local'),'llm_base_url':args.base_url,'llm_model':'qwen3.5:0.8b'})
                                samples.append((time.perf_counter()-start)*1000)
                                if raw.status_code!=200:response={'error_status':raw.status_code,'answer':raw.text};break
                                response=raw.json()
                                model_calls+=int(bool(response.get('llm_used')))
                                cache_hits+=int(bool(response.get('llm_cached')))
                                if response.get('inference_metrics'):inference.append(response['inference_metrics'])
                            checks.append(evaluate(case,response))
                        final={key:all(check.get(key,False) for check in checks) for key in checks[0]}
                        results.append({'id':case['id'],'question':case.get('question') or case['turns'],'checks':final,'passed':all(final.values()),
                            'samples':len(samples),'median_complete_ms':round(statistics.median(samples),3),'p95_complete_ms':round(sorted(samples)[math.ceil(.95*len(samples))-1],3),
                            'observed_answer':response.get('answer'),'observed_sources':[item.get('name') for item in response.get('sources',[])],
                            'timings_ms':response.get('timings_ms'),'inference_metrics':response.get('inference_metrics'),
                            'llm_used':response.get('llm_used'),'llm_cached':response.get('llm_cached'),'model_calls':model_calls,'cache_hits':cache_hits,'native_inference':inference,'answer_incomplete':response.get('answer_incomplete'),
                            'evidence_coverage':response.get('evidence_coverage'),'grounding_error':response.get('grounding_error')})
                return results
            started=time.perf_counter();cpu=time.process_time();results=asyncio.run(run());elapsed=time.perf_counter()-started;cpu_used=time.process_time()-cpu
            measures={}
            for key in {key for result in results for key in result['checks']}:
                attempted=[result['checks'][key] for result in results if key in result['checks']]
                measures[key]={'passed':sum(attempted),'attempted':len(attempted)}
            print(json.dumps({'dataset_version':dataset['version'],'with_model':args.with_model,'repetitions':args.repetitions,'extraction':extracted,
                'cases_passed':sum(result['passed'] for result in results),'cases_run':len(results),'metrics':measures,'results':results,
                'query_workload_seconds':round(elapsed,3),'query_cpu_seconds':round(cpu_used,3),'query_cpu_percent_one_core':round(cpu_used/elapsed*100,1),
                'peak_python_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                'limitations':'Authored public fixtures, native extraction and actual query API. Minimum factual checks do not measure broad semantic/human quality. OCR image is a generated card, not an actual private photograph. Cached model results are labeled separately.'},indent=2))


if __name__=='__main__':main()
