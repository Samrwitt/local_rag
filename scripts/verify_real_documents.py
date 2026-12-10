"""Private, read-only real-corpus extraction and literal-field API checks.

Only aggregate outcomes are printed. Raw source/copies live in a temporary
folder and are removed. This is not human semantic-answer/OCR ground truth.
"""
import asyncio
import json
import os
import re
import resource
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import httpx


def main():
    from local_rag import store, server
    from local_rag.store import sqlite_store
    from local_rag.crawl.config import CrawlConfig
    from local_rag.extract import _extract_docx, _extract_pptx, _extract_xlsx, _extract_pdf, _extract_image
    extractors={'pdf':_extract_pdf,'docx':_extract_docx,'pptx':_extract_pptx,'xlsx':_extract_xlsx,'image':_extract_image}
    selected=[]
    with store.connect() as conn:
        for kind in extractors:
            if os.environ.get('SHELF_REAL_CHECK_KINDS') and kind not in os.environ['SHELF_REAL_CHECK_KINDS'].split(','): continue
            query="SELECT path,kind FROM files WHERE kind=? AND size BETWEEN 1 AND 3000000 AND status NOT IN ('missing','error')"
            if kind not in {'xlsx','pptx'}: query+=' AND chars>100'
            if kind=='image': query+=' AND ocr_used=1'
            for row in conn.execute(query,(kind,)):
                if Path(row['path']).is_file(): selected.append(dict(row))
                if sum(r['kind']==kind for r in selected)>=2:break
    totals=Counter();cases=[]
    with tempfile.TemporaryDirectory(prefix='shelf_private_acceptance_') as folder:
        root=Path(folder)
        os.environ['SHELF_CONFIG_DIR']=str(root/'config')
        with patch.object(sqlite_store,'INDEX_PATH',root/'index.sqlite'), patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(root)])),patch('local_rag.embedder.embed_query',side_effect=RuntimeError('offline check')):
            for i, file in enumerate(selected):
                kind=file['kind'];path=root/f'{kind}-{i}{Path(file["path"]).suffix.lower()}'
                shutil.copyfile(file['path'],path)
                start=time.perf_counter()
                try:
                    extracted=extractors[kind](path)
                    text=extracted.text or ''
                    result={'kind':kind,'characters':len(text),'seconds':round(time.perf_counter()-start,3),
                            'warnings':len(extracted.warnings),'text_available':bool(text.strip())}
                    totals[kind]+=1
                    if text:
                        store.register_stub({'path':str(path),'name':path.name,'kind':kind,'status':'active'})
                        with store.connect() as conn:
                            for ordinal, offset in enumerate(range(0,len(text),2000)):
                                conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,?,?,?)',(str(path),ordinal,text[offset:offset+2000],kind))
                            conn.commit()
                        chat=store.create_chat(title='Private acceptance')
                        store.attach_paths(chat['id'],[str(path)])
                        # Select an actual unique literal label/value; do not fabricate a question answer.
                        matches=list(re.finditer(r'^([A-Za-z][A-Za-z ]{2,30}):\s*([^\n]{3,70})$',text,re.M))
                        matches=[m for m in matches if len(re.findall(r'^'+re.escape(m[1])+':',text,re.M))==1]
                        async def ask(question):
                            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                                return await client.post('/api/query',json={'chat_id':chat['id'],'question':question,'mode':'local'})
                        if matches:
                            m=matches[0];reply=asyncio.run(ask(f'What is the {m[1]}?'))
                            payload=reply.json();answer=payload.get('answer','')
                            result['literal_field_check']={'attempted':True,'http_ok':reply.status_code==200,
                                'expected_value_present':m[2].strip().casefold() in answer.casefold(),
                                'field_kind':__import__('local_rag.content_inspect',fromlist=['_field_kind'])._field_kind(m[1]),
                                'expected_prefix_present':m[2].strip().casefold()[:8] in answer.casefold(),
                                'answer_incomplete':payload.get('answer_incomplete',False),
                                'source_present':any(s.get('path')==str(path) for s in payload.get('sources',[]))}
                        else:result['literal_field_check']={'attempted':False}
                    cases.append(result)
                except Exception as exc:
                    cases.append({'kind':kind,'error_type':type(exc).__name__})
    print(json.dumps({'files_by_kind':dict(totals),'cases':cases,'peak_python_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                      'limitations':'Aggregate extraction/literal-field checks only. No human OCR or semantic-answer ground truth; failed/no-label cases remain unverified.'},indent=2))


if __name__=='__main__':main()
