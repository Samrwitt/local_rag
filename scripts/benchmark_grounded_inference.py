"""Cold/warm installed-Qwen selection timing and quality on public source files.

Native TTFT measures model JSON generation, not the user's first visible answer.
No pulls, no private evidence, no larger model. Call after starting local runtime.
"""
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from urllib.request import Request,urlopen
from local_rag.grounding import _selection_request,passages,EvidenceSelection,render_selection
from local_rag.local_ai import _post_json
from local_rag.inference_access import validate_inference_url


def main():
    host='http://127.0.0.1:11435';model='qwen3.5:0.8b';validate_inference_url(host)
    with urlopen(host+'/api/tags',timeout=3) as response:
        if model not in [item['name'] for item in json.load(response).get('models',[])]:raise SystemExit('Installed Qwen unavailable; no download attempted')
    request=Request(host+'/api/generate',data=json.dumps({'model':model,'keep_alive':0}).encode(),headers={'Content-Type':'application/json'})
    with urlopen(request,timeout=10) as response:response.read()
    with tempfile.TemporaryDirectory(prefix='shelf_public_inference_') as folder:
        root=Path(folder);hits=[]
        for name,text in [('alpha.txt','Calibration interval: 16 hours. Record retention: 3 months.'),('beta.txt','Calibration interval: 22 hours. Record retention: 8 months.')]:
            path=root/name;path.write_text(text);hits.append({'path':str(path),'name':name,'text':text})
        evidence=passages(hits);cases=[
            ('fact','What is the calibration interval in alpha.txt?',['16 hours'],False),
            ('comparison','Compare calibration interval and record retention in both files.',['16 hours','22 hours','3 months','8 months'],True),
            ('missing','What is the project budget?',[],False),
            ('fact_beta','What is the record retention in beta.txt?',['8 months'],False)]
        rows=[]
        for i in range(20):
            label,question,expected,comparison=cases[i%len(cases)]
            body,aliases,size=_selection_request(question,evidence,model)
            started=time.perf_counter();response=_post_json(host+'/api/chat',body,timeout=45)
            passed=False;valid=False;count=0;error=None
            try:
                selection=EvidenceSelection.model_validate_json(response['message']['content'])
                selection.evidence_ids=[aliases[ref]['evidence_id'] for ref in selection.evidence_ids]
                rendered=render_selection(selection.model_dump(),evidence,required_sources={item['source_id'] for item in evidence} if comparison else None)
                valid=True;count=len(rendered['claims'])
                passed=bool(rendered['abstained']) if label=='missing' else all(value in rendered['answer'] for value in expected)
            except (ValueError,KeyError,TypeError) as exc:error=type(exc).__name__
            elapsed=time.perf_counter()-started;generation=response.get('eval_duration',0)/1e9;tokens=response.get('eval_count')
            rows.append({'iteration':i+1,'case':label,'cold':i==0,'complete_seconds':round(elapsed,3),
                         'model_ttft_ms':response.get('time_to_first_token_ms'),'load_ms':response.get('load_duration',0)/1e6,
                         'prompt_processing_ms':response.get('prompt_eval_duration',0)/1e6,'generation_ms':generation*1000,
                         'output_tokens':tokens,'tokens_per_second':tokens/generation if generation and tokens is not None else None,
                         'reference_contract_valid':valid,'minimum_answer_check_passed':passed,'selected_claims':count,'validation_error':error,'context_tokens':body['options']['num_ctx']})
        def summary(items):
            values=[item['complete_seconds'] for item in items];first=[item['model_ttft_ms'] for item in items if item['model_ttft_ms'] is not None]
            return {'samples':len(items),'median_seconds':statistics.median(values),'p95_seconds':sorted(values)[math.ceil(.95*len(values))-1],
                    'median_model_ttft_ms':statistics.median(first) if first else None}
        print(json.dumps({'model':model,'runtime':host,'samples':rows,'all':summary(rows),'warm':summary(rows[1:]),
              'minimum_answer_checks_passed':sum(item['minimum_answer_check_passed'] for item in rows),
              'reference_contracts_valid':sum(item['reference_contract_valid'] for item in rows),
              'limitations':'Twenty repeated public model-selection requests, four authored questions; reference validity does not prove relevance. No UI streaming or full-system RAM claim. Normal deterministic QA/analysis paths bypass these model calls.'},indent=2))


if __name__=='__main__':main()
