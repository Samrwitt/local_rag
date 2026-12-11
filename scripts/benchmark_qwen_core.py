"""Cold/warm local Qwen native streaming benchmark using public controlled evidence.
No pulls/installations. This measures model inference, not complete desktop latency.
"""
import json
import os
import re
import statistics
import time
from urllib.request import Request, urlopen
from local_rag.local_ai import build_chat_payload


def post(url, body, timeout=45):
    return urlopen(Request(url, data=json.dumps(body).encode(), headers={'Content-Type':'application/json'}),timeout=timeout)


def main():
    host=os.environ.get('SHELF_BENCHMARK_OLLAMA_URL','http://127.0.0.1:11435').rstrip('/')
    from local_rag.inference_access import validate_inference_url
    validate_inference_url(host)
    model='qwen3.5:0.8b'
    with urlopen(host+'/api/tags',timeout=2) as response:
        if model not in [m['name'] for m in json.load(response).get('models',[])]:
            raise SystemExit('Existing benchmark model unavailable; no download attempted')
    with post(host+'/api/generate',{'model':model,'keep_alive':0}) as response:
        response.read()
    hits=[{'name':'terms-A.txt','text':'Agreement A: Termination requires 31 days of written notice. Retention is 4 years.'},
          {'name':'terms-B.txt','text':'Agreement B: Termination requires 60 days of written notice. Retention is 7 years.'}]
    questions=['How many days of notice does Agreement A require?',
               'How many days of notice does Agreement A require?',
               'Explain the difference in notice and retention between these agreements.',
               'What is the project budget according to these agreements?']
    results=[]
    for i, question in enumerate(questions):
        body=build_chat_payload(question,hits,model=model,stream=True)
        body['options']['num_predict']=128
        start=time.perf_counter();first=None;parts=[];final={}
        with post(host+'/api/chat',body) as response:
            for line in response:
                item=json.loads(line)
                content=item.get('message',{}).get('content','')
                if content:
                    if first is None:first=time.perf_counter()-start
                    parts.append(content)
                if item.get('done'):final=item
        answer=''.join(parts);lower=answer.lower()
        if i<2:passed='31' in answer
        elif i==2:passed=all(str(value) in answer for value in (31,60,4,7))
        else:passed=any(word in lower for word in ['not provided','not specified','no budget','not include','not mentioned','not explicitly stated','no information',"doesn't",'cannot determine'])
        results.append({'case':i+1,'cold':i==0,'ttft_seconds':round(first,3) if first else None,
                        'complete_seconds':round(time.perf_counter()-start,3),'minimal_fact_check_passed':passed,
                        'answer':answer,'comparison_meaning_check': (passed and bool(re.search(r'retention',lower)) and 'right to terminate' not in lower and 'terminate after' not in lower) if i==2 else None,'comparison_citations_complete': all(hit['name'] in answer for hit in hits) if i==2 else None,'load_seconds':round(final.get('load_duration',0)/1e9,3),
                        'prompt_eval_seconds':round(final.get('prompt_eval_duration',0)/1e9,3),
                        'generation_seconds':round(final.get('eval_duration',0)/1e9,3),
                        'output_tokens':final.get('eval_count')})
    print(json.dumps({'model':model,'runtime':host,
                      'output_limit':128,'cases':results,
                      'limitations':'Four synthetic evidence cases; lexical fact checks are not human quality/citation validation. No p95 or full-system peak RAM claim.'},indent=2))


if __name__=='__main__':main()
