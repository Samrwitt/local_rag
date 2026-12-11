"""Exercise the shipped browser UI in installed Firefox; isolated data/config.

Automated browser acceptance, not human UAT. No downloads or original changes.
AI runtime setup is disabled for this deterministic offline UI scenario.
"""
import json
import argparse
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from fastapi.responses import HTMLResponse


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--with-ai',action='store_true');parser.add_argument('--concise-facts',action='store_true');parser.add_argument('--base-url',default='http://127.0.0.1:11436');args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='shelf_desktop_') as folder:
        root=Path(folder)
        os.environ['SHELF_CONFIG_DIR']=str(root/'config')
        os.environ['HF_HUB_OFFLINE']='1'
        from local_rag import server, store, permissions
        from local_rag.store import sqlite_store
        from local_rag.crawl import config
        from local_rag.user_settings import save_settings
        sqlite_store.INDEX_PATH=root/'index.sqlite'
        permissions.PERMISSIONS_PATH=root/'permissions.json'
        config.DEFAULT_CONFIG_PATH=root/'crawl.json'
        config.DEFAULT_CONFIG_PATH.write_text(json.dumps({'authorized_roots':[str(root)]}))
        permissions.save_permissions({'file_modify':True})
        save_settings({'answer_mode':'ollama' if args.with_ai else 'local','ollama_base_url':args.base_url,'onboarding_complete':True})
        chat=store.create_chat(title='Desktop verification')
        paths=[]
        source=root/'notes.md'
        shutil.copyfile(Path(__file__).resolve().parents[1]/'workflow/MODEL_STACK.md',source)
        for i in range(5):
            path=root/f'scores{i}.csv';path.write_text(f'Student,Score\nLearner {i},{70+i*5}\n')
            paths.append(path)
        paths.append(source)
        if args.concise_facts:
            fact=root/'vega.txt';fact.write_text('Vega results\nChecks Observed Normalized Percentile\nOverall Vega Result 42.00 61.25 88%');paths.append(fact)
        if args.with_ai:
            prose=root/'development.txt'
            prose.write_text('Aster uses a temporary access badge. The badge stops working when the assignment ends. A supervisor can revoke it earlier if the badge is lost.')
            paths.append(prose)
            server.get_ai_status=lambda:{'phase':'ready','reachable':True,'model_ready':True}
        for path in paths:
            store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
            with store.connect() as conn:
                conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),path.read_text(),'text'))
                conn.commit()
        if args.concise_facts:
            from PIL import Image, ImageDraw, ImageFont
            image_path=root/'equipment-label.png'
            image=Image.new('RGB',(980,230),'white')
            ImageDraw.Draw(image).text((40,68),'Inspection interval: 24',fill='black',font=ImageFont.truetype('DejaVuSans.ttf',62))
            image.save(image_path)
            store.register_stub({'path':str(image_path),'name':image_path.name,'kind':'image','status':'active'})
            paths.append(image_path)
        store.attach_paths(chat['id'],[str(p) for p in paths])
        if args.concise_facts:
            with store.connect() as conn:source_uid=conn.execute('SELECT source_uid FROM files WHERE path=?',(str(fact),)).fetchone()[0]
            store.append_chat_message(chat['id'],'assistant','Source passages are available, but a complete answer could not be verified.\nLEGACY_MATCHED_FRAGMENT',meta={'grounding':{'mode':'incomplete_evidence_overview'},'sources':[{'path':str(fact),'name':fact.name,'source_id':source_uid,'anchors':['Part 2']}]})
        server.app.router.routes=[r for r in server.app.router.routes if getattr(r,'path','') not in {'/api/ai/setup','/api/ai/status'}]
        @server.app.api_route('/api/ai/setup',methods=['POST'])
        @server.app.api_route('/api/ai/status',methods=['GET'])
        def offline_ai():
            return {'phase':'ready' if args.with_ai else 'disabled','reachable':args.with_ai,'model_ready':args.with_ai,'message':'Local verification'}
        done=threading.Event();observed={}
        @server.app.post('/verification-result')
        def record_result(body:dict):
            observed.update(body);done.set();return {'ok':True}
        @server.app.get('/verification-wait')
        def wait_for_result():
            done.wait(55);return HTMLResponse('done')
        @server.app.get('/verification')
        def harness():
            code=r'''
const frame=document.querySelector('iframe');
localStorage.setItem('shelf-chat-id',CHAT);
localStorage.setItem('shelf-session-id',CHAT);
frame.src='/';
const pause=()=>new Promise(r=>setTimeout(r,100));
async function until(fn){const start=Date.now();while(!fn()){if(Date.now()-start>90000)throw new Error('UI wait timed out');await pause();}}
(async()=>{const steps=[];let aiCheck=null;try{
 await until(()=>frame.contentDocument.querySelector('#search-form')?.onsubmit);
 const d=frame.contentDocument;
 await until(()=>frame.contentWindow.eval('typeof state !== "undefined" && state.indexedCount === FILECOUNT'));
 steps.push('chat and file registry loaded');
 LEGACYDISPLAYCHECK
 await until(()=>!d.querySelector('#ask-btn').disabled);
 d.querySelector('#question').value='average score across all files';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#messages').textContent.includes('mean: 80'));
 steps.push('visible chat calculation with coverage');
 await until(()=>!d.querySelector('#pending-reply'));
 d.querySelector('#question').value='total Score where Score above 80';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#messages').textContent.includes('sum: 175'));
 steps.push('visible filtered calculation');
 await until(()=>!d.querySelector('#pending-reply'));
 d.querySelector('#question').value='what about median?';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#messages').textContent.includes('median: 87.5'));
 steps.push('filter-preserving conversational follow-up');
 await until(()=>!d.querySelector('#pending-reply'));
 d.querySelector('#question').value='What language is notes.md written in?';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#messages').textContent.includes('Language identification is inferred'));
 const sourceChip=[...d.querySelectorAll('#messages [data-source-id]')].find(btn=>btn.dataset.openFile==='SOURCE');
 if(!sourceChip)throw new Error('No persistent source identity on source chip');
 const sourceId=sourceChip.dataset.sourceId;
 steps.push('real-document language answer and persistent source identity');
 AIQUESTION
 FACTQUESTION
 await until(()=>!d.querySelector('#pending-reply'));
 d.querySelector('#question').value='rename "SOURCE" to "renamed.md"';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#apply-rename-btn'));
 d.querySelector('#apply-rename-btn').click();
 await until(()=>d.querySelector('#answer').textContent.includes('Changes')||d.querySelector('#answer').textContent.includes('Done'));
 steps.push('preview and apply real-file rename');
 const resolved=await fetch('/api/source?'+new URLSearchParams({source_id:sourceId,path:'SOURCE'})).then(r=>r.json());
 if(!resolved.path?.endsWith('/renamed.md'))throw new Error('Saved source did not resolve after rename');
 let opened='';frame.contentWindow.open=(url)=>{opened=String(url);};
 const savedChip=[...d.querySelectorAll('#messages [data-source-id]')].find(btn=>btn.dataset.sourceId===sourceId);
 if(!savedChip)throw new Error('Source identity lost after chat refresh');
 savedChip.click();
 if(!opened.includes('source_id='+sourceId))throw new Error('Source click did not use persistent identity');
 const bytes=await fetch(opened);if(!bytes.ok)throw new Error('Renamed source could not be opened');
 steps.push('saved source click opens same file after rename and chat refresh');
 d.querySelector('[data-view="add"]').click();
 d.querySelector('#operation-history-btn').click();
 await until(()=>d.querySelector('#operation-history').textContent.includes('Review undo'));
 frame.contentWindow.confirm=()=>true;
 d.querySelector('#operation-history button').click();
 await until(()=>d.querySelector('#operation-history').textContent.includes('(undone)'));
 steps.push('history, preview and confirm undo');
 d.querySelector('[data-view="library"]').click();
 steps.push('library navigation');
 await fetch('/verification-result',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ok:aiCheck?Object.values(aiCheck).every(Boolean):true,steps,ai:aiCheck})});
}catch(e){await fetch('/verification-result',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ok:false,steps,error:String(e),page:frame.contentDocument?.querySelector('#messages')?.textContent,screen:frame.contentDocument?.querySelector('#answer')?.textContent})});}})();
'''.replace('CHAT',json.dumps(chat['id'])).replace('SOURCE',str(source)).replace('FILECOUNT',str(len(paths))).replace('LEGACYDISPLAYCHECK',r"""
 await until(()=>d.querySelector('.previous-search-details'));
 const older=d.querySelector('.previous-search-details');
 if(!older||older.open||older.querySelector('div').getClientRects().length)throw new Error('Legacy search details visible by default');
 const untrusted=d.createElement('div');untrusted.innerHTML=frame.contentWindow.assistantBodyHtml('**<img src=x onerror=alert(1)>**',{sources:[]});
 if(untrusted.querySelector('img')||!untrusted.querySelector('strong'))throw new Error('Unsafe answer formatting');
 steps.push('legacy passage dump collapsed and answer formatting escaped');
""" if args.concise_facts else '').replace('FACTQUESTION',r"""
 await until(()=>!d.querySelector('#pending-reply'));
 const factFetch=frame.contentWindow.fetch.bind(frame.contentWindow);let factResponse=null;
 frame.contentWindow.fetch=async(...args)=>{const response=await factFetch(...args);if(String(args[0]).includes('/api/query'))factResponse=await response.clone().json();return response;};
 d.querySelector('#question').value='What is my Vega result?';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 const lastAnswer=()=>[...d.querySelectorAll('#messages .bubble.assistant')].at(-1);
 await until(()=>!d.querySelector('#pending-reply')&&lastAnswer()?.textContent.includes('61.25'));
 const answer=lastAnswer();
 if(!answer.textContent.includes('42.00')||!answer.textContent.includes('88%')||!answer.textContent.toLowerCase().includes('normalized'))throw new Error('Unlabelled or missing measures');
 if(!answer.textContent.startsWith('Your observed value is'))throw new Error('Answer is not a natural sentence');
 if(answer.querySelectorAll('[data-open-file]').length!==1||answer.innerText.includes('Part ')||!answer.querySelector('strong'))throw new Error('Cluttered or unformatted fact answer');
 steps.push('concise labelled measures with one supporting source');
 factResponse=null;
 d.querySelector('#question').value='What is the percentile in level 9?';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>!d.querySelector('#pending-reply')&&factResponse!==null);
 if(!factResponse.abstained||lastAnswer().querySelector('[data-open-file]')||lastAnswer().textContent.includes('Stated in')||lastAnswer().textContent.length>200)throw new Error('Failed answer dumps sources or technical text');
 steps.push('missing fact gives short uncertainty without unrelated sources');
 factResponse=null;
 d.querySelector('#question').value='What is the inspection interval in equipment-label.png?';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>!d.querySelector('#pending-reply')&&factResponse!==null);
 frame.contentWindow.fetch=factFetch;
 if(factResponse.abstained||factResponse.llm_used||!lastAnswer().textContent.startsWith('The inspection interval is 24.'))throw new Error('Image text did not become a plain answer');
 if(factResponse.evidence?.[0]?.locator?.offset_scope!=='on_demand_native'||lastAnswer().querySelectorAll('[data-open-file]').length!==1)throw new Error('Image answer lost its original source');
 steps.push('image text read from original pixels and shown as one grounded sentence');
""" if args.concise_facts else '').replace('AIQUESTION',r"""
 await until(()=>!d.querySelector('#pending-reply'));
 const actualFetch=frame.contentWindow.fetch.bind(frame.contentWindow);let groundedResponse=null;
 frame.contentWindow.fetch=async(...args)=>{const response=await actualFetch(...args);if(String(args[0]).includes('/api/query'))groundedResponse=await response.clone().json();return response;};
 d.querySelector('#question').value='Explain when the badge in development.txt stops letting someone in.';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>!d.querySelector('#pending-reply')&&groundedResponse!==null);
 frame.contentWindow.fetch=actualFetch;
 aiCheck={source_contract:groundedResponse.grounding?.mode==='reviewed_supported_claims'&&!groundedResponse.abstained,minimum_aspects:groundedResponse.answer.includes('assignment')&&groundedResponse.answer.includes('lost'),clickable_source:false};
 const generatedSource=[...d.querySelectorAll('#messages [data-source-id]')].find(btn=>btn.dataset.openFile?.endsWith('/development.txt'));
 if(generatedSource){let openedSource='';frame.contentWindow.open=(url)=>{openedSource=String(url);};generatedSource.click();aiCheck.clickable_source=Boolean(openedSource)&&(await fetch(openedSource)).ok;}
 steps.push(aiCheck.minimum_aspects?'visible local-Qwen answer contains both requested conditions':'visible local-Qwen answer is incomplete');
""" if args.with_ai else '')
            return HTMLResponse('<style>iframe{border:0;width:100%;height:900px}</style><iframe></iframe><script>'+code+'</script><img src="/verification-wait" hidden>')
        import uvicorn
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        service=uvicorn.Server(uvicorn.Config(server.app,host='127.0.0.1',port=port,lifespan='off',log_level='error'))
        thread=threading.Thread(target=service.run,daemon=True);thread.start()
        deadline=time.monotonic()+10
        while not service.started and time.monotonic()<deadline: time.sleep(.05)
        profile=root/'firefox';profile.mkdir()
        (profile/'user.js').write_text('user_pref("browser.shell.checkDefaultBrowser",false);\nuser_pref("datareporting.healthreport.uploadEnabled",false);\nuser_pref("toolkit.telemetry.enabled",false);\n')
        browser=subprocess.Popen(['firefox','--headless','--no-remote','--profile',str(profile),f'http://127.0.0.1:{port}/verification'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        try:
            for _ in range(3 if args.with_ai or args.concise_facts else 1):
                if done.wait(60):break
            observed['source_restored']=source.exists()
            observed['rename_destination_absent']=not (root/'renamed.md').exists()
            print(json.dumps(observed or {'ok':False,'error':'No browser result'},indent=2))
        finally:
            browser.terminate()
            try: browser.communicate(timeout=10)
            except subprocess.TimeoutExpired: browser.kill();browser.communicate()
            service.should_exit=True;thread.join(timeout=5)
        if not observed.get('ok') or not source.exists() or (root/'renamed.md').exists():
            raise SystemExit(1)


if __name__=='__main__':main()
