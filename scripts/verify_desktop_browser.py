"""Exercise the shipped browser UI in installed Firefox; isolated data/config.

Automated browser acceptance, not human UAT. No downloads or original changes.
AI runtime setup is disabled for this deterministic offline UI scenario.
"""
import json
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
        save_settings({'answer_mode':'local','onboarding_complete':True})
        chat=store.create_chat(title='Desktop verification')
        paths=[]
        source=root/'notes.md'
        shutil.copyfile(Path(__file__).resolve().parents[1]/'workflow/MODEL_STACK.md',source)
        for i in range(5):
            path=root/f'scores{i}.csv';path.write_text(f'Student,Score\nLearner {i},{70+i*5}\n')
            paths.append(path)
        paths.append(source)
        for path in paths:
            store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
            with store.connect() as conn:
                conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),path.read_text(),'text'))
                conn.commit()
        store.attach_paths(chat['id'],[str(p) for p in paths])
        server.app.router.routes=[r for r in server.app.router.routes if getattr(r,'path','') not in {'/api/ai/setup','/api/ai/status'}]
        @server.app.api_route('/api/ai/setup',methods=['POST'])
        @server.app.api_route('/api/ai/status',methods=['GET'])
        def offline_ai():
            return {'phase':'disabled','reachable':False,'model_ready':False,'message':'Offline verification'}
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
async function until(fn){const start=Date.now();while(!fn()){if(Date.now()-start>20000)throw new Error('UI wait timed out');await pause();}}
(async()=>{const steps=[];try{
 await until(()=>frame.contentDocument.querySelector('#search-form')?.onsubmit);
 const d=frame.contentDocument;
 await until(()=>frame.contentWindow.eval('typeof state !== "undefined" && state.indexedCount === 6'));
 steps.push('chat and file registry loaded');
 await until(()=>!d.querySelector('#ask-btn').disabled);
 d.querySelector('#question').value='average score across all files';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#messages').textContent.includes('mean: 80'));
 steps.push('visible chat calculation with coverage');
 await until(()=>!d.querySelector('#pending-reply'));
 d.querySelector('#question').value='rename "SOURCE" to "renamed.md"';
 d.querySelector('#search-form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 await until(()=>d.querySelector('#apply-rename-btn'));
 d.querySelector('#apply-rename-btn').click();
 await until(()=>d.querySelector('#answer').textContent.includes('Changes')||d.querySelector('#answer').textContent.includes('Done'));
 steps.push('preview and apply real-file rename');
 d.querySelector('[data-view="add"]').click();
 d.querySelector('#operation-history-btn').click();
 await until(()=>d.querySelector('#operation-history').textContent.includes('Review undo'));
 frame.contentWindow.confirm=()=>true;
 d.querySelector('#operation-history button').click();
 await until(()=>d.querySelector('#operation-history').textContent.includes('(undone)'));
 steps.push('history, preview and confirm undo');
 d.querySelector('[data-view="library"]').click();
 steps.push('library navigation');
 await fetch('/verification-result',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ok:true,steps})});
}catch(e){await fetch('/verification-result',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ok:false,steps,error:String(e),page:frame.contentDocument?.querySelector('#messages')?.textContent,screen:frame.contentDocument?.querySelector('#answer')?.textContent})});}})();
'''.replace('CHAT',json.dumps(chat['id'])).replace('SOURCE',str(source))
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
            done.wait(60)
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
