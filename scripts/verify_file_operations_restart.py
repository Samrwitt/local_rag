"""Physical file/folder operations and crash/restart recovery on real-doc copies.

Only aggregate booleans leave the temporary workspace. No originals are modified.
The injected os._exit(73) is a deliberate process crash, not a successful task.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch


def worker(phase,root):
    os.environ['SHELF_CONFIG_DIR']=str(root/'config')
    from local_rag import store
    from local_rag.crawl.config import CrawlConfig
    from local_rag.file_actions import RenameOp
    from local_rag import operation_history as history
    from local_rag.store import sqlite_store
    sqlite_store.INDEX_PATH=root/'index.sqlite'
    with patch('local_rag.crawl.config.load_crawl_config',return_value=CrawlConfig(authorized_roots=[str(root)])):
        if phase=='init':
            original=root/'Original'/'nested'/'notes.md';original.parent.mkdir(parents=True)
            shutil.copyfile(Path(__file__).resolve().parents[1]/'workflow/MODEL_STACK.md',original)
            store.register_stub({'path':str(original),'name':original.name,'kind':'text','status':'active'})
            with store.connect() as conn:
                conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(original),original.read_text(),'text'));conn.commit()
            chat=store.create_chat(title='Restart verification');store.attach_paths(chat['id'],[str(original)])
            (root/'state.json').write_text(json.dumps({'chat_id':chat['id'],'original_hash':hashlib.sha256(original.read_bytes()).hexdigest()}))
            # mkdir, folder copy, folder rename and folder move are actual mutations.
            created=history.execute(RenameOp(str(root),root.name,'Archive','mkdir'))
            copied=history.execute(RenameOp(str(root/'Original'),'Original','Original','copy',str(root/'Archive')))
            renamed=history.execute(RenameOp(str(root/'Archive'/'Original'),'Original','Renamed'))
            moved=history.execute(RenameOp(str(root/'Archive'/'Renamed'),'Renamed','Renamed','move',str(root/'Destination')))
            state=json.loads((root/'state.json').read_text());state.update(copy_id=copied['id'],rename_id=renamed['id'],move_id=moved['id'],mkdir_id=created['id'])
            (root/'state.json').write_text(json.dumps(state))
            print(json.dumps({'completed_operations':4,'copied_folder_exists':(root/'Destination'/'Renamed'/'nested'/'notes.md').is_file(),
                              'index_descendant_synced':str(root/'Destination'/'Renamed'/'nested'/'notes.md') in store.list_chat_paths(chat['id'])}))
        elif phase=='crash':
            source=root/'Destination'/'Renamed'/'nested'/'notes.md'
            with patch('local_rag.operation_history.sync_paths',side_effect=lambda *a,**k:os._exit(73)):
                history.execute(RenameOp(str(source),source.name,'after-crash.md'))
        elif phase=='recover':
            before=history.history();pending=[item for item in before if item['state']=='filesystem_done']
            recovered=history.recover();state=json.loads((root/'state.json').read_text())
            destination=root/'Destination'/'Renamed'/'nested'/'after-crash.md'
            with store.connect() as conn:
                indexed=conn.execute('SELECT COUNT(*) FROM chunks WHERE path=?',(str(destination),)).fetchone()[0]
            state['crash_id']=pending[0]['id'];(root/'state.json').write_text(json.dumps(state))
            print(json.dumps({'journal_survived_restart':len(pending)==1,'reconciled':any(item['id']==pending[0]['id'] and item['state']=='done' for item in recovered),
                              'index_recovered':indexed==1,'chat_recovered':str(destination) in store.list_chat_paths(state['chat_id'])}))
        elif phase=='undo':
            state=json.loads((root/'state.json').read_text());confirmed=[]
            for key in ('crash_id','move_id','rename_id','copy_id','mkdir_id'):
                preview=history.undo(state[key]);confirmed.append(bool(preview['needs_confirm']))
                assert history.undo(state[key],confirm=True)['state']=='undone'
            original=root/'Original'/'nested'/'notes.md'
            print(json.dumps({'undo_previews_required':all(confirmed),'undo_after_restart':True,
                              'original_unchanged':hashlib.sha256(original.read_bytes()).hexdigest()==state['original_hash'],
                              'copied_index_removed':store.list_chat_paths(state['chat_id'])==[str(original)],
                              'copy_bytes_archived':any('.shelf-undo' in path.parts and path.name=='notes.md' for path in root.rglob('notes.md'))}))
        elif phase=='failures':
            state=json.loads((root/'state.json').read_text());source=root/'Original'/'nested'/'notes.md'
            conflict=source.with_name('conflict.md');conflict.write_text('foreign content')
            try:history.execute(RenameOp(str(source),source.name,conflict.name));conflict_blocked=False
            except FileExistsError:conflict_blocked=True
            denied=root/'Denied';denied.mkdir();denied.chmod(0o500)
            try:
                try:history.execute(RenameOp(str(source),source.name,source.name,'copy',str(denied)));permission_blocked=False
                except (history.OperationIncomplete,PermissionError):permission_blocked=True
            finally:denied.chmod(0o700)
            print(json.dumps({'destination_conflict_blocked':conflict_blocked,'foreign_content_preserved':conflict.read_text()=='foreign content',
                              'permission_failure_reported':permission_blocked,'original_still_unchanged':hashlib.sha256(source.read_bytes()).hexdigest()==state['original_hash']}))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['init','crash','recover','undo','failures']);parser.add_argument('--root',type=Path);args=parser.parse_args()
    if args.worker:worker(args.worker,args.root);return
    with tempfile.TemporaryDirectory(prefix='shelf_restart_verification_') as folder:
        root=Path(folder);results={}
        for phase in ('init','crash','recover','undo','failures'):
            command=[sys.executable,str(Path(__file__).resolve()),'--worker',phase,'--root',str(root)]
            result=subprocess.run(command,capture_output=True,text=True,timeout=30)
            if phase=='crash':
                results['injected_crash_exit_expected']=result.returncode==73
                if result.returncode!=73:raise RuntimeError('Crash injection did not reach filesystem completion')
            else:
                if result.returncode:raise RuntimeError('Verification phase failed: '+phase+' '+result.stderr[-1500:])
                results[phase]=json.loads(result.stdout)
        print(json.dumps({'checks':results,'limitations':'Controlled real documentation copies on one local filesystem. Service/process integration, not desktop or human UAT. Ambiguous recovery and cross-device behavior remain separate.'},indent=2))


if __name__=='__main__':main()
