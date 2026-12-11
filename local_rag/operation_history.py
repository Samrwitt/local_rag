"""Durable filesystem operation journal and conservative recovery/undo.

No operation overwrites a destination. Undo refuses changed output, preserves
copied bytes in a recovery folder, and removes only an empty created directory.
"""
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from local_rag import store
from local_rag.path_access import authorized_local_path
from local_rag.safe_move import rename_no_replace

_lock = threading.RLock()


class OperationIncomplete(RuntimeError):
    def __init__(self, item, error):
        super().__init__(f"Change {item['id']} requires recovery review: {error}")
        self.operation_id = item['id']


def _schema(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS file_operations (id TEXT PRIMARY KEY, state TEXT, payload TEXT, error TEXT, updated REAL)')


def save(item, state, error=''):
    item = {**item, 'state': state, 'error': error}
    with store.connect() as conn:
        _schema(conn)
        conn.execute('INSERT OR REPLACE INTO file_operations VALUES (?,?,?,?,?)', (item['id'], state, json.dumps(item), error, time.time()))
        conn.commit()
    return item


def history():
    with store.connect() as conn:
        _schema(conn)
        return [json.loads(r['payload']) for r in conn.execute('SELECT payload FROM file_operations ORDER BY updated DESC')]


def fingerprint(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Symlink mutations are not supported')
    digest = hashlib.sha256()
    paths = sorted(path.rglob('*')) if path.is_dir() else [path]
    digest.update(b'directory' if path.is_dir() else b'file')
    for child in paths:
        if child.is_symlink():
            raise ValueError('Folder contains a symlink; review it separately')
        digest.update(str(child.relative_to(path) if child != path else '.').encode())
        digest.update(b'd' if child.is_dir() else b'f')
        if child.is_file():
            with child.open('rb') as source:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    digest.update(block)
    return digest.hexdigest()


def sync_paths(source, destination, *, directory=False, copy=False, copy_token=None):
    source, destination = Path(source), Path(destination)
    if directory:
        with store.connect() as conn:
            prefix = str(source).rstrip('/') + '/'
            paths = [r['path'] for r in conn.execute('SELECT path FROM files WHERE path=? OR substr(path,1,?)=?', (str(source), len(prefix), prefix))]
    else:
        paths = [str(source)]
    for old in paths:
        new = str(destination / Path(old).relative_to(source)) if directory and old != str(source) else str(destination)
        if copy:
            _copy_index(old, new, copy_token=copy_token)
        else:
            store.move_file_path(old, new, name=Path(new).name)
    from local_rag.vector_index import invalidate
    invalidate()


def _copy_index(old, new, *, copy_token=None):
    from local_rag.store.sqlite_store import _fts_insert_chunks
    with store.connect() as conn:
        row = conn.execute('SELECT * FROM files WHERE path=?', (old,)).fetchone()
        if row is None:
            return
        values = dict(row)
        from local_rag.provenance_ids import identity,legacy_source_id
        values.update(path=new,name=Path(new).name,status='active',source_uid=identity(['copy',copy_token or 'legacy',new]))
        existing = conn.execute('SELECT * FROM files WHERE path=?', (new,)).fetchone()
        if existing is not None:
            values['source_uid']=existing['source_uid'] or legacy_source_id(new)
            old_chunks = [tuple(r) for r in conn.execute('SELECT ordinal,text,kind,vector FROM chunks WHERE path=? ORDER BY ordinal', (old,))]
            new_chunks = [tuple(r) for r in conn.execute('SELECT ordinal,text,kind,vector FROM chunks WHERE path=? ORDER BY ordinal', (new,))]
            if all(existing[k]==v for k,v in values.items() if k!='source_uid') and old_chunks==new_chunks:
                conn.execute('UPDATE files SET source_uid=? WHERE path=?',(values['source_uid'],new));conn.commit()
                return
            raise ValueError('Destination has a conflicting index entry; manual review required')
        keys = list(values)
        conn.execute(f"INSERT INTO files ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})", list(values.values()))
        chunks = [dict(r) for r in conn.execute('SELECT * FROM chunks WHERE path=?', (old,))]
        for chunk in chunks:
            chunk.pop('id', None)
            chunk['path'] = new
            cols = list(chunk)
            conn.execute(f"INSERT INTO chunks ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})", list(chunk.values()))
        _fts_insert_chunks(conn, {'path': new, 'name': Path(new).name}, chunks)
        conn.execute('INSERT OR IGNORE INTO chat_files(chat_id,path,attached_at) SELECT chat_id,?,attached_at FROM chat_files WHERE path=?', (new, old))
        conn.commit()


def unregister_owned_copy(path):
    """Remove only the undone copy's registry entries; preserve archived bytes."""
    from local_rag.store.sqlite_store import _fts_delete_path
    prefix = str(path).rstrip('/') + '/'
    with store.connect() as conn:
        rows = conn.execute('SELECT path FROM files WHERE path=? OR substr(path,1,?)=?', (str(path), len(prefix), prefix)).fetchall()
        for row in rows:
            owned = row['path']
            _fts_delete_path(conn, owned)
            conn.execute('DELETE FROM chunks WHERE path=?', (owned,))
            conn.execute('DELETE FROM chat_files WHERE path=?', (owned,))
            conn.execute('DELETE FROM relations WHERE path_a=? OR path_b=?', (owned, owned))
            conn.execute('DELETE FROM files WHERE path=?', (owned,))
        conn.commit()
    from local_rag.vector_index import invalidate
    invalidate()


def validate_operation(op):
    action = (op.action or 'rename').lower()
    if action not in {'rename', 'move', 'mkdir', 'copy'}:
        raise ValueError('Unsupported file action')
    source = Path(op.path)
    authorized_local_path(str(source))
    directory = source.is_dir()
    if action == 'mkdir':
        dest = Path(op.dest_dir) if op.dest_dir else source / op.new_name
    elif action in {'move', 'copy'}:
        if not op.dest_dir:
            raise ValueError('Missing destination folder')
        dest = Path(op.dest_dir) / source.name
    else:
        from local_rag.file_actions import _sanitize_new_name
        name = _sanitize_new_name(op.new_name, '' if directory else op.path)
        if not name:
            raise ValueError('Invalid new name')
        dest = source.with_name(name)
    if not source.is_absolute() or not dest.is_absolute():
        raise ValueError('Absolute paths required')
    if action != 'rename':
        authorized_local_path(str(dest))
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f'Already exists: {dest}')
    prefix = str(dest).rstrip('/') + '/'
    with store.connect() as conn:
        occupied = conn.execute('SELECT 1 FROM files WHERE path=? OR substr(path,1,?)=? LIMIT 1',
                                (str(dest), len(prefix), prefix)).fetchone()
    if occupied:
        raise ValueError('Destination has an existing registry entry; choose a different destination')
    if action != 'mkdir' and not source.exists():
        raise FileNotFoundError(str(source))
    if action != 'mkdir' and directory and (dest == source or source in dest.parents):
        raise ValueError('Cannot move or copy a folder into itself')
    return action, source, dest, directory


def preview_conflicts(ops):
    conflicts, destinations = [], set()
    for op in ops:
        try:
            _, _, destination, _ = validate_operation(op)
            if str(destination) in destinations:
                raise ValueError('Several operations target the same destination')
            destinations.add(str(destination))
        except Exception as exc:
            conflicts.append({'path': op.path, 'error': str(getattr(exc, 'detail', exc))})
    return conflicts


def execute(op, *, batch_id=None):
    with _lock:
        action, source, dest, directory = validate_operation(op)
        item = {'id': uuid.uuid4().hex, 'batch_id': batch_id, 'action': action, 'old_path': str(source), 'new_path': str(dest),
                'old_name': op.old_name, 'new_name': dest.name, 'directory': directory,
                'before': fingerprint(source) if action != 'mkdir' else None}
        item = save(item, 'prepared')
        try:
            if action == 'mkdir':
                dest.mkdir(parents=True, exist_ok=False)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if action == 'copy':
                    if directory:
                        shutil.copytree(source, dest, symlinks=False)
                    else:
                        with source.open('rb') as original, dest.open('xb') as copied:
                            shutil.copyfileobj(original, copied)
                        shutil.copystat(source, dest)
                else:
                    from local_rag.file_actions import rename_no_replace as move
                    move(source, dest)
            item['after'] = fingerprint(dest)
            if action != 'mkdir' and item['after'] != item['before']:
                raise ValueError('Source changed during operation; manual review required')
            item = save(item, 'filesystem_done')
            if action != 'mkdir':
                sync_paths(source,dest,directory=directory,copy=action=='copy',copy_token=item['id'])
            return save(item, 'done')
        except Exception as exc:
            save(item, 'needs_recovery', str(exc))
            raise OperationIncomplete(item, exc) from exc


def recover():
    """Reconcile only proven completed changes; never redo ambiguous filesystem work."""
    recovered = []
    with _lock:
        for item in history():
            if item['state'] in {'undo_prepared', 'undo_needs_recovery'}:
                try:
                    source, dest = Path(item['old_path']), Path(item['new_path'])
                    if item['action'] == 'mkdir' and not dest.exists():
                        recovered.append(save(item, 'undone'))
                        continue
                    target = source
                    if item['action'] == 'copy':
                        target = Path(item['undo_archive_path']) if item.get('undo_archive_path') else dest.parent / '.shelf-undo' / item['id'] / dest.name
                    authorized_local_path(str(target))
                    if dest.exists() or not target.exists() or fingerprint(target) != item.get('after'):
                        raise ValueError('Ambiguous interrupted undo; manual review required')
                    if item['action'] == 'copy':
                        unregister_owned_copy(dest)
                        item['recovery_path']=str(target)
                    else:
                        sync_paths(dest, target, directory=item['directory'])
                    recovered.append(save(item, 'undone'))
                except Exception as exc:
                    recovered.append(save(item, 'undo_needs_recovery', str(exc)))
                continue
            if item['state'] not in {'prepared', 'filesystem_done', 'needs_recovery'}:
                continue
            source, dest = Path(item['old_path']), Path(item['new_path'])
            try:
                authorized_local_path(str(dest))
                if not dest.exists() or (item['action'] in {'rename', 'move'} and source.exists()):
                    raise ValueError('Ambiguous filesystem state; manual review required')
                expected = item.get('after') or item.get('before')
                if not expected or fingerprint(dest) != expected:
                    raise ValueError('Changed destination; manual review required')
                if item['action'] != 'mkdir':
                    # Copy sync may have partially completed before a crash. Only
                    # insert paths that are absent; never replace existing rows.
                    sync_paths(source,dest,directory=item['directory'],copy=item['action']=='copy',copy_token=item['id'])
                recovered.append(save(item, 'done'))
            except Exception as exc:
                recovered.append(save(item, 'needs_recovery', str(exc)))
    return recovered


def _undo_archive_path(item, destination):
    if item.get('undo_archive_path'):
        return Path(item['undo_archive_path'])
    parent=destination.parent
    # Keep recovery bytes outside folders Shelf created and may later undo.
    # Never delete archives merely to make an enclosing directory empty.
    created=[Path(entry['new_path']) for entry in history() if entry['action']=='mkdir' and entry['state'] in {'done','undo_preview'}]
    enclosing=[folder for folder in created if folder==parent or folder in parent.parents]
    if enclosing:
        parent=min(enclosing,key=lambda folder:len(folder.parts)).parent
    return parent / '.shelf-undo' / item['id'] / destination.name


def _validate_restore_destination(path):
    if path.exists() or path.is_symlink():raise FileExistsError('Original location is occupied; undo refused')
    prefix=str(path).rstrip('/')+'/'
    with store.connect() as conn:
        occupied=conn.execute('SELECT 1 FROM files WHERE path=? OR substr(path,1,?)=? LIMIT 1',(str(path),len(prefix),prefix)).fetchone()
    if occupied:raise ValueError('Original location has a registry entry; review it before undo')


def undo(operation_id, *, confirm=False):
    with _lock:
        item = next((x for x in history() if x['id'] == operation_id), None)
        if not item or item['state'] not in {'done', 'undo_preview'}:
            raise ValueError('No completed operation available to undo')
        source, dest = Path(item['old_path']), Path(item['new_path'])
        authorized_local_path(str(dest))
        if not dest.exists() or (item['action'] != 'mkdir' and fingerprint(dest) != item.get('after')):
            raise ValueError('Destination changed since the operation; undo refused')
        if item['action'] in {'rename','move'}:
            authorized_local_path(str(source))
            _validate_restore_destination(source)
        archive=_undo_archive_path(item,dest) if item['action']=='copy' else None
        if archive is not None:
            authorized_local_path(str(archive))
            item['undo_archive_path']=str(archive)
        if not confirm:
            save(item, 'undo_preview')
            return {'needs_confirm': True, 'operation_id': operation_id, 'old_path': str(dest),
                    'new_path': str(archive if archive is not None else source), 'action': 'archive_copy' if item['action'] == 'copy' else 'undo_' + item['action'],
                    'condition': 'Created folder is removed only when empty' if item['action'] == 'mkdir' else 'Output must be unchanged'}
        if item['state'] != 'undo_preview':
            raise ValueError('Preview this undo before confirming')
        item = save(item, 'undo_prepared')
        try:
            if item['action'] == 'mkdir':
                dest.rmdir()  # Empty only; foreign files are never deleted.
            elif item['action'] == 'copy':
                archive = _undo_archive_path(item,dest)
                authorized_local_path(str(archive))
                archive.parent.mkdir(parents=True, exist_ok=True)
                rename_no_replace(dest, archive)
                unregister_owned_copy(dest)
                item['recovery_path'] = str(archive)
            else:
                authorized_local_path(str(source))
                rename_no_replace(dest, source)
                sync_paths(dest, source, directory=item['directory'])
            return save(item, 'undone')
        except Exception as exc:
            save(item, 'undo_needs_recovery', str(exc))
            raise
