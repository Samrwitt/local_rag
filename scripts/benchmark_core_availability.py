"""Offline API benchmark on a controlled copy of a real repository document.

Optional --baseline-ref loads just retrieval functions from that Git revision.
No originals, user index, settings, model server or network are modified.
"""
from __future__ import annotations
import argparse
import ast
import asyncio
import json
import resource
import shutil
import statistics
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import httpx
import numpy as np
from local_rag import server, store, vector_index
from local_rag.retrieval import verified
from local_rag.store import sqlite_store


def old_function(ref, file, name, namespace):
    source = subprocess.check_output(['git', 'show', f'{ref}:{file}'], text=True)
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    code = compile(ast.Module(body=[node], type_ignores=[]), file, 'exec')
    temporary = dict(namespace)
    exec(code, temporary)
    return temporary[name]


async def measure(repetitions):
    times, correct, errors = [], 0, 0
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
        for _ in range(repetitions):
            start = time.perf_counter()
            try:
                response = await client.post('/api/query', json={'question': 'find MODEL_STACK.md', 'mode': 'local'})
                correct += int(response.status_code == 200 and any(s.get('name') == 'MODEL_STACK.md' for s in response.json().get('sources', [])))
                errors += int(response.status_code != 200)
            except Exception:
                errors += 1
            times.append((time.perf_counter() - start) * 1000)
    return {'queries': repetitions, 'correct_source_responses': correct, 'errors': errors,
            'median_ms': round(statistics.median(times), 3),
            'p95_ms': round(sorted(times)[max(0, int(np.ceil(.95 * len(times))) - 1)], 3),
            'cold_first_ms': round(times[0], 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-ref')
    parser.add_argument('--repetitions', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 1000:
        parser.error('repetitions must be 1–1000')
    with tempfile.TemporaryDirectory(prefix='shelf_benchmark_') as folder, ExitStack() as stack:
        root = Path(folder)
        file = root / 'MODEL_STACK.md'
        shutil.copyfile(Path(__file__).resolve().parents[1] / 'workflow/MODEL_STACK.md', file)
        stack.enter_context(patch.object(sqlite_store, 'INDEX_PATH', root / 'index.sqlite'))
        store.register_stub({'path': str(file), 'name': file.name, 'kind': 'text', 'status': 'active'})
        with store.connect() as conn:
            conn.execute('INSERT INTO chunks(path, ordinal, text, kind) VALUES (?, 0, ?, ?)', (str(file), file.read_text(), 'text'))
            conn.commit()
        if args.baseline_ref:
            for module, name, filename in [(verified, '_doc_candidates', 'local_rag/retrieval/verified.py'),
                                            (vector_index, 'get_index', 'local_rag/vector_index.py')]:
                stack.enter_context(patch.object(module, name, old_function(args.baseline_ref, filename, name, vars(module))))
        vector_index.invalidate()
        stack.enter_context(patch('local_rag.embedder.embed_query', side_effect=RuntimeError('model unavailable')))
        stack.enter_context(patch('local_rag.kb.dense_vectors', return_value=np.zeros((0, 384))))
        stack.enter_context(patch('local_rag.server.get_ai_status', return_value={'reachable': False}))
        stack.enter_context(patch.dict('os.environ', {'SHELF_ENABLE_QWEN_RERANK': '0'}))
        result = asyncio.run(measure(args.repetitions))
        vector_index.invalidate()
    result.update({'baseline_ref': args.baseline_ref, 'fixture': 'controlled copy of workflow/MODEL_STACK.md',
                   'condition': 'no document vectors, query embedder unavailable, local mode; no LLM',
                   'peak_python_rss_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
                   'process_cpu_seconds': round(time.process_time(), 3)})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
