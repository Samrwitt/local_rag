"""Read the existing local index and report latency, RSS and opaque result digests.

Run serially with identical arguments; --baseline-ref swaps only document candidate
and vector-loading functions. No document contents or file paths are printed.
"""
import argparse
import hashlib
import json
import resource
import time
from contextlib import ExitStack
from unittest.mock import patch

from benchmark_core_availability import old_function
from local_rag import store, vector_index
from local_rag.answer import ask_verified
from local_rag.retrieval import verified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-ref')
    parser.add_argument('--question', default='find research proposal')
    parser.add_argument('--repetitions', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 100:
        parser.error('repetitions must be 1–100')
    with store.connect() as conn:
        files = conn.execute('SELECT COUNT(*) FROM files').fetchone()[0]
        chunks = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
    runs = []
    with ExitStack() as stack:
        if args.baseline_ref:
            for module, name, filename in [(verified, '_doc_candidates', 'local_rag/retrieval/verified.py'),
                                            (vector_index, 'get_index', 'local_rag/vector_index.py')]:
                stack.enter_context(patch.object(module, name, old_function(args.baseline_ref, filename, name, vars(module))))
        vector_index.invalidate()
        for i in range(args.repetitions):
            start = time.perf_counter()
            result = ask_verified(args.question, k=5)
            hits = result.get('sources') or []
            digest = hashlib.sha256(json.dumps([(h.get('path'), h.get('ordinal')) for h in hits]).encode()).hexdigest()
            runs.append({'iteration': i+1, 'seconds': round(time.perf_counter()-start, 3), 'source_count':len(hits), 'result_digest':digest})
    print(json.dumps({'baseline_ref':args.baseline_ref, 'registered_files':files, 'chunks':chunks,
                      'runs':runs,'peak_python_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                      'process_cpu_seconds':round(time.process_time(),3)},indent=2))


if __name__ == '__main__':
    main()
