"""Read the existing local index and report latency, RSS and opaque result digests.

Run serially with identical arguments; --baseline-ref swaps only document candidate
and vector-loading functions. No document contents or file paths are printed.
"""
import argparse
import hashlib
import json
import resource
import math
import statistics
from pathlib import Path
import time
from contextlib import ExitStack
from unittest.mock import patch

from benchmark_core_availability import old_function
from local_rag import store, vector_index
from local_rag.answer import ask_verified
from local_rag.performance import profile_request
from local_rag.retrieval import verified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-ref')
    parser.add_argument('--question', default='find research proposal')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--registered-filename', action='store_true', help='Choose an existing registered PDF basename without printing it')
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 100:
        parser.error('repetitions must be 1–100')
    with store.connect() as conn:
        files = conn.execute('SELECT COUNT(*) FROM files').fetchone()[0]
        chunks = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        if args.registered_filename:
            chosen = next((row for row in conn.execute("SELECT path,name FROM files WHERE kind='pdf' AND status NOT IN ('missing','error') ORDER BY path") if Path(row['path']).is_file()), None)
            if chosen is None:
                raise SystemExit('No available registered PDF; no files changed')
            args.question = 'find ' + chosen['name']
    runs = []
    measured_ask = profile_request(ask_verified)
    with ExitStack() as stack:
        if args.baseline_ref:
            for module, name, filename in [(verified, '_doc_candidates', 'local_rag/retrieval/verified.py'),
                                            (vector_index, 'get_index', 'local_rag/vector_index.py')]:
                stack.enter_context(patch.object(module, name, old_function(args.baseline_ref, filename, name, vars(module))))
        vector_index.invalidate()
        for i in range(args.repetitions):
            start = time.perf_counter()
            result = measured_ask(args.question, k=5)
            hits = result.get('sources') or []
            digest = hashlib.sha256(json.dumps([(h.get('path'), h.get('ordinal')) for h in hits]).encode()).hexdigest()
            runs.append({'iteration': i+1, 'seconds': round(time.perf_counter()-start, 3), 'stage_timings_ms':result.get('timings_ms',{}), 'source_count':len(hits), 'expected_source_present':any(hit.get('name')==chosen['name'] for hit in hits) if args.registered_filename else None, 'result_digest':digest})
    durations = [run['seconds'] for run in runs]
    metrics = {'cold_first_seconds':durations[0], 'median_seconds':statistics.median(durations),
               'p95_seconds':sorted(durations)[math.ceil(.95*len(durations))-1],
               'source_order_stable':len({run['result_digest'] for run in runs})==1}
    if len(durations) > 1:
        warm=durations[1:]
        metrics.update({'warm_median_seconds':statistics.median(warm),
                        'warm_p95_seconds':sorted(warm)[math.ceil(.95*len(warm))-1]})
    print(json.dumps({'metrics':metrics, 'baseline_ref':args.baseline_ref, 'registered_files':files, 'chunks':chunks,
                      'runs':runs,'peak_python_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                      'process_cpu_seconds':round(time.process_time(),3)},indent=2))


if __name__ == '__main__':
    main()
