# Phase 16 — Performance core (content answers + org)

## Scope (user-locked)
1. Answer questions about **written content** with the **source file**.
2. Images: **metadata + OCR text only** when vision conflicts with speed (no Florence / vision LLM by default).
3. **Rename / move / create folder** fully usable under Advanced access.
4. Advanced vision/search features deferred.

## Existing assessment
Retrieval returned relevant files but stopped at filename lists. OCR/LLM paths re-processed rich cached text and hung (~300s) with tools+images.

## Solution
- Intent classification keeps retrieval ≠ final answer for extraction/language.
- Enrichment: chunks before OCR; never re-OCR when text is already rich.
- Fast paths: `extraction_direct_answer`, `language_direct_answer` (no LLM).
- LLM: 45s timeout, no vision payload when text exists, tools only on incomplete retry.
- File ops: rename + move + mkdir with confirm/apply.

## Modified files
- `local_rag/content_inspect.py`
- `local_rag/server.py`
- `local_rag/local_ai.py`
- `local_rag/file_actions.py`
- `local_rag/ops/hardware.py`
- `tests/test_question_intent_answers.py`
- `tests/test_file_actions_org.py`

## Tests (actual)
```
PYTHONPATH=. .venv/bin/python -m unittest tests.test_question_intent_answers tests.test_file_actions_org -v
→ 13 OK

curl POST /api/query "What is my passport number?"
→ 200 in ~22s; answer EP7211588 from passport.jpg; llm_skipped=text_extraction

curl POST /api/query "What language is my cost sharing letter on?"
→ 200 in ~18s; English from PDF text; llm_skipped=language_detector
```

## Remaining limitations
- End-to-end still ~18–22s mostly in retrieval/ask_verified (extract itself ~0.2–0.4s).
- Copy / smart auto-arrange still next phase.
- Heavy vision (Florence, SigLIP search, VL) deferred.
- Language ranking may prefer a secondary cost-sharing PDF copy; answer still text-grounded.

## Next
Trim retrieval latency for content asks; broaden extraction field coverage; UAT rename/move in desktop UI.

## 2026-12-10 — Safety and embedding-failure corrections (current run)

The attached Shelf V1 request supersedes the earlier narrow scope: general-purpose analysis,
copy/folder operations and safe undo are retained requirements, not automatically deferred.
The earlier 106/109 dashboard is historical; it does not verify this expanded acceptance scope.
Existing uncommitted work was preserved. HEAD advanced externally during this run; the agent
issued no git commit commands.

### Existing assessment and changes
- `/api/files/rename` accepted confirmation without a prior preview and accepted changed items.
  Confirmation now requires the exact pending plan (409 on mismatch).
- Mutation helpers lacked canonical path authorization. Shared `path_access.py` checks source
  and destination at application time in both API and conversational paths.
- Unknown actions fell through to rename. They now fail. Dangling destination symlinks are
  conflicts. Names containing path separators/control characters are rejected.
- Document candidates depended on successful query embedding, and the dense-index cache
  excluded chunks without vectors. All chunk rows now remain available to lexical search;
  query embedding failures/dimension mismatch leave BM25, filename and FTS paths usable.
- Legacy search accepts no query vector with a lexical overlap threshold. KB embedding failure
  also leaves lexical retrieval available.

### Modified files in these batches
`local_rag/server.py`, `local_rag/file_actions.py`, `local_rag/path_access.py`,
`local_rag/retrieval/verified.py`, `local_rag/vector_index.py`,
`local_rag/store/sqlite_store.py`, `tests/test_file_actions_org.py`,
`tests/test_file_action_safety.py`, `tests/test_embedding_failure_retrieval.py`.

### Actual validation
- `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m unittest tests.test_file_actions_org tests.test_question_intent_answers -v`: **15 passed**, 13.613s.
- `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m unittest tests.test_embedding_failure_retrieval tests.test_search_retrieval tests.test_file_actions_org tests.test_question_intent_answers -v`: **24 passed**, 11.010s (before adding query API test).
- `tests.test_file_action_safety`, outside sandbox: **7 passed**, 0.184s. Actual HTTP ASGI endpoint, real temporary filesystem, mocked authorization configuration/index notification; not real private corpus or desktop UAT.
- `tests.test_embedding_failure_retrieval`, outside sandbox: **7 passed**, 2.566s; includes actual `/api/query` with failing embedder and absent vectors. Synthetic text fixture; does not establish real-corpus recall.
- Sandbox TestClient and ASGI attempts hung. Bounded diagnostics captured event-loop/worker waits; same API tests passed outside sandbox. Initial org test failed because its temporary root was not authorized; fixture corrected to authorize only that root.
- Full regression run pending at time of this entry. These timings are test-suite elapsed times, not product latency benchmarks.

### Remaining limitations and next task
No before/after real-corpus performance claim yet. Prior report's 18–22s query timings were
not remeasured in this batch. Folder copy/rename, durable operation recovery/history, safe undo,
comprehensive qualitative/numeric analysis and desktop UAT remain unverified/incomplete.
Next: audit model-tool chat scoping, then profile actual query stages and establish a reusable
real-file benchmark. Never treat these safety/availability tests as V1 completion.

### Tool-scope correction
- Found that model retry tools could search/read the entire library despite chat attachments.
  `scoped_tool_executor` binds the server-selected attachment set with a ContextVar; model
  arguments cannot override it. SQL file resolution and metadata filtering apply scope before
  LIMIT; file search receives the same scope. Empty attachments grant no file access.
- Fixed image inspection's nonexistent `meta_json` column to use `enrichment_json`.
- `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m unittest tests.test_ai_tool_scope tests.test_local_ai_unified -v`: **12 passed**, 0.382s.
- Modified: `local_rag/ai_tools.py`, `local_rag/server.py`, `tests/test_ai_tool_scope.py`.
- Initial full offline regression: **133 tests**, **1 failure**, **1 skip**, 158.807s.
  Failure was a historical model-default test expecting Qwen 4B, inconsistent with documented
  Qwen3.5-0.8B default. Corrected `tests/test_model_stack.py`; final run pending.

### Controlled real-document before/after measurement
`HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/benchmark_core_availability.py [--baseline-ref e5607de]`
ran outside sandbox. Uses an isolated index and a copy of the actual repository
`workflow/MODEL_STACK.md`, without vectors and with an unavailable query embedder. Baseline
loads only the old document-candidate and vector-index functions; other code is current.
Twenty sequential `/api/query` requests per fresh process, local mode, no LLM. The experiment
measures one retained failure-path capability, not semantic recall or substantive content QA.

| Measurement | Before | After |
|---|---:|---:|
| Requested-source responses | 0/20 | 20/20 |
| HTTP errors | 0 | 0 |
| Median ms | 11.295 | 19.477 |
| p95 ms | 14.586 | 27.275 |
| First request ms | 134.470 | 115.188 |
| Peak Python RSS MiB (whole process) | 79.28 | 81.62 |
| Process CPU seconds (whole run/imports) | 2.616 | 2.583 |

The old path was faster because it returned no files. The additional work restores correctness
while remaining under the proposed exact-search target in this small case. RSS excludes model
servers, UI and system memory. No general speedup, production RAM target or personal-corpus
accuracy claim follows. Raw outputs remain in `/tmp/shelf-availability-{before,after}.json`.

### Current V1 functionality verification matrix
Statuses below describe current evidence, superseding any implication that historical unit
coverage verifies the expanded V1 request. "Partially implemented" includes working code whose
full acceptance surface has not been exercised in this run.

| Retained capability | Classification | Evidence / missing verification |
|---|---|---|
| Filename/text retrieval without embeddings | Verified and working for tested API cases | 7 failure-path tests + real repository document API comparison; large-corpus quality unverified |
| Preview-bound API rename | Verified and working for tested API cases | 7 safety tests; actual temporary files; index notification mocked |
| Broader file/folder management | Partially implemented | move/mkdir exist; folder copy/rename, persistent history/recovery and safe undo incomplete |
| Source-grounded written-content QA | Partially implemented | intent/extraction tests pass; unseen real PDF/Office/Amharic and multi-doc QA not accepted in this run |
| General-purpose collection analysis | Partially implemented | metadata statistics and basic calculator exist; complete spreadsheet/collection statistics/synthesis not established; top-k tools insufficient for exhaustive analysis |
| Image metadata/OCR | Partially implemented | existing extraction and regression paths; real corpus OCR accuracy, IPTC/XMP/GPS coverage not remeasured |
| Conditional visual understanding | Deferred by default | heavy vision disabled unless explicitly enabled; no quality claim |
| Query/follow-up understanding | Partially implemented | existing normalization/conversation tests; unseen multilingual acceptance outstanding |
| Incremental/background indexing | Working but requires optimization | existing concurrent regression coverage; large real corpus responsiveness/throughput pending |
| Audio/video metadata | Partially implemented | metadata-oriented contract tests; broad real media metadata verification pending |
| Qwen3.5-0.8B inference | Working but requires optimization | selected default; no new cold/warm/quantization/runtime benchmark in this run |
| Model-tool attachment isolation | Implemented, focused tests pass | 7 scope tests including duplicate names and attempted argument override; full model-generated retry UAT outstanding |
| Desktop usability / streaming / startup | Blocked for human acceptance | no GUI/nontechnical user session in this run; API tests do not establish desktop usability |
| Final performance/accuracy acceptance | Blocked | comparable labeled personal-file corpus and human correctness/UAT assessment not yet completed |

### Practical remaining acceptance checklist
- On a controlled copy of an authorized folder, index PDF, DOCX, XLSX, PPTX, CSV, text,
  Markdown, English/Amharic scans, screenshots and media. Record per-file status and failures.
- Ask unseen extraction, summary, comparison, follow-up and missing-evidence questions. Open
  every cited file/page/sheet/cell; check each factual claim against the source.
- Check full-folder numeric totals/averages/rankings against independently calculated results;
  include duplicates, mixed currencies/units, missing rows, >20 files and incomplete indexing.
- Preview and confirm rename/move/mkdir on copies, then test conflict/symlink/permission
  changes between preview and execution. Copy/folder rename/history/undo remain incomplete.
- Query during discovery/OCR/embedding, pause/resume/cancel, restart an interrupted job, and
  verify unchanged-file extraction is not repeated. Measure median/p95, time to first token,
  throughput, peak application+model memory, CPU and UI responsiveness.
- Disable models/network and confirm search remains available. Attempt model-tool requests for
  unattached files; confirm no evidence leaks across chats.
- Have a nontechnical user complete the desktop checklist; retain task 108/109 as pending.

### Real-index profile and reuse correction
- Read-only query of existing index: **279,878 files, 23,559 chunks**. `cProfile` on
  `ask_verified('find research proposal', k=5)` took 27.901s; 13.488s in lexical build,
  4.799s in legacy search. Profiling adds overhead; do not compare this number directly
  with unprofiled requests.
- Cache BM25 preprocessing once per dense-index snapshot and attachment scope; retain only
  one scope. Preserve scoped IDF/ranking. Avoid allocating a union set for each n-gram match.
- SQLite chunk INSERT/UPDATE/DELETE triggers increment `meta.chunks_revision`. Cache keys
  include database identity and revision, so same-ID/same-count edits invalidate correctly.
  Triggers install automatically on database open; no original files or vectors are changed.
- `tests.test_lexical_cache`: **5 passed**, 0.037s. Tests compare cached/fresh ranking, scope
  changes, no redundant build, new snapshot and actual SQLite in-place edit/deletion.
- Initial post-change unprofiled runs: 15.152s cold, 4.671s/4.872s warm; 3 sources each;
  peak Python RSS 1657.36 MiB. Comparable scripted before/after rerun recorded below.

### Calculator precision and resource bounds
- Existing calculator converted decimal literals to floats, rounded all outputs to six
  significant digits and treated tiny positive results as zero. This could corrupt amounts
  and identifiers used in calculations.
- Use Decimal parsed from original literal text, bounded integer powers and numeric magnitude,
  with explicit disclosure if the 512-digit arithmetic context rounds a result. No executable
  code, shell access, model arithmetic or dependencies added.
- `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m unittest tests.test_calculator_precision tests.test_local_ai_unified -v`: **9 passed**, 0.025s.
- Tests cover cents, large integers, tiny values, terminating/repeating fractions, unsafe
  exponent chains, division by zero and rejected code. This improves the calculator, not
  complete spreadsheet/collection analysis.

### Regression checkpoint before lexical/cache/calculator changes
Full offline suite after tool scoping/model assertion corrections: **141 tests run, OK,
1 optional Florence test skipped**, 61.782s. Final validation after latest batch pending.

### Comparable unprofiled real-index retrieval measurements
Command: `HF_HUB_OFFLINE=1 SHELF_ENABLE_QWEN_RERANK=0 SHELF_ENABLE_CLIP=0 PYTHONPATH=. .venv/bin/python scripts/benchmark_retrieval.py [--baseline-ref d9ee659]`.
Separate fresh processes, baseline then updated serially, same existing 279,878-file /
23,559-chunk index, same query, 3 repetitions, no generative answer. Baseline swaps only old
candidate/vector-loader functions into current code. Raw outputs:
`/tmp/shelf-retrieval-before.json`, `/tmp/shelf-retrieval-after.json`.

| Metric | Before | After |
|---|---:|---:|
| First/cold retrieval seconds | 14.368 | 14.713 |
| Warm retrieval 1 seconds | 14.561 | 5.196 |
| Warm retrieval 2 seconds | 15.426 | 4.636 |
| Peak Python RSS MiB | 1666.82 | 1670.00 |
| Whole-process CPU seconds | 49.400 | 29.191 |
| Sources per query | 3 | 3 |

Opaque digests of ordered source paths/ordinals match for all six runs. This verifies
result consistency for one query, not retrieval relevance or answer correctness. Cold latency
is effectively unchanged; warm mean improves ~67.2%. Only two warm samples: no p95 claim.
Peak RSS is whole Python process, excludes Ollama/UI, and is not average resident memory.
Real-index latency remains above targets; next bottlenecks include repeated legacy scan and
per-query metadata construction. Do not claim the 18–22s content-QA path is fully fixed.

### Final safety additions
- Atomic no-overwrite file renaming now uses Linux renameat2 / Windows no-replace rename;
  other platforms reserve via hard link. Destination creation after validation cannot erase
  another file. Two temporary-file tests pass (0.009s). Non-Linux fallback is unverified on
  target OS and may leave both names if unlink fails; cross-filesystem moves remain unsupported.
- Custom native/OpenAI-compatible model endpoints now require `external_llm` consent when
  outside loopback, enforced in query API and inference helpers before payload transmission.
  Invalid schemes/embedded credentials are rejected. Local mode remains usable without consent.
  Focused helper tests passed; final query-API privacy test included in affected-suite run.
- Corrupt/nonfinite/mixed-dimension document vectors no longer prevent lexical search.
  Mixed dimensions conservatively disable the dense matrix until the index is repaired.
- Additional files: `local_rag/safe_move.py`, `local_rag/inference_access.py`,
  `local_rag/lexical.py`, `tests/test_safe_move.py`, `tests/test_inference_access.py`,
  `tests/test_calculator_precision.py`, `tests/test_lexical_cache.py`,
  `scripts/benchmark_core_availability.py`, `scripts/benchmark_retrieval.py`,
  `workflow/phases/16_core_verification.md`.
- Full suite after lexical/Decimal/vector fixes: **151 tests run, OK, 1 optional vision skip**,
  59.266s. Atomic rename and endpoint-consent additions were made afterward; affected-suite
  verification recorded below. `git diff --check` passed.

### Explicit remaining release limitations
This is an implemented correction/performance batch, not completed Shelf V1 acceptance.
Real personal-file OCR/Office/Amharic QA coverage, complete collection analysis, file/folder
copy/rename breadth, persistent action history/recovery/undo, actual desktop UAT, Qwen
cold/warm/quantization comparisons and startup/throughput/full-system resource benchmarks
remain outstanding. No personal file contents or paths were printed in profiling outputs,
no original files were modified, no model downloads or heavyweight dependencies were added,
and no commits were issued by this agent. The external HEAD advances are preserved.

### Final affected-suite result
`HF_HUB_OFFLINE=1 SHELF_ENABLE_QWEN_RERANK=0 PYTHONPATH=. .venv/bin/python -m unittest tests.test_inference_access tests.test_safe_move tests.test_file_action_safety tests.test_file_actions_org tests.test_embedding_failure_retrieval tests.test_lexical_cache tests.test_calculator_precision tests.test_local_ai_unified -v`
(outside sandbox): **41 passed**, 6.991s, including `/api/query` external endpoint rejection
before runtime setup. Final complete discovery run follows this entry.

### Current configured model/features
Code defaults (not a new model-quality benchmark): `qwen3.5:0.8b` via Ollama; thinking off;
low/medium-RAM unified profile sets context 1536 and output 256 tokens, overridable by explicit
configuration. Native extraction, FTS, MiniLM ONNX, RapidOCR/Tesseract and metadata remain
available. Florence, GeoCLIP, CLIP/SigLIP, PaddleOCR, Qwen embeddings/reranking and Qwen-VL
are disabled by default, retained as opt-ins. Audio/video remain metadata-only. No quantization,
model weights or inference runtime was replaced in this run. A larger model was not introduced.

### Final complete regression result
`HF_HUB_OFFLINE=1 SHELF_FAST_INDEX=1 SHELF_ENABLE_FLORENCE=0 SHELF_ENABLE_PADDLEOCR=0 SHELF_ENABLE_QWEN_RERANK=0 PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v`
ran outside sandbox: **160 tests run, 159 passed, 1 optional Florence integration skip**,
**59.176s**, exit 0. Includes all final endpoint-consent, atomic-rename, lexical-cache,
corrupt-vector, calculator, query API and existing regressions. Final `git diff --check` passed.
Raw test log: `/tmp/shelf-core-acceptance-tests.log`. No further source changes after this run.
The expanded V1 matrix above remains PARTIAL despite passing automated regressions.

## Continuation — collection analysis implementation (2026-12-10)
Existing assessment: the router rejected numeric requests as unsupported before tools could run;
`analytics.py` only counted library metadata. Added `collection_analysis.py` with complete SQL
scope enumeration, CSV/TSV/XLSX/XLSM cell analysis, Decimal aggregation/statistics/frequency,
explicit grouping, currency/unit partitions, optional record keys with conflict detection,
exact-file-copy deduplication, signature-validated persistent extraction reuse, source row/cell
anchors and explicit excluded/missing/invalid/cancelled coverage. No semantic top-k cap.
`/api/analyze`, the model's scope-bound `collection_analysis` tool and schema-aware natural
query fast paths use this backend. Qualitative summary/compare enumerate every indexed chunk
and return attributed excerpts plus lexical distributions; they do not claim unverified
qualitative synthesis. Ambiguous metric names ask which actual column to use.

Validation: `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m unittest tests.test_collection_analysis -v`
(outside sandbox): **8 passed**, 1.242s. Includes 35 data files plus exact copy, currency and
invalid values, conflicting keys, cache refresh, empty/cancelled coverage, 25-document comparison
and actual `/api/query` returning calculated average with source rather than filenames.
Synthetic test corpus, not comprehensive real-file analysis acceptance. Limitations: currently
materializes one table's rows/JSON and aggregate values; incremental large-table execution,
qualitative synthesis, schema matching for complex natural questions and broader real Office
corpora require further work. No complete-V1 or complete-general-analysis claim.

### Continuation — durable file operations and content coverage
- Added `operation_history.py` durable prepared/filesystem-done/completed/recovery states;
  regular-file and folder rename/move/copy, descendant index synchronization, conservative
  interrupted-operation/undo reconciliation, preview-required undo and edit detection.
  Copy undo archives the owned copy; it never deletes the original. Empty-folder undo uses
  rmdir. Batch arrangement undo processes operations in reverse order.
- Fixed moved file attachment links, including preserving required attached_at timestamps.
  Initial new test caught missing timestamps; corrected and rerun.
- Exposed history/recovery/undo endpoints and desktop history/review controls. Cancel now clears
  server-side pending plans rather than only hiding the preview in the browser.
- `tests.test_operation_history` + `tests.test_collection_analysis`: **16 passed**, 1.897s.
  Operation tests use controlled copies of actual workflow/MODEL_STACK.md and real SQLite;
  simulate index-sync interruption and interrupted undo without touching originals.
- Removed native Office sheet/row/slide caps; preserve slide order and actual numbers, XLSX
  inline strings and sheet/cell anchors, final DOCX sections beyond 200k characters.
  Replaced unrelated-cell spreadsheet totals with explicit table coverage metadata.
- Tightened identifier extraction to the requested label and removed unlabeled first/last-date
  guessing. Existing 12 extraction/intent tests and 6 new content-coverage tests pass.
- Exact filename lookup now uses SQL name/path indexes before optional embedding/BM25. File
  queries skip curated-KB work that previously ran and was then discarded. 11 retrieval/API
  regressions pass (4.497s). Real-index benchmark and full suite results pending.
- Limits remain: cross-device moves, untrusted concurrent directory-tree changes, extensive
  content-based organization and real desktop interaction need further verification. Recovery
  refuses ambiguous states for manual review; it never retries destructive filesystem work.
