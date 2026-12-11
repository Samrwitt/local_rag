# Phase 16 — Performance core (content answers + org)

Latest follow-up: [General question execution audit and verification](general_question_pipeline.md).
The new generalized-intelligence request is **not accepted**: runtime/scope/investigation
corrections are implemented, but actual-document QA, completeness and semantic planning still
fail. Historical retained-core readiness statements below do not establish that broader goal.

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

## 2026-12-11 — Resumed V1 verification (authoritative current assessment)

This section supersedes the narrow opening scope and older completion counts. The full
retained V1 request remains the acceptance scope. **V1 is partially verified and is not
release-complete.** Targeted automated browser acceptance is ready to repeat; human UAT
has not occurred. No agent Git commits, branch changes, resets or staging were performed.
`main` and `legacy-multi-model` were observed and preserved. Existing user changes were kept.

### Existing assessment, implementation and corrections

The continuation already contained complete-scope table aggregation, collection evidence
summaries, operation history/recovery/undo, broader native Office extraction, exact-name
SQL retrieval and request-stage profiling. These were exercised rather than assumed correct.
The current pass found and corrected additional failures:

- Conditional questions could produce an unfiltered calculation. Added validated row
  predicates, numeric threshold/year interpretation, three-valued missing-data handling,
  unknown-condition clarification, and an explicit block on model planning around unresolved
  conditions. Typed predicates also support equality, contains, numeric comparison and ISO
  dates. Unsupported natural category, range, currency-bound and semantic-summary conditions
  ask for clarification; they are not silently discarded. This is conservative interpretation,
  not universal natural-language predicate understanding.
- Explicit filenames now narrow the collection; unknown or duplicate names require source
  selection. Follow-up numeric questions retain the selected source set and filters, still
  intersected with the current chat's authorized attachments.
- Model-invented record keys could remove legitimate repeated records. Tool execution now
  binds the user's question and accepts such keys only when deduplication and those keys
  were requested. Deterministic table analysis still documents exact-copy deduplication,
  conflicts and the possibility of repeated records without an explicitly chosen key.
- Actual Firefox testing found that a successful rename's result was cleared by the following
  chat refresh. The result is now displayed after refresh; the repeated browser workflow
  verified the visible outcome and successful restoration by undo.
- Live Qwen comparison initially preserved all four numbers and both filenames but falsely
  reinterpreted retention duration as a termination right. This is a **failed semantic case**,
  despite its passing lexical check. Answer guidance now requires preserving source terms,
  measured quantities and relationships. The benchmark includes a targeted meaning check;
  that check is still not comprehensive semantic validation.

Retained implementation assessed in this continuation includes:

- CSV/TSV and all stored XLSX rows/sheets; explicit header row/sheet selection, streaming
  sparse XLSX parsing, cell anchors, formula-cache absence disclosed, currency/percent/ID
  format preservation; no spreadsheet macro/formula execution or unrelated-cell totals.
- Decimal sums, means, median, min/max, counts, frequencies, descriptive statistics including
  variance/stddev, grouping, currency/unit partitions, duplicate/conflict/invalid-data coverage,
  source evidence and local extraction caching. Generic labeled written records are supported;
  arbitrary prose numbers are not treated as a table. Repeated labels require disambiguation.
- All-file qualitative evidence enumeration with source-attributed excerpts. Optional bounded
  local synthesis refuses to silently omit files exceeding the verified context budget.
  This does **not** establish exhaustive semantic interpretation of every page.
- Native DOCX/PPTX/text coverage caps removed, requested-label ID/date/amount/email extraction,
  paragraph-break values, direct single-attached-file answers without embeddings, multi-fact
  summary/comparison formatting and typo-aware analytical metric matching.
- Durable operation preparation/filesystem/index journal states, conservative interrupted-job
  reconciliation, no-overwrite moves/copies, descendant index/chat synchronization, previewed
  undo, reverse-order batch undo, copied-output archival and server-side plan cancellation.
  Content-derived headings and type/date organization produce reviewable explicit plans.
- Indexed exact-name lookup, cached lexical/vector-failure fallback, bounded interactive
  indexing waits and inclusive request-stage timings. Timings are nested, not additive;
  stages with no work need not appear. Retrieval and inference are distinct measurements.
- Florence/advanced visual inference remains opt-in; audio/video remain metadata-only.
  Browser fonts no longer require a remote font service.

Current-pass modified files: `local_rag/collection_analysis.py`, new
`local_rag/record_filters.py`, `local_rag/ai_tools.py`, `local_rag/server.py`,
`local_rag/answer.py`, `local_rag/store/sqlite_store.py`, `static/index.html`, `tests/test_collection_analysis.py`,
`tests/test_ai_tool_scope.py`, new `tests/test_legacy_token_matching.py`, `scripts/benchmark_retrieval.py`,
`scripts/benchmark_qwen_core.py` and the workflow documents. Earlier continuation modules
include `operation_history.py`, `performance.py`, extraction/store/file-action changes and
browser/concurrency/real-document verification scripts already present in the working tree.

### Actual tests and reproducible commands

All mutations used controlled temporary copies. Private originals were read only; no private
fixtures, filenames, source values or raw OCR text were added to this report. `/tmp` evidence
from the previous day was absent on resume; fresh outputs below were regenerated. Older
metrics elsewhere in this report remain historical, not revalidated artifacts.

```sh
HF_HUB_OFFLINE=1 SHELF_FAST_INDEX=1 SHELF_ENABLE_FLORENCE=0 \
SHELF_ENABLE_PADDLEOCR=0 SHELF_ENABLE_QWEN_RERANK=0 PYTHONPATH=. \
.venv/bin/python -m unittest discover -s tests -v
```

- First current full run: **202 tests run, OK, one optional vision skip, 52.835 seconds**.
- Final full run after the last corrections: **204 tests run, OK, one optional vision skip, 60.680 seconds**. A subsequent focused check covers final filename disambiguation and bound guards..
- Focused collection tests: **19 passed**, 1.202 seconds. Later collection/tool tests:
  **27 passed**, 2.113 seconds. Includes actual query API, 35-file aggregation beyond top-k,
  exact-copy/conflicting-record handling, grouping/ranking, late cells, unknown filters,
  missing predicate values, named-source scope and follow-up context.
- Final affected collection/UI API checkpoint: **26 passed**, 1.844 seconds. After source-path and partial-number safeguards, **53 affected collection/tool/content tests passed**, 3.146 seconds.
- `node --check /tmp/shelf-ui-final.js` passed for the extracted shipped inline JavaScript.
  `git diff --check` passed before this report update; final whitespace check recorded below.
- ASGI tests stalled under the sandbox; the focused process was interrupted/repeated outside
  it and subsequent API tests ran with approved escalation. This is a test-environment
  limitation; no sandbox hang is counted as a pass.

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/verify_desktop_browser.py
```

First Firefox run failed waiting for the disappearing operation result, after calculation and
physical rename. After the UI correction the repeat passed: chat/file registry loaded;
visible mean **80** across five score tables (the attached prose file explicitly excluded);
rename preview and application; history and confirmed undo; library navigation. The original
copy was restored and the rename destination absent. AI setup/status were disabled fixtures;
calculation, API, filesystem and journal were actual. This is installed headless Firefox using
Shelf's shipped browser UI, **not human UAT or a native-webview test**.

### Fresh performance and real-file evidence

Run these serially when comparing timings; simultaneous regression/model workloads invalidate
idle latency comparisons. Existing cached models only; no pulls or new dependencies.

```sh
HF_HUB_OFFLINE=1 SHELF_FAST_INDEX=1 SHELF_ENABLE_FLORENCE=0 \
SHELF_ENABLE_PADDLEOCR=0 SHELF_ENABLE_QWEN_RERANK=0 PYTHONPATH=. \
.venv/bin/python scripts/benchmark_retrieval.py --registered-filename --repetitions 20
# Same environment for:
.venv/bin/python scripts/benchmark_concurrent_core.py
.venv/bin/python scripts/verify_real_documents.py
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/benchmark_qwen_core.py
```

| Measurement | Actual outcome | Practical limit |
|---|---|---|
| Existing index exact PDF-basename retrieval, 20 runs | Cold first 80 ms; median 51 ms; p95 61 ms; stable source order; 120.27 MiB peak Python RSS; 2.633 process CPU seconds | 279,878 registered files / 23,559 chunks. Retrieval only; a single dynamically selected existing filename, not broad semantic accuracy. |
| Copied-document API queries, idle / active / paused indexing, 20 each | Median 8.256 / 10.234 / 13.500 ms; p95 10.284 / 25.067 / 17.671 ms; expected source 20/20 in every condition | Small actual native-extraction/MiniLM workload with one-file batches; not sustained whole-corpus/OCR/model-answer concurrency. |
| Actual index job controls | Pause/resume APIs succeeded; resume made progress; cancel joined in 218 ms; six progress callbacks; 24 registered, two processed before cancellation | Not a throughput benchmark because intentional pause/cancel dominates. Six unchanged seed documents skipped without reprocessing. |
| Concurrent workload resources | 3.043 seconds elapsed; 4.736 CPU seconds, 155.6% of one core; peak Python RSS 353.26 MiB | Process measurement, not total OS/model/browser RAM. |
| Ten real-file copies: 2 each PDF, DOCX, PPTX, XLSX, OCR image | Eight produced text; one PPTX and one XLSX produced no text with a warning. Two uniquely labeled literal-field questions both returned the exact expected value plus actual supporting source | The other eight did not supply comparable unique label/value QA cases. Empty/warning outputs require inspection; do not infer complete extraction accuracy. |
| Two real OCR images | 518 / 415 extracted characters in 6.366 / 3.475 seconds, warnings 1 / 2; combined extraction about 0.203 images/sec | Extraction only, two samples, no transcription ground truth or OCR accuracy/p95 claim. |
| Populated real XLSX | 18,949 extracted characters, 1.196 seconds | Previous continuation sample was 10.524 seconds before sparse streaming; tiny sample and different session/cache conditions, not a controlled speedup claim. |
| Real-file extraction process | Peak Python RSS 625.84 MiB | Includes OCR dependencies. Full indexing throughput and full-system RAM/CPU not measured here. |

Qwen3.5:0.8b, existing compatible Ollama 0.40.21 on loopback, CPU, output cap
128 tokens: retained-prompt serial run cold fact TTFT **5.005s**, complete **6.316s**;
warm same fact TTFT **0.088s**, complete **1.443s**; comparison TTFT **1.516s**,
complete **5.097s**; missing-budget answer TTFT **1.557s**, complete **3.164s**.
The comparison retained all four values and correct retention meaning but cited only A,
so **comparison acceptance failed**. Three other minimal fact/insufficient-evidence cases
passed. No aggregate semantic accuracy, p95 or full-system model-memory claim is justified.
Native model streaming TTFT is not streaming in the shipped UI, nor full API latency.

Runtime attempts are recorded as failures: port 11435 initially absent; existing system
11434 listed Qwen but failed to load it (HTTP 500); starting the compatible binary against
the system store failed because its new manifests directory was not writable. Reusing
Shelf's existing `data/ollama-models` succeeded without a download. The temporary verification
runtime was stopped afterward. A prompt layout candidate repaired citations but omitted both
retention values; it was rejected and reverted. The retained prompt improves this measured
meaning failure but does not solve generated-comparison citation completeness.

Aggregate JSON evidence is preserved under `workflow/reports/evidence/2026-12-11/`;
Qwen answers there use public synthetic evidence only. Private real-document evidence is
counts/timings/booleans, not paths, text or values.

Fresh pre-ranker-change general retrieval (`find research proposal`), same real index,
20 serial requests: cold **12.608s**, all-run median **3.877s**, p95 **5.560s**, stable
ordered source digest throughout, **1672.36 MiB** peak Python RSS and **109.100 CPU seconds**.
Warm stage medians: interpretation **3.145ms**, vector-index reuse **31.102ms**, query
embedding reuse **0.014ms**, legacy lookup/ranking **2587.613ms**, FTS database lookup
**30.890ms**, document retrieval **3819.238ms**, reranking **0.033ms**. Nested timings
are not additive. This query does no Qwen answer generation/context synthesis.

Profiling identified repeated complete chunk tokenization in the legacy ranker. Replaced
it with query-word matches using exactly the prior ASCII token boundaries; only these
intersections affect the existing score. Reuse filename tokens within each request and
hoist invariant distinctive query terms. No new persistent token cache or scoring change.
**15 relevant retrieval/equivalence tests passed**, 5.512 seconds, including 300 deterministic
boundary-intersection cases and embedding-failure/scope/search regressions. The first focused
run accidentally left the optional reranker enabled and was interrupted; its incomplete
results are not counted. The successful repeat used the explicit lightweight settings above.

Retained ranker change, identical query/settings/index and 20 serial requests: cold
**11.016s**, all-run median **3.152s**, p95 **4.430s**, warm-only median **3.074s** and
warm p95 **4.430s**. Legacy-ranking warm median fell to **1710.391ms**. Median retrieval
improved **18.7%** and p95 **20.3%** versus the fresh pre-change run; CPU time fell from
**109.100s to 91.075s**. Peak Python RSS **1674.55 MiB** versus **1672.36 MiB** (about
2.19 MiB higher). Every before/after ordered-source digest matched. This validates ranking
stability for the measured repeated query, not general answer accuracy or diverse-query p95.
The change is retained; general retrieval still misses the subsecond target.

The previous general-query benchmark recorded warm retrieval around 4.6–5.2 seconds after
lexical caching, down from 14.6–15.4 seconds; cold retrieval remained around 14.7 seconds
and Python RSS around 1.67 GiB. The fresh exact-name result does not replace those broader
measurements or establish that general semantic retrieval is now subsecond.

### Retained V1 verification matrix

| Functionality | Status | Evidence / remaining requirement |
|---|---|---|
| Local file registry and basic metadata search | Partially verified | Existing discovery/API regressions and real registered index; broad cross-platform real-file acceptance pending. |
| Exact filename retrieval without embeddings | Verified | Failure-path/API tests, actual-index 20-run benchmark and 60/60 concurrency source checks for measured cases. |
| Lexical/semantic/paraphrase retrieval | Requires optimization | Failure fallback/cache regressions pass; historical broad-query seconds and large cold memory remain. No broad new accuracy score. |
| Written literal-field QA and clickable supporting files | Partially verified | Actual PDF/DOCX literal cases pass; direct extraction/correct-label tests and browser source chips. Extensive unseen-question/anchor UAT pending. |
| Typos, imperfect English and conversation context | Partially verified | Metric typo, selected source, filter and median follow-ups tested. Broad Amharic/mixed-language ground truth pending. |
| Summarization/comparison and grounded conclusions | Requires optimization | All-file evidence path present; initial live comparison changed meaning despite correct numbers/citations. Bounded synthesis and broader semantic QA need work. |
| Complete-scope table/statistical/financial/academic aggregation | Partially verified | 35-file tests, Decimal statistics, units, duplicates, missing/conflicting values and cell evidence. Very large/messy tables and semantic planning remain limited. |
| Analytical filters and source selection | Partially verified | Numeric/year predicates, typed filters and follow-up scope tested. Unsupported natural conditions clarify; compound unrestricted language is not implemented. |
| Long native documents and Office content | Partially verified | Late slide/sheet/row and >200k document regressions, real Office/PDF checks. Refresh existing extraction revisions; complex merged/multiple-header tables unverified. |
| File/folder rename, move, copy, batch organization | Partially verified | Filesystem tests on documentation copies, preview/ACL/conflict checks, browser rename. Cross-device/concurrent tree changes/platform UAT pending. |
| Confirmation, no overwrite and canonical authorization | Verified | API/helper regressions include changed plans, no preview, symlink escape, unknown actions and dangling destinations. Limited to tested threat/OS cases. |
| Persistent history, recovery, safe undo, index/chat sync | Partially verified | Interrupted index-sync/undo and reverse-batch tests; actual browser history/undo. Ambiguous states require manual review; created intermediate parents not fully tracked. |
| Cancellation and interactive indexing | Partially verified | Actual pause/resume/cancel APIs and concurrent search pass. OCR/LLM cancellation/resource contention and sustained indexing pending. |
| Image metadata, OCR retrieval and content QA | Partially verified | OCR/metadata tests and two actual images extracted. No human OCR/Amharic accuracy ground truth; image QA needs further real acceptance. |
| Audio/video metadata only | Partially verified | Metadata-oriented regressions; no transcription/frame analysis. Diverse real codecs/large-media UAT pending. |
| Local Qwen inference and answer composition | Requires optimization | Fresh public-evidence benchmark; runtime compatibility and semantic comparison failure recorded. Four cases cannot establish accuracy or p95. |
| Offline operation and explicit external-transfer consent | Partially verified | Consent/loopback guards and offline tests; no external file transfers during this verification. Packaged fresh-machine offline acceptance pending. |
| Stage profiling and performance targets | Partially verified | Inclusive request timings available; exact retrieval target met for measured case. Complete response, broad retrieval, startup/index throughput/full-system peaks incomplete. |
| Desktop browser workflow | Partially verified | Actual automated Firefox path passed after fixing vanishing outcome. Native webview unavailable; broader desktop scenarios pending. |
| Human user acceptance | Pending human verification | No real-user acceptance has been recorded. |
| Advanced visual inference, AV understanding, heavyweight model expansion | Deferred | Vision inference opt-in/off by default; AV content understanding excluded from retained scope. |

### Remaining limitations and next dependency-ready work

1. Keep the semantic comparison failure as a regression case; verify corrected meaning on
   additional unfamiliar evidence, including missing/contradictory facts, before broad claims.
2. Complete practical large-collection semantic synthesis with explicit coverage and resource
   limits; current all-file excerpts are an evidence overview, not comprehensive understanding.
3. Extend safe natural predicates only with actual schema/evidence and refusal tests. Very
   large table values/evidence still materialize in memory; sparse XLSX parsing alone does
   not make all aggregation streaming. Formula caches, merged/multi-header ranges need UAT.
4. Measure broad-query ranking/embedding/SQLite stages and sustained extraction/OCR/model
   concurrency serially against the same labeled corpus. Full-system RAM/CPU, startup,
   indexing throughput and response p95 remain unmeasured. Do not infer them from exact search.
5. Expand real written/image QA ground truth, Amharic, provenance anchors, file organization
   and recovery across platforms. Never use private originals for mutation tests.
6. Human UAT checklist: attach a mixed folder; ask a previously unseen literal, missing-field,
   typo and follow-up question; compare two documents and inspect each claim/source; verify a
   grouped/filter calculation manually; search during indexing and pause/resume/cancel; preview,
   apply and undo a copy/rename/move on copies; reopen history after restart. Record expected
   and actual results plus any incorrect meaning or incomplete coverage. Human UAT stays pending.

Readiness: suitable for **targeted supervised V1 evaluation**, with the above limitations
visible. Not a release acceptance or completion of the requested optimization phase.

Final post-optimization regression: **207 tests run, 206 passed, one optional vision skip**, 46.023 seconds. Final natural sheet/header directive and path-boundary guards receive an additional focused collection run below.

Final sheet/header and source-boundary collection check: **22 passed**, 1.327 seconds.
`git diff --check` and shipped inline JavaScript syntax check passed.

Retained-code exact-name repeat (20 serial requests): cold **196ms**, median **98ms**,
p95 **118ms**, expected registered source **20/20**, stable ordered source digest, peak
Python RSS **120.09MiB**. The earlier same-day run was 51ms/61ms median/p95; both are
reported rather than selecting only the faster sample. These measurements establish the
simple exact-name case remains subsecond, not identical timing across process/cache/host states.
Evidence: `evidence/2026-12-11/real-exact-retained-repeat.json`.

## Final-core request — architectural source grounding (current task)

The new final-core request supersedes earlier readiness statements. Baseline: 207-test
checkpoint, exact filename median 98ms, general repeated-query median 3.152s, and a live
comparison with correct values but missing second-source citation. Existing changes preserved.

Implemented a modular evidence contract in `local_rag/grounding.py`. Stable source IDs,
content/locator-dependent evidence IDs, claim types and strict reference selection connect
retrieval, extracted facts, calculated records, generation, source cards and saved chat metadata.
Local Qwen selects exact passages through a constrained schema; displayed factual claims are
rendered from those passages, not arbitrary generated prose decorated with citations. Unknown,
repeated, stale and missing compared-document references are rejected. Invalid output yields an
explicitly incomplete attributed overview, not a fabricated complete answer. This establishes
reference/quotation validity, not automatic semantic relevance or completeness.

Calculated groups now identify their contributing records and retain raw values, group/filter
inputs, original cell/row anchors and record digests. Deterministic literal extraction carries
an actual window that reproduces the answer. Language identification is explicitly inferred
with method and input digest. Joined indexed chunks preserve real segment positions; no guessed
PDF page numbers are introduced. Structured registry totals no longer cite a fake file path.
Collection cache entries contain selections revalidated against the current evidence, rather
than trusting cached prose. API responses and chat metadata retain claim/evidence associations;
source chips display available anchors. Unsupported generated fallback/retry prose is blocked.

Modified current-task files: new `grounding.py`, `content_inspect.py`, `collection_analysis.py`,
`retrieval/verified.py`, `server.py`, `static/index.html`, new `tests/test_grounding.py`, workflow
records and `.gitignore`. No dependency/model downloads. Four already tracked OCR `.traineddata`
files were removed only from the Git index under the explicit no-weights constraint; all four
remain on disk. Ollama/CUDA/generative weights and personal SQLite indexes were not tracked.
No commit or history rewrite; main/legacy branches preserved. Historical commits still contain
historical assets, which cannot be removed without rewriting history (not attempted).

Actual checks (offline/lightweight flags as in the previous section):
- `python -m unittest tests.test_grounding tests.test_collection_analysis tests.test_embedding_failure_retrieval -v`:
  initial **37 run, one error**, caused by an older synthetic synthesis fixture omitting path;
  fixed compatible handling, repeated **37 passed**, 2.827s.
- `python -m unittest tests.test_grounding tests.test_collection_analysis tests.test_question_intent_answers tests.test_e2e_answers -v`:
  **45 passed**, 5.388s. Includes invented IDs/prose rejection, comparison membership, exact
  quote offsets, used-source-only cards, per-group record sums, late-chunk location and inferred
  language labels, plus existing factual/collection/query behavior.
- Shipped inline JavaScript `node --check /tmp/shelf-grounded-ui.js`: passed.
- `git diff --check`: passed at this checkpoint. Real model/UI/held-out evaluation is next.

This task is **Partially verified** pending actual structured Qwen and user-facing evaluation.
Human UAT remains **Pending human verification**. Free-form interpretation and exhaustive
qualitative synthesis are not proven by quoted-evidence validity.

### Source-grounded evaluation and complete-passage review checkpoint
- `answer_collection` now reviews every supplied passage in bounded batches (verified 3072-byte
  conservative context accounting), rather than feeding only the first three excerpts per file.
  All supplied-passage examination, semantic completeness and original-file extraction coverage
  are separate concepts. Missing/failed/oversized/work-budget/cancelled batches are explicitly
  incomplete. Model selections remain exact source-owned claims; no new inferred narrative.
- Native model streaming is consumed internally to measure TTFT, prompt processing, generation,
  output tokens and tokens/sec. The API exposes only the final validated answer, so native TTFT
  is not the user's first displayed token. Added normalization/content/analysis/context/composition
  stage timers. Cached selections report `llm_cached`, not a new model invocation.
- `tests.test_grounding + tests.test_collection_analysis`: **32 passed**, 2.494s. Added exact
  per-passage coverage/work-limit tests. Expanded grounding/content/collection suite: **46 passed**,
  1.744s, including incomplete native-stream rejection and PPTX paragraph/label regression.
- Actual Qwen selection, public sources: comparison of cooling/storage returned all four correct
  statements and both supporting files, preserving meaning (**7.496s**, including first-use
  overhead). Missing-budget query correctly abstained with no attached sources (**3.223s**).
  These two cases are a live mechanism check, not broad QA accuracy or final latency statistics.
- Added reusable public native-format dataset `data/eval/core_v1_cases.json` and actual API runner
  `scripts/evaluate_core_v1.py`. The authored fixtures contain no personal data or hardcoded
  product answers. This is a reusable acceptance set, not independent human-held-out validation.
- First runner attempt stopped before evaluation because PyMuPDF was unavailable; replaced only
  its fixture generator with a minimal standard PDF writer, with no dependency installation.
- First completed API run: **15/19** full cases passed; minimum requested answer aspects **6/10**;
  numeric checks **6/6**; exact expected source sets **14/18**; grounding contract **15/17**.
  The initial quote-fidelity counter was vacuous for responses without quoted claims; subsequent
  scoring attempts that metric only when actual quoted claims exist. Do not treat the original
  17/17 quote counter as overall grounding accuracy.
- Failures: PPTX extraction flattened multiple paragraphs, hiding a later field; conjunctions
  between comparison/summary topics falsely triggered condition clarification; a method comparison
  declined supported statements. Preserved initial output under `evidence/2026-12-11/final-core/`.
  Fixed paragraph/run/break preservation (PPTX extraction revision 19, next incremental refresh
  reparses it), structural slide prefix handling and conjunction interpretation. The generic
  selection protocol clarifies that separate source facts may answer a comparison/summary even
  when no prewritten comparison is present. Dataset expected answers were not changed to pass.
- Public OCR card is generated typography with known text, not an actual private photograph;
  real-photo OCR accuracy/human transcripts remain unverified. Unchanged-case rerun is pending.

### Resumed regression and actual application-process recovery
- The first full-suite launch expired during automatic permission approval review and produced
  no test result. One retry was approved: **226 tests run, 225 passed, one optional vision skip**,
  64.842s, using the documented offline/lightweight environment. No timeout was counted as a pass.
- Added `scripts/verify_file_operations_restart.py`: controlled copies of actual MODEL_STACK.md,
  real SQLite, mkdir/folder copy/folder rename/folder move in one fresh process, intentional
  process exit 73 after physical rename/journal completion, recovery in another process, then
  confirmed undo in a further process. Output contains aggregate booleans, no private contents.
- Initial run failed at final mkdir undo: copied bytes were safely archived inside the created
  parent, preventing its removal. No data was deleted to work around the conflict.
- Fixed copy archive placement outside active Shelf-created ancestors, previewing the real
  archive destination and persisting it before filesystem changes. Recovery reads that recorded
  path and records the recovered archive location; old journal payloads keep the old fallback.
  Added regression for parent-folder undo and interrupted copy-index cleanup.
- First focused safety checkpoint: **21 passed**, 0.812s (before the final interrupted-archive
  test). Repeated actual process scenario passed every reported check: physical/index descendant
  sync; journal persistence across exit; index/chat recovery; required undo previews; undo after
  restart; original unchanged; copy index removed; archived bytes retained; destination conflict
  blocked; foreign content preserved; actual OS permission failure reported.
- Evidence: `evidence/2026-12-11/final-core/actual-process-restart-recovery.json`. This is service
  integration across processes, not a desktop crash or human UAT. Cross-device moves and
  ambiguous external filesystem changes remain separate limitations.

## Final retained-core verification — 2026-12-11

This section supersedes stale pending statements above; historical failures remain recorded.
Readiness is **targeted supervised human UAT**, not release sign-off. Human UAT has not occurred.

### Corrections and acceptance evidence

- Persistent source identities survive rename/move and old-path reuse. Copies receive distinct
  identities. Saved source chips and file previews resolve the current authorized file by ID;
  missing identities cannot open an unrelated replacement. Old path-only chats remain legacy,
  and identities do not archive historical file revisions.
- Explicit file commands bypass content-follow-up and analytical routing. Raw quoted paths reach
  the action parser; pronoun substitution applies only to the initial action argument. Firefox
  exposed both routing defects, which were corrected before repeating the full workflow.
- Undo checks filesystem and registry occupants before moving bytes. Copy archives are retained
  outside active created parents, with journaled paths for restart recovery. No foreign data is
  removed to force an undo.
- Generic trend, chronological timeline and keyed disagreement analysis retain contributing
  records, filters, units and cell evidence. Invalid dates/incomparable time domains reduce
  coverage. Trend is descriptive Decimal least squares, with no causal/significance claim;
  compound aggregation requests clarify. Disagreements are candidates, not adjudicated errors.
- Fast indexing now honors native extraction unless Docling is explicitly enabled, with policy
  included in extraction revision 20. Cancellation accounts for already-running work; thread
  timeout is a soft notice rather than a claim that extraction was terminated.
- Retrieval reuses per-source filename scores and query normalization; short BM25 queries count
  only relevant terms. Keyword and semantic timing stages are exposed. No scoring terms removed.

Expanded actual Firefox automation passed chat/registry loading, visible calculation, filtered
sum, filter-preserving median follow-up, language inference on a real documentation copy,
rename preview/apply, historical source click after chat refresh, history preview/confirmed undo
and library navigation. Source restored and rename destination absent. Evidence:
`evidence/2026-12-11/final-core/firefox-expanded-workflow.json`. Native desktop webview and human
judgment of answer quality remain untested.

### Serial retrieval measurements

Existing authorized index: 279,878 registered files, 23,559 chunks. Twenty requests per run,
same general query, no private text or path in artifacts. RSS is Python-process peak, not system
or external runtime memory. Host/cache variation prevents attributing every difference to code.

| General retrieval run | Cold first | Median | p95 | Peak Python RSS |
|---|---:|---:|---:|---:|
| Historical before ranker | 12.608s | 3.877s | 5.560s | 1672.36MiB |
| Historical retained ranker | 11.016s | 3.152s | 4.430s | 1674.55MiB |
| Fresh before final memo/count change | 15.867s | 3.445s | 4.545s | 1595.98MiB |
| Final retained memo/count change | 13.817s | 2.762s | 3.225s | 1596.12MiB |

Final warm median/p95: 2.744s/3.225s. Ordered-source digest matches all historical and current
runs (`cac791ef…87c82`); this proves equivalence only for the measured query, not broad accuracy.
General retrieval remains seconds and uses substantial memory. Final exact-name median/p95
**76ms/97ms**, cold **180ms**, expected source **20/20**, stable source order. Artifacts:
`general-before-final-ranking.json`, `general-final-ranking.json`, `exact-final-ranking.json`
under `evidence/2026-12-11/final-core/`.

Commands (offline/lightweight flags as in earlier entries):
```
PYTHONPATH=. .venv/bin/python scripts/benchmark_retrieval.py --repetitions 20
PYTHONPATH=. .venv/bin/python scripts/benchmark_retrieval.py --repetitions 20 --registered-filename
PYTHONPATH=. .venv/bin/python -m unittest tests.test_lexical_cache tests.test_search_retrieval tests.test_embedding_failure_retrieval tests.test_source_identity -v
```
Focused final retrieval/source tests: **23 passed**, 1.716s.

### Substantial real-file indexing and resource comparison

Controlled read-only copies: 167 files, 163 distinct contents, 16,399,783 bytes; text 100,
DOCX 30, PDF 27, images 10. No private fixture contents committed.

| Workload | Completed indexed files | Workload time | Effective rate | CPU seconds / one-core % | Peak Python RSS |
|---|---:|---:|---:|---:|---:|
| Fast flag still invoking deep parser | 142/167 before timeout | 251.937s | 0.564 files/s | 1093.126 / 433.9% | 4838.32MiB |
| Correct native fast profile | 167/167, zero failures | 119.274s | 1.4 files/s | 335.376 / 281.2% | 1570.61MiB |

Rate includes queries, deliberate pause, cancellation and incremental restart; not pure parser
throughput. Final cancellation joined in 240ms, progress resumed, 179 progress callbacks.
All **240 interactive checks** passed in each run (idle/active/paused search, content question,
analysis, navigation). Final active median/p95: search 20.679/54.519ms, content 26.290/41.906ms,
analysis 16.141/34.470ms, navigation 3.264/4.957ms. External model CPU/RAM and human responsiveness
are not measured. Evidence: `real-concurrency-before-fast-fix.json`, `real-concurrency-native-fast.json`.

The final public API repeat initially regressed to **18/19 cases**, exact expected source sets
17/18 (all numeric 6/6, minimum answer aspects 10/10, grounding contracts 17/17, actual quoted
claims 3/3 still passed). Repeated explicit filename searches acquired an appended conversation
label, bypassing the exact-name path and including a second similar file. Preserved failure in
`public-api-final-initial-regression.json`; exact matching now uses the original explicit request,
while retaining scope/filter guards. Added a regression that forbids embedding for that case.
This correction is generic; expected answers were not relaxed. Repeat result follows below.

Process-restart verification repeated successfully after source-identity migration: four real
copy/folder operations, deliberate exit 73, fresh-process index/chat recovery, preview-bound undo,
retained copied bytes, conflict and OS permission failure checks all passed. Evidence:
`actual-process-restart-final.json`. Original documentation remained unchanged.

### Installed Qwen cold/warm measurement and quality boundary

`PYTHONPATH=. .venv/bin/python scripts/benchmark_grounded_inference.py` used only installed
Qwen3.5:0.8b and the existing compatible local runtime; no downloads, larger model or private
source. Twenty native structured-selection requests repeat four public authored questions.

| Native selection metric | Measured result |
|---|---:|
| Cold first complete request | 14.115s |
| Cold load / prompt processing / generation | 7.133s / 4.500s / 2.468s |
| Cold model JSON TTFT | 11.645s |
| All 20 median / p95 complete | 2.512s / 5.808s |
| Warm 19 median / p95 complete | 2.409s / 5.808s |
| Warm median model JSON TTFT | 165.746ms |
| Warm median prompt processing / generation | 136.924ms / 2021.283ms |
| Warm median output rate | 13.687 tokens/s |
| Valid reference contracts | 20/20 |
| Minimum requested-answer checks | 15/20 |

All five repeated first-source fact questions declined despite supported evidence (zero claims);
comparisons, absent-budget abstention and the second-source fact passed all five repeats each.
This is a repeatable conservative-answer failure and remains a quality limitation. No weakening
of answerability validation or fixture-specific prompt tuning was introduced. Source references
being valid does not prove relevance or answer completeness. Native TTFT measures internal JSON;
users receive a final validated response, not streamed model tokens. This benchmark excludes
retrieval, HTTP UI rendering and full-system peak memory. Normal deterministic extraction and
calculation paths avoid these model calls. Evidence: `qwen-cold-warm-final.json`.

### Authoritative retained functionality matrix

| Capability | Status | Evidence and practical limit |
|---|---|---|
| Registry, exact filename lookup, filters, no-AI availability | Partially verified | Real-index exact target passes; scope/embedding failure tests. Broad typo/Amharic retrieval quality not established. |
| Literal written-content answers and provenance | Partially verified | Public TXT/PDF/DOCX/PPTX/image facts, late content and source lifecycle tests. Diverse unseen real-document accuracy pending. |
| Summary, comparison, synthesis and interpretation | Partially verified | Source-owned extractive summaries/label comparison and bounded full supplied-passage selection. Abstract interpretation and semantic completeness not established. |
| Numerical, statistical, spreadsheet and financial analysis | Partially verified | Deterministic Decimal calculations, filters, follow-ups, unit/currency partitions, record references and missing-data coverage; six authored API numeric cases pass. Complex sheets/formula caches and broad real financial/research UAT pending. |
| Frequency and classification | Partially verified | Schema-column frequency and explicitly inferred language classification. General subjective classification not established. |
| Trend, timeline, inconsistencies | Partially verified | Five ordered-analysis cases, dates/units/keys/provenance guards. No causal reasoning or automatic conflict resolution. |
| Claim/source grounding | Partially verified | Strict reference/quotation validation, record-owned calculation claims, persistent IDs and clickable current-file resolution. Semantic relevance/completeness requires separate review. |
| Image metadata, OCR, retrieval and previews | Partially verified | Existing metadata/preview tests and generated-card OCR CER/WER zero. Actual diverse photos/screenshots/scans lack human transcripts; no broad accuracy claim. |
| File/folder rename, move, copy, mkdir, history, undo, recovery | Partially verified | Unit/API safety checks, real-copy process restart/permission/conflict verification and expanded Firefox path. Cross-device and hostile concurrent tree changes remain unverified. Content organization beyond existing plans requires supervised review. |
| Indexing while searching/chatting/analysis/navigation | Partially verified | 167 real copies completed and 240/240 interactive checks; pause/resume/cancel accounted. Human large-library responsiveness pending. |
| Local Qwen inference | Requires optimization | Cold/warm timings recorded; 15/20 native minimum-answer checks. Conservative false abstention persists. |
| Offline/local privacy and mutation consent | Partially verified | Offline regressions, ACL and preview/confirmation guards; all verification local. Fresh packaged-machine acceptance pending. |
| Automated actual UI | Partially verified | Expanded Firefox workflow passes. Native webview not verified. |
| Human UAT / release sign-off | Pending human verification | Must be performed by an actual user; no automated result substitutes. |
| Advanced vision/model expansion and AV content understanding | Deferred | Vision remains opt-in; AV metadata-only. No larger models added. |

### Human UAT checklist and unresolved limits

Use authorized folders for reading and controlled copies for mutations. Record each question,
expected answer/source, actual answer, wrong/missing meaning and response time.

- Attach a mixed real folder. Ask unseen factual, absent-field, misspelled, broken-English and
  Amharic questions; try a follow-up. Open every cited file and check available anchors.
- Compare two unfamiliar documents; request a summary and collection synthesis. Check omissions,
  negation, uncertainty and whether exact quotations actually answer the question.
- Manually verify filtered/grouped totals, currencies, duplicates, missing records, a trend,
  chronology and keyed conflicting values. Confirm coverage limits are visible.
- Inspect actual photographs/screenshots/scans; transcribe a sample to establish OCR accuracy.
- Search, ask content questions, analyze and navigate during indexing; pause/resume/cancel and
  compare responsiveness with idle operation.
- On copies, preview/apply/undo individual and batch rename, copy, file/folder move and creation;
  test existing destination conflicts and history after restart. Reopen a saved citation after move.

Main unresolved quality gap is broad semantic understanding, including conservative Qwen misses,
not citation formatting. General retrieval remains seconds; cold model load is costly. Resource
measurements cover Python processes, not full desktop/model/system peaks. Native extraction may
lose complex layout; scanned-PDF OCR caps/warnings and extraction failures must remain visible.
Very large record sets can materialize in memory. Current-file IDs do not provide version history.
The reusable public suite is an authored regression set used during corrections, not independent
held-out accuracy. Human evaluation on unfamiliar documents is the next dependency-ready task;
no release acceptance or historical dashboard percentage overrides these limitations.

### Final API and regression outcomes

The first attempted filename correction still used an already-resolved input. That repeat stayed
18/19; retained correction explicitly propagates the original request to candidate lookup. The
unchanged suite then passed **19/19 authored cases**, each repeated 20 times (the follow-up case
has two turns): minimum answer aspects **10/10**, exact source sets **18/18**, numerical checks
**6/6**, grounding contracts **17/17**, actual quotation fidelity **3/3**, missing-evidence and
clarification **1/1** each. No expected answers were changed. All cases used deterministic paths
and made **zero model calls**, despite model mode being permitted; this is not Qwen accuracy.
Evidence: `public-api-final-retained.json`. Generated OCR card: RapidOCR **8.237s**, 92 characters,
13 words, normalized CER/WER **0/0**, one extraction warning. Real-photo accuracy remains unknown.

Actual API complete-delivery median/p95 examples (20 samples each): PDF literal **34.002/55.256ms**,
mean **18.629/20.011ms**, filename **29.714/35.931ms**, comparison **22.590/32.784ms**, extractive
summary **17.144/30.277ms**. These include HTTP/analysis/answer delivery on a small public corpus,
not browser rendering or full-library semantic responses. A short focused regression overlapped
part of this final acceptance run, so these API timings are illustrative, not isolated before/after
optimization evidence. Retrieval and native Qwen benchmarks above ran serially.

Regression checkpoints:
- Full suite before filename correction: **241 run, 240 passed, one optional vision skip**, 60.023s.
- Full suite including new filename regression, before final original-input propagation:
  **242 run, 241 passed, one optional vision skip**, 62.843s. Passing helper checks alone missed
  the API input propagation defect; the unchanged repeated API evaluation exposed it.
- Final propagation and source/action focused suite: **17 passed**, 2.032s.
- Final retained full-suite result is recorded in the final checkpoint below.

`git diff --check`, `git diff --cached --check` and `node --check /tmp/shelf-final-inline.js`
passed at this checkpoint. No agent commit. Main and legacy branches preserved. Four local
Tesseract traineddata files remain physically present while staged for untracking; runtime,
model binaries, credentials and private index data are not newly tracked.

Final retained checkpoint: **242 tests run, 241 passed, one optional vision skip**, **61.685s**.
Command: documented offline/lightweight environment plus
`PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v`. This includes the final original-
request propagation. Evidence: `evidence/2026-12-11/final-core/regression-checkpoints.json`.
Final `git diff --check` and staged diff check passed. Next task: execute and record human UAT
on unfamiliar authorized files; do not mark release sign-off until acceptance is actually given.


## General-question follow-up final checkpoint

See `general_question_pipeline.md` for the full architecture audit, implemented corrections,
failed approaches, frozen comparisons, matrix and unresolved critical quality blockers.
Final regression: **265 run, 264 passed, one optional vision skip**, 63.582s. Retained public
API: **19/19**, 20 repeats, zero model calls. New source-aligned probe **4/5**; actual repository
QA **0/2**. Actual Firefox source/operation/navigation assertions pass independently, but AI
answer completeness fails; overall generated-answer UI acceptance is not passed. Human UAT
remains pending. Launcher environment handoff and shared query-scope/freshness/symlink guards
are fixed. Arbitrary inferred factual prose is blocked because model self-validation accepted
unsupported relationships. No new models/dependencies, commits or branch resets.

Latest presentation follow-up: `concise_grounded_answers.md`. Legacy failed-validation excerpt
dumps removed; general labelled numeric facts and one relevant source are displayed directly.
Final regression **275 run, one optional skip**, 49.733s; actual concise-fact/source/undo browser
workflow passed. This is not broader model reasoning or human-UAT acceptance.
