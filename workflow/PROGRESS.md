# Implementation progress

Statuses: TODO, IN_PROGRESS, PARTIAL, IMPLEMENTED, VERIFIED, BLOCKED, FAILED.
Only VERIFIED when acceptance tests pass. Evidence beside status. See `reports/TASK_AUDIT_109.md`.

## Historical dashboard (109 + follow-on; not expanded V1 acceptance)

| Metric | Count |
|--------|------:|
| Total core tasks | 109 |
| Verified | **106** |
| Partial (human) | **2** (108 UAT; 109 final sign-off) |
| Blocked | **1** (Qwen3-VL deferred) |
| **Overall verified completion** | **97.2%** (106/109) |
| Follow-on Task 136 concurrent index/chat | **IMPLEMENTED** (5 concurrent tests OK; human large-corpus UAT pending) |

| Field | Value |
|-------|-------|
| Current phase | **Retained core: generalized question execution verification** |
| Current task | Source-aligned pipeline and runtime handoff implemented; general semantic reliability BLOCKED / not accepted |
| Latest tests | Final **275 run, 274 passed, 1 optional vision skip** (49.733s) |
| Real-file checks | 279,878 files / 23,559 chunks; final general median/p95 **2.762/3.225s**; exact **76/97ms**; 167 real-copy indexing workload completed |
| Remaining work | Real-document QA, completeness, semantic planning and trusted inference; see general-question report. Human UAT pending. |

## Task 136 (nonblocking indexing) — evidence
- Background job thread + WAL SQLite + incremental upserts (existing).
- Progress now exposes searchable / stage / files_per_min / eta / chat_ready.
- Chat unlocks after 5 searchable files (or existing library).
- `/api/query` takes interactive priority and releases exclusive models.
- Incomplete-coverage notes when indexing still pending.
- Compact live status bar + pause/resume/cancel.
- Tests: `tests.test_concurrent_index_chat` — **5 OK** (2026-12-09).
- Report: `reports/phase_14_report.md`.

## Installed models (this machine)

| Model | Role | State |
|---|---|---|
| Docling 2.157 | Documents | **Verified** (OCR off on medium RAM fast-index) |
| PaddleOCR + RapidOCR + Tesseract amh/tir | OCR | Rapid/Tesseract preferred on ≤8 GiB |
| MiniLM ONNX (default) | Text retrieval | **Verified** |
| Qwen3-Embedding-0.6B | Text retrieval | Opt-in |
| Qwen3-Reranker-0.6B | Rerank | **Verified** |
| SigLIP 2 / GeoCLIP / Florence-2 | Vision | Opt-in / fast-index off by default |
| Qwen3.5-0.8B (bundled) | Unified multimodal LLM | **Selected** (default; vision+tools) |
| Qwen3-4B-Instruct Q4 | LLM | Retained; not default |
| Qwen3.5-2B | Multimodal LLM | Deferred (RAM/network) |
| Qwen3-VL | Vision LLM | Deferred (covered by 3.5) |

## Blockers requiring human intervention
1. **Task 108 / 136 UAT** — Chat while indexing a large real folder; checklist in `TASK_108_UAT_CHECKLIST.md`.
2. **Task 109** — Final sign-off after UAT.
3. **Task 29** — Qwen3-VL deferred.

## Launch
```bash
cd /home/lenovo/local_rag
./Run-Shelf.sh
```

## Tests
```bash
HF_HUB_OFFLINE=1 SHELF_FAST_INDEX=1 SHELF_ENABLE_FLORENCE=0 SHELF_ENABLE_PADDLEOCR=0 \
  PYTHONPATH=. .venv/bin/python -m unittest tests.test_concurrent_index_chat -v
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests
```

## 2026-12-10 current V1 verification pass
- **IMPLEMENTED; API regressions pass:** preview-bound confirmation, canonical mutation ACL,
  rejection of unknown actions and dangling-symlink conflicts. 7 API/helper tests passed.
- **IMPLEMENTED; query API regression passes:** lexical/filename retrieval survives unavailable
  embeddings and chunks without vectors. 7 failure-path tests passed.
- Evidence and exact commands: `reports/phase_16_performance_core.md` (current-run entry).
- Expanded V1 remains **PARTIAL**: historical core-task counts are not current V1 acceptance.
  Real-corpus baseline, analysis completeness, operation journal/undo and desktop UAT pending.
- **IMPLEMENTED, focused tests pass:** model tools inherit chat attachment scope; image metadata
  schema fixed. 12 tool/routing tests passed. Full model retry UAT remains pending.
- Controlled real-document embedding-failure API check: requested source **0/20 → 20/20**;
  updated median **19.477ms**, p95 **27.275ms**; benchmark script and limitations in Phase 16 report.
- Initial full suite: **133 run, 1 stale model-default assertion failed, 1 optional vision skip**.
  Assertion corrected; final regression result pending.
- **141 tests run, OK, 1 optional vision skip** at regression checkpoint before the latest
  lexical cache and Decimal batches (61.782s).
- Actual index profile identified repeated BM25 preprocessing as dominant work. Snapshot/scope
  reuse and trigger-based revision invalidation implemented; 5 cache tests pass.
- Decimal calculator preserves cents, large/small values and bounds powers; 9 focused calculator/
  routing tests pass. Full general-purpose collection analysis remains PARTIAL.
- Latest full regression: **151 run, OK, 1 optional Florence skip**, 59.266s (before final
  endpoint-consent/atomic-rename additions; affected tests follow in report).
- Comparable existing-index warm retrieval: **14.561/15.426s → 5.196/4.636s**, identical
  ordered-source digests for the measured query. Cold **14.368s → 14.713s**; peak Python RSS
  **1666.82 → 1670.00 MiB**. Targets remain unmet; no broad accuracy claim.
- Atomic destination conflict protection and non-loopback inference-consent enforcement added.
- Current phase instructions: `phases/16_core_verification.md`; V1 remains **PARTIAL**.

- Final complete offline regression: **160 run, 159 passed, 1 optional vision skip**, 59.176s.
  Includes final endpoint-consent and atomic-rename tests. `git diff --check` passed.

## V1 continuation — collection analysis
- Implemented complete-scope numeric/frequency analysis for tables, query/API/tool integration,
  explicit coverage/units/provenance, copy/key duplicate checks and persistent extraction cache.
- Eight focused tests pass, including 35-file aggregation and actual query API. Qualitative
  operations provide all-file attributed evidence; deeper synthesis and real-corpus UAT pending.
- Status: **PARTIALLY VERIFIED**, not complete general-purpose analysis. Evidence in Phase 16 report.
- Added durable operation journal, folder/file copy/rename/move, conservative recovery,
  previewed undo, batch reverse-order undo, desktop history controls and server-side cancel.
  Sixteen collection/operation tests pass; operations use real documentation copies.
- Native Office coverage caps removed; six new late-content/field-grounding regressions pass.
- Indexed exact-name path and skipped discarded KB work implemented; eleven search/API tests pass.
- Full continuation regression and real-index measurements pending; human UAT remains pending.

## 2026-12-11 — Resumed retained V1 verification
- Full offline checkpoint: **204 tests run, 203 passed, one optional vision skip**, 60.680s.
  Later source-name disambiguation and bound guards have focused results in the Phase 16 report.
- Implemented validated conditional aggregation, unknown-filter refusals, named-source and
  filter follow-up scope, and prevention of model-invented record deduplication keys.
- Actual Firefox found and verified a fix for disappearing rename results. Calculation,
  preview/apply, history, confirmed undo and library navigation passed; originals untouched.
- Fresh exact-name retrieval on the 279,878-file / 23,559-chunk real index: 20-run median
  **51ms**, p95 **61ms**, cold first **80ms**. This does not establish broad semantic latency.
- Actual copied-document concurrent API checks: correct source **60/60**, median idle/active
  **8.256/10.234ms**, p95 **10.284/25.067ms**; resume progress and **218ms** cancel join.
- Ten real copies extracted (two per PDF/DOCX/PPTX/XLSX/image); eight text outputs, two
  warning/no-text cases. Both available unique literal-field API questions passed with source.
  OCR accuracy remains unmeasured; two OCR images took **6.366/3.475s**.
- Live Qwen exposed a semantic comparison failure despite correct numbers/citations.
  Meaning-preservation guidance added; a later layout candidate lost requested facts and
  was rejected. Current detailed outcome and reproducible benchmark evidence are in the report.
- Retained V1 is **Partially verified**. General semantic QA/synthesis, broad retrieval and
  resource targets need further work. Human UAT is **Pending human verification**.
- No agent commits; main/legacy branch and user changes preserved. Authoritative matrix,
  remaining limitations and next dependency-ready work: `reports/phase_16_performance_core.md`.

- Further profiled legacy-ranker optimization retained: same real-index query, 20 requests
  before/after, median **3.877s → 3.152s**, p95 **5.560s → 4.430s**, cold **12.608s →
  11.016s**. All ordered-source digests matched; peak Python RSS stayed about **1.67GiB**.
  Legacy-ranking median **2.588s → 1.710s**. General retrieval still requires optimization.
- Aggregate evidence saved under `reports/evidence/2026-12-11/`; no private source contents.

- Post-ranker full offline regression: **207 run, 206 passed, one optional vision skip**,
  46.023s. Final directive/path focused check follows in the report.

- Final source/header directive tests: **22 passed**, 1.327s. Retained exact-name repeat:
  median **98ms**, p95 **118ms**, correct registered source **20/20** (initial run 51/61ms).
  Human UAT and broader semantic-comparison acceptance remain pending.

## Final core optimization and release readiness — source grounding
- Implemented source/evidence/claim identities, structured local passage selection, strict
  reference validation and backend rendering. No uncited generated comparison prose is accepted.
- Added calculation-to-record references, actual late-chunk locators, label-extraction support
  windows, explicitly inferred language classification and chat/source-anchor persistence.
- First grounding checkpoint: **37 run, one legacy-fixture error** (missing path in a synthetic
  report); compatibility corrected. Repeat **37 passed**, 2.827s. Expanded **45 passed**, 5.388s.
- Current status: **Partially verified**; live Qwen, broader held-out evaluation, UI and final
  regressions pending. Detailed work/evidence follows in the Phase 16 report.
- Git audit: four OCR weight files untracked without deleting local files; ignore rule added.
  This stages only those mandated index removals. No commits/branch rewrites performed.
- Extended collection evidence review to every supplied passage in bounded model batches;
  incomplete/oversized/failed/cancelled reviews disclose exact passage coverage. **32 tests
  passed**, 2.494s; after metrics/paragraph updates **46 passed**, 1.744s.
- Live structured Qwen: new public two-document comparison returned all four requested facts
  under the right files; missing-budget question abstained with no source cards (7.496/3.223s).
- Reusable public evaluation dataset/runner added. Initial API run **15/19 cases passed**,
  numerical checks **6/6**, expected source sets **14/18**. It exposed flattened PPTX label
  boundaries, natural conjunctions incorrectly treated as filters and a declined method
  comparison. Generic corrections implemented; unchanged-case rerun pending.
- Public rerun **16/19 passed**: grounded empty answers still failed the three qualitative
  answer cases. Rejected a simpler model schema that selected unrelated evidence for a
  missing-budget question. Added generic actual-label comparison and bounded exact-sentence
  summaries, with missing/conflicting attributes and source coverage explicit. **38 tests passed** (actual elapsed time recorded in the test log).
- Scope-aware vector/lexical snapshots and shared legacy rows remove full-library loading
  for small chats and a redundant chunk query. **20 retrieval regressions passed**, 2.330s.
- Resumed full offline suite: **226 run, 225 passed, one optional vision skip**, 64.842s.
- Actual fresh-process recovery test found copy archives blocked later undo of a created parent.
  Fixed archive placement/preview and recorded paths for restart recovery; **21 safety tests
  passed**, 0.812s, before an additional interrupted-archive regression.
- Real-doc-copy process test now passes: four folder operations, intentional exit after FS
  change, fresh-process journal/index/chat recovery, previewed undo, preserved archived bytes,
  destination conflict and OS permission failure, originals unchanged. Evidence saved locally.
- Stable source IDs now survive rename/undo; copies remain distinct. Legacy rows migrate lazily,
  with no bulk backfill. Source APIs refuse stale IDs instead of opening unrelated replacements.
  **33 focused tests passed**, 1.999s after fixing undo's stale-registry preflight.
- Added generic trend, timeline and keyed disagreement analysis with contributing-record IDs,
  invalid-date/axis handling and explicit uncertainty. Five new ordered cases passed; initial
  module run also collected 23 existing fixture tests (28 total), then fixture import was corrected.
- Fast-index/parser and cancellation regressions: **38 passed**, 4.643s. Substantial real run:
  167 copied files / 163 distinct contents, all 167 indexed; workload **119.274s**, effective
  **1.4 files/s**, peak Python **1570.61MiB**. Earlier deep-parser run timed out at 142/167,
  **251.937s**, **4838.32MiB**. All 240 interactive checks passed in each workload.
- Latest full offline checkpoint: **240 run, 239 passed, one optional vision skip**, 67.300s.
- Expanded Firefox check exposed explicit rename routing being preempted by content context,
  then appended context breaking the action parser. Fixed both and analytical-word filenames;
  **11 targeted action/source tests passed**, 0.831s. Browser repeat and final report pending.

## Final retained-core verification — 2026-12-11
- Current readiness: **targeted supervised human UAT**; overall V1 remains **PARTIALLY VERIFIED**.
  Human UAT and release sign-off remain **Pending human verification**. The authoritative updated
  matrix, defects, timings, commands and checklist are in `reports/phase_16_performance_core.md`.
- Final filename/title memoization and short-query BM25 counting preserve measured source order:
  real index 279,878 files / 23,559 chunks, 20 requests. Fresh general median/p95 **3.445/4.545s →
  2.762/3.225s**; cold **15.867s → 13.817s**; final Python RSS **1596.12MiB**. Historical retained
  median was 3.152s. Exact-name final median/p95 **76/97ms**, expected source **20/20**.
- Expanded actual Firefox workflow passed calculations, filter follow-up, real-document language,
  rename, historical source click after chat refresh, history/undo and library navigation.
  Process-restart recovery repeated successfully with copy/move/folder operations and conflicts.
- Repeated public API evaluation caught a context-suffix filename regression. First attempted
  correction was insufficient; original-request propagation fixed it. Final unchanged acceptance:
  **19/19 cases**, 20 repeats, numeric **6/6**, source sets **18/18**, grounding **17/17**, quotation
  checks **3/3**. Zero model calls; this is an authored regression set, not held-out semantic accuracy.
- Installed Qwen native selection: cold **14.115s**, warm median/p95 **2.409/5.808s**, warm model
  JSON TTFT median **165.746ms**, output **13.687 tokens/s** median. Valid references **20/20**,
  minimum answer checks **15/20**; repeatable supported-fact false abstention remains unresolved.
- Full regression checkpoints **241 run / one skip** (60.023s), then **242 run / one skip**
  (62.843s); final propagation focused suite **17 passed**, 2.032s. Final retained checkpoint below.
- Generated OCR card CER/WER zero does not establish real-photo OCR quality. General semantic
  relevance, abstract interpretation, broad Amharic/unseen questions, complex layouts and full
  desktop/system resource peaks remain unverified. No model downloads or agent commits.

- Final retained complete offline suite: **242 run, 241 passed, one optional vision skip**,
  **61.685s**. Includes final original-request propagation. Diff and inline JS checks passed.

## General question architecture — active request
- Audited overlapping routers, two-file/8,000-character model inspection, source-only selection
  preventing explanations, unused production tool executor, and irrelevant excerpt fallbacks.
  Audit and architecture: `reports/general_question_pipeline.md` (IN_PROGRESS).
- Implementing scoped structured read/search tools, objective/aspect planning, paragraph evidence,
  supported prose/inference claims, reference/numeric validation, separate relevance/support review,
  and one bounded recovery round. Deterministic calculations and confirmed mutations preserved.
- Initial tool/engine contract tests: **9 passed**, 0.585s. Live development initially blocked by
  model-less runtime on 11435; isolated existing-model runtime uses 11436, no downloads.
- Live development found optional approval list caused valid answers to be rejected; schema now
  requires it. Complete API/generalization/regression verification is pending; no readiness claim.

## General question execution — final retained checkpoint
- **Implemented; PARTIALLY VERIFIED**, not completion of the requested general intelligence goal.
  Authoritative audit, architecture, measured failures and matrix: `reports/general_question_pipeline.md`.
- Fixed a reproduced launcher defect: runtime host exports were lost in bootstrap's subshell and
  the model store was not handed off. Actual-shell isolated test failed before, passes after;
  explicit host/model-store overrides are preserved. Existing user services/settings not rewritten.
- Added typed read-only objective routing, scoped investigation, native refresh, cache freshness,
  source-identity/symlink guards, literal source statement support and relevance review. Scope now
  precedes direct extraction, retrieval, analysis and investigation; folder boundaries are strict.
- Unknown table requests can use a validated field/filter/method plan and Decimal backend, but
  unfamiliar live wording still failed. No model arithmetic, arbitrary code/SQL or mutations.
- Rejected unrestricted generated prose: first review approved an unrelated inference and changed
  an entity role; even an atomic verifier accepted an unsupported relationship (5/6 pilot).
  Free-form factual inference remains **BLOCKED on correctness** within the current configuration.
- Frozen source-aligned probe: **4/5** minimum checks, median/p95 **12.613/28.333s** versus matched
  legacy content stage **2/5**, **4.385/9.126s**. Post-fix read-only objective regression **4/5**,
  **10.965/22.334s**; the analytical request now safely declines. These are small authored probes,
  not broad semantic accuracy. One native Amharic example passes; no broad language claim.
- Actual repository-document QA remains **0/2**. Actual Firefox overall AI acceptance **FAILED**:
  one relevant condition omitted. Source contract/source click and calculation/filter-follow-up,
  rename, saved-source opening after rename, history/undo and navigation all passed independently.
- Full final scope/security regression: **265 run, 264 passed, one optional vision skip**, 63.582s.
  Existing public API before final shared-scope patch: **19/19**, 20 repeats; final repeat follows.
- No new models/dependencies, external file transfers, agent commits or branch resets. Originals
  remain read-only except explicit controlled-copy operation tests. Human UAT remains pending.
- Next: independently grounded real-file coverage/intent evaluation, token-aware context budgeting,
  a validated support method and real human acceptance. Do not label the general-purpose goal ready.

- Final shared-scope API repeat also passes **19/19**, 20 repetitions, zero model calls.
  Final full regression **265 run / one optional skip**, 63.582s. Diff/staged-diff, shipped
  JavaScript and launcher Bash checks pass. Overall general reasoning remains **not accepted**.

## Concise grounded factual answers — user feedback correction
- **VERIFIED for public/API/UI regression scope.** Removed legacy failed-verification passage
  dumps and unrelated source chips; unverified values now get one short uncertainty statement.
- Added general labelled numeric field/row extraction with correct per-column values, source
  qualifiers, conflict checks, small permitted-scope inspection and native-read integration.
  No exam-specific handlers or private example fixtures. Successful facts update source focus.
- UI keeps one supporting link for a single-source fact, hides internal chunk labels, safely
  renders emphasis and collapses old diagnostic messages without rewriting history.
- Final user clarification: numeric facts now form natural sentences, with personal or neutral
  wording and source labels retained internally. Focused fact/API checks **11 passed**, 1.637s;
  actual Firefox repeated successfully with a natural-sentence assertion.
- Final full regression: **275 run, 274 passed, one optional vision skip**, 49.733s. Actual Firefox
  concise-fact/history/source-link/rename/undo workflow passed. Git/JavaScript checks passed.
- Report: `reports/concise_grounded_answers.md`. Original-document human retry remains pending;
  broader general-reasoning limitations are not relabeled as solved. No commits or new models.

## Source field lookup follow-up

- **VERIFIED for the three reported questions through the local API.** Confirmed the successful
  score answer comes from the original PDF's table. Fixed split OCR fields, coordinated numeric
  requests and passport identifier extraction from checked machine-readable text.
- Replayed the three questions with the same 17 attachments in an isolated chat. Fresh original
  extraction corroborated all three responses. The percentile is supported and the overall raw
  score remains unverified. See `reports/concise_grounded_answers.md`.
- Full offline regression ran 278 tests with 277 passing and one optional vision skip in 56.374s.

## Graduation field and repeated statements

- **VERIFIED through the local API.** The original prompt now returns its field of study in
  one sentence with the graduation certificate. Fresh original PDF extraction corroborates it.
  A GPA or application passage alone cannot answer this lookup.
- Reviewed statements appear once even when several files support them. Source links remain
  below the answer, and explicit comparisons retain in-text attribution. Focused checks passed
  all 37 tests. The full suite ran 280 tests with 279 passing and one optional vision skip.
  See `reports/concise_grounded_answers.md`.

## General image text and unverified answers

- **VERIFIED for scoped OCR, field lookup, transcription and clean failure presentation.**
  Both local modes can read relevant images from their originals. Metadata-only caches and
  inferred tags do not count as written evidence. A weak or incomplete reviewed answer gives
  one verification sentence without unrelated excerpts.
- Focused tests passed **65/65**. Full regression ran **283 tests**, with 282 passing and one
  optional vision skip. Firefox passed the **13-step** workflow with an actual image read.
  Further semantic and OCR generalization remains pending. See `reports/concise_grounded_answers.md`.

## General document answer resumption

- Reproduced two document answer failures after the prior audit was interrupted. Improved
  passage boundaries and ranking, replaced model text copying with checked passage references,
  and prevented duplicate references from rejecting supported answers.
- **VERIFIED for the two reproduced public document questions.** Both met answer and source
  checks, up from zero, using the existing local model. See `reports/general_question_pipeline.md`.
- Full regression ran 286 tests, with 285 passing and one optional vision skip. Firefox passed
  the independent OCR, source link, calculation and file-operation flows. The live qualitative
  timing question still abstains and remains a model-review blocker.
