# General question execution — current architectural correction

Status: IN_PROGRESS. Existing Phase 16 evidence is preserved; it is not proof of general reasoning.

## Audit and root causes

- `server.query`, `question_intent`, `retrieval.verified` and `collection_analysis.try_question`
  make overlapping keyword-based decisions. Default unknown requests eventually seek content,
  but recognized retrieval/overview/analysis routes can terminate before meaningful reasoning.
- `server.query` assembled complete indexed text for direct label extraction, then discarded it
  for model answering. `enrich_hits_for_question` processed two files and `enrich_hit` clipped to
  8,000 characters. Native rereading was triggered by text length, not evidence sufficiency.
- Source-owned selection prevents invented references but forbids explanations, relationships
  and new supported prose. The previous model benchmark passed reference checks 20/20 while
  failing supported-answer checks 5/20. Reference validity is not semantic answer validation.
- Selected sentence fragments can lose causes, conditions and negation. Per-file fallback
  top excerpts need not be relevant and can present unrelated passages after an invalid answer.
- Existing read tools return clipped prose with weak completeness reporting; the production
  strict-selection path did not actually use the constructed tool executor or image payload.
- Fast native extraction is deliberate and versioned, with measured memory benefits. No evidence
  yet establishes equivalent layout/scan completeness to deep parsing. Ranking digest equality
  on one query cannot establish unchanged answer accuracy. Those limits are retained.
- Deterministic numerical analysis and preview/journal file operations are useful existing
  capabilities; replacing them with unrestricted model arithmetic/actions would be a regression.

## Retained generalized path

Preserve reliable deterministic fast paths and confirmed file operations. For unresolved content:
structured objective/aspect/search plan → scoped read-only investigation → paragraph windows →
claim/evidence draft → deterministic reference/numeric checks → separate model support/relevance/
question-completeness review → at most one bounded investigation retry → source-linked response.
The model planner cannot widen scope, supply shell/SQL/code or execute original-file changes.
Text is untrusted data. Inferences are labelled; model entailment review remains fallible.
No external transfer, new model, heavyweight dependency, commit or branch change is introduced.

New modules: `investigation_tools.py` (structured read/search outcomes with explicit coverage,
request cache, native on-demand refresh and authorization); `question_execution.py` (typed plans,
budgets, drafting/review and specific failures). Production integration replaces the duplicated
model-path inspection/selection block. Existing legacy strict selection remains available for
compatibility and explicit baseline measurement.

A frozen public prose evaluation is separate from the original label-heavy regression dataset.
Development examples may guide implementation; holdout outputs must not guide tuning. Authored
checks are minimum aspects/source checks, not independent human semantic review. Human UAT and
real OCR transcripts remain pending.

## Actual checkpoints and failed approaches

- First tool/engine contracts: 9 passed (0.585s); added table-planning tests initially had a
  stale assertion key (`value` instead of backend `mean`), corrected without changing output.
  Expanded 11 passed (0.726s). Full offline checkpoint: 253 run, 252 passed, one optional vision
  skip (95.073s). API/scope/history/search focused: 41 passed (1.533s).
- Runtime on 11435 was reachable but listed no models. Initial live baseline was therefore
  invalid as a quality baseline. An existing local model manifest was restored from an existing
  blob; an isolated runtime on 11436 uses the existing repository store. The user's running
  runtime was not stopped, no new assets downloaded, and no settings redirected.
- First live development attempt exposed an optional approval-list schema bug: the model said
  the answer was complete but omitted approval indexes, so valid text was rejected. Required
  approval fields fixed it. Development passed in 24.372s; lazy planning reduced a later run to
  17.962s. These are single development measurements, not population p95.
- Frozen seven-case public probe: retained legacy content-stage minimum checks 2/7, median/p95
  5.588/12.018s; first bounded generation 4/7, 24.900/40.493s. This does NOT establish 4 correct
  semantic answers: manual inspection found an unrelated cafeteria inference approved by the
  model review and an entity-role change in the conditional answer. The proposed review was
  insufficient. All six former held-out cases now count as regression/development cases.
- Two actual repository-document questions initially passed 0/2 minimum checks. Both stopped
  after one model call, exposing context/validation fragility on larger real texts. Do not count
  them as evidence of broad real-file understanding. They also become regression cases.
- Revision 2 removes zero-overlap filler when topical evidence exists (candidate pruning, not
  semantic verification), requires per-claim entailment judgments with exact source witnesses,
  checks witnesses against the claim's own cited evidence, preserves subject/object/conditions
  in review instructions, compacts schemas, and permits bounded recovery from invalid drafts.
  Related new contracts: 16 passed (1.814s). A sandboxed API test stalled and was interrupted;
  the approved isolated run produced the reported test result.
- Revision 2 development still took 50.936s and produced a partial answer with internal evidence
  names in its prose. Reference/witness validity cannot establish semantic correctness or UX.
  This is not a release-ready general reasoning result. Further regression results follow.

The first generated-prose revision is not accepted on its minimum-check score: unrelated
inferences and subject changes are correctness defects, even when citations refer to real files.
Per-claim witnesses in revision 2 are still only a model-supported entailment check, not a formal
proof. Never relabel the former holdout as independent after investigating its failures. A new
frozen five-question probe includes different terminology, role/condition preservation, absent
information, Amharic and unfamiliar tabular wording. Its outputs must remain untouched by tuning.

## Retained implementation and final decision

**PARTIALLY VERIFIED; general-purpose reasoning is not accepted.** The retained source-aligned
path is implemented, but the user's overall success criterion has not been demonstrated. The
results below supersede any provisional claims in the checkpoint history. No release sign-off
or human UAT is recorded.

### A separate launch root cause

The shell launcher called `PY="$(bootstrap)"`. Its Ollama-host exports occurred inside that
subshell and disappeared before executing the desktop process. The vendor runtime also lacked
Shelf's model-store setting. This can send the app to an older daemon or an empty model store,
independently of retrieval or reasoning quality. An actual-shell test with isolated fake
executables reproduced all three values arriving as `unset`; after correction it passes both
default and explicitly overridden host/store scenarios. Bootstrap now runs in the parent shell,
with an explicit interpreter variable and exported model store. Bash syntax passes. This does
not restart an existing daemon or overwrite user settings; an already-running empty daemon may
still require the application's local-AI repair/registration. Packaged fresh-machine startup
has not been accepted through human UAT.

### What is actually enabled

- `question_execution.py` supplies strict typed objectives, an adaptive plan, call/time/input
  budgets and one recovery round. Clear existing filename, calculation, metadata and confirmed
  operation paths retain their fast routes. Ambiguous longer lookup requests can be classified
  by their objective rather than terminating on their opening verb. That fallback router is
  read-only; file mutations keep their separate preview/confirmation/journal path.
- `investigation_tools.py` provides scoped structured reads and searches. Scope precedes search
  limiting. It retains late indexed chunks and related sentences, reads permitted originals on
  demand, detects known mtime staleness, keys its request cache by filesystem fingerprint,
  rejects stale source identities and symlink redirection, and checks for changes during native
  extraction. Original files are never modified. AV content remains disabled; image refresh
  requests metadata/OCR without captions or location inference. Size/read/text limits and
  decoding-quality failures remain explicit.
- The model proposes self-contained **literal source statements**, not trusted arbitrary prose.
  The backend checks each statement against its own cited evidence, rejects role-changing
  paraphrases and invented numbers/references, removes unrelated extra citations, and retains
  exact locations/identities. A small separate review checks requested-information relevance.
  It remains fallible; `grounding.valid` means the source contract passes, not that semantic
  relevance or completeness is proven. No generated factual inference is enabled solely because
  this same model approved it. Existing calculated results and language-identification inferences
  retain their separate methods/provenance.
- `table_planning.py` can select typed methods, real fields, grouping and predicates from an
  actual bounded schema, then checks plan faithfulness and delegates to the Decimal backend.
  It cannot execute model arithmetic, SQL/code or invented deduplication keys. Its execution
  contracts pass, but unfamiliar live analytical wording still failed the frozen probe.
- Recovery can inspect additional windows, reformulate scoped search or refresh originals. It
  avoids repeating the same model call when a complete permitted scope produces identical text.
  Specific failures distinguish access, unreadable/low-quality content, missing/ambiguous sources,
  model availability, unsupported AV/analysis and resource limits. Related excerpts are not dumped
  after failure. Execution/analysis provenance persists with saved chat metadata.

### Why unrestricted inference remains blocked

The complex self-review protocol rejected even correct statements and was expensive. A simpler
single-claim development pilot passed 5/6, but **approved an unsupported relationship**. This is
an actual correctness blocker, not merely a missing citation or a hypothetical risk. The pilot
is saved as `atomic-verification-rejected-pilot.json`. It does not justify trusting arbitrary
model-authored inferences. Source-aligned delivery improves the demonstrated category of direct
written answers without asserting that abstract explanation, synthesis or arbitrary reasoning
is solved. Domain-independent deterministic analysis remains available.

### Final accuracy and complete-response evidence

All processing was local, with installed Qwen3.5:0.8b on the isolated compatible runtime. No
model/dependency download. Public authored probe scores are **minimum aspects/source/abstention
checks**, not independently verified semantic accuracy. Expected documents/questions were frozen
before each probe; outputs used to correct a category then became regression evidence. The
five-case source-aligned probe included fresh prose, role/condition preservation, missing data,
native Amharic and unfamiliar table wording. No product answer/domain handler was added.

| Evaluation | Minimum checks | Complete median / p95 | Interpretation |
|---|---:|---:|---|
| Matched retained legacy content stage, five frozen questions | 2/5 | 4.385s / 9.126s | Reconstructed legacy inspection/selection stage inside the API harness, not an untouched historical app binary. |
| Source-aligned candidate, same five questions | 4/5 | 12.613s / 28.333s | Purpose, role/condition, absence and Amharic passed; arithmetic objective misrouted. Python peak 245.50MiB, excluding model/browser. |
| Final read-only objective regression on those questions | 4/5 | 10.965s / 22.334s | Wrong file-management guidance eliminated; analytical plan still declined. This is regression, not a second held-out accuracy claim. |
| Two actual repository-document questions, initial / retained | 0/2 → 0/2 | Retained 39.445s / 43.444s | Actual read-only copies of TESTING.md and MODEL_STACK.md; no broad real-document QA acceptance. |
| Existing seven-format API regression, 20 repeats/case | 19/19 | Per case below | All deterministic, zero model calls; not a model-quality score. |

The matched baseline/candidate comparison isolates content-stage behavior within the same
harness. Native runtime cache/host states were not reset for every question; these are small
serial end-to-end samples, not robust population p95 or a cold-start study. Earlier 7-case
experiments and failed approaches remain in artifacts. Scores that counted a role-changing
answer as passing minimum words are explicitly rejected as semantic accuracy evidence.

Final existing API metrics: numeric 6/6, exact source sets 18/18, grounding contracts 17/17,
minimum answer aspects 10/10, actual quotation checks 3/3, absent evidence and clarification
1/1 each. Example median/p95 complete delivery (20 requests): PDF literal 26.556/42.571ms,
mean 19.637/22.838ms, filename 29.010/32.963ms, comparison 22.430/37.135ms, extractive summary
22.709/27.793ms. Extraction precedes query timing. Generated typography OCR is not real-photo
accuracy. Current-task ranking code was unchanged; the prior real-index 2.762s/3.225s general
and 76/97ms exact measurements remain historical retained evidence, not new measurements here.

Model TTFT/load/prompt/generation counters are retained in execution metadata. They are native
JSON generation, not user-visible streaming; the UI receives only the final supported answer.
Python CPU/RSS artifacts exclude the external model runtime and browser. New full-system peaks,
cold full-pipeline latency and generative-answer concurrency during substantial indexing remain
unmeasured. Earlier real-indexing evidence is retained, not relabeled as testing this new path.

### Actual application UI and real-file safety

Installed Firefox loaded the shipped UI against an isolated real service. Calculation, filtered
follow-up, real-document language, generated source contract/click, confirmed rename, historical
source click after chat refresh, history/undo and library navigation were exercised. The AI
answer supplied only one of two relevant conditions. **Overall AI/UI acceptance failed.** The
second harness run continued independent file-operation assertions without relaxing that QA
check: source contract true, clickable generated source true, minimum requested aspects false;
rename/undo/navigation completed and the original copy was restored. No original user files
were mutated. See `browser-ai-initial-incomplete.json` and `browser-ai-continuation.json`.
This is actual browser automation, not native webview or human acceptance.

### Verification commands and scope

Use the documented offline/lightweight flags (`HF_HUB_OFFLINE=1`, `SHELF_FAST_INDEX=1`, Florence,
PaddleOCR and Qwen reranking disabled) and `PYTHONPATH=.` with the existing `.venv`:

```
.venv/bin/python -m unittest tests.test_launcher_environment -v
.venv/bin/python -m unittest tests.test_question_execution -v
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/evaluate_core_v1.py --with-model --repetitions 20 --base-url http://127.0.0.1:11436
.venv/bin/python scripts/evaluate_general_questions.py --dataset data/eval/generalization_final_v4.json --split holdout
.venv/bin/python scripts/evaluate_general_questions.py --real-documents --split all
.venv/bin/python scripts/verify_desktop_browser.py --with-ai
bash -n scripts/run_shelf.sh
```

The evaluation runner requires an existing local model; it never pulls one. After outputs have
influenced a correction, label reruns regression despite a dataset's historical `split` field.
The sandboxed ASGI attempt stalled and was interrupted; approved isolated runs supplied actual
results. One automatic approval-review timeout was retried once; no timed-out launch was counted
as a pass. Final post-scope regression: **265 run, 264 passed, one optional vision skip, 63.582s**.
Previous full checkpoint: 264 run, one skip, 60.659s. Final
source/goal contracts before the two cache/symlink additions: 19 passed, 1.733s. The cache/symlink additions and the final direct-extraction folder-scope test
are included in the complete 265-test result. Launcher regression reproduced failure, then
passed in 0.083s. Diff/staged-diff and inline JavaScript checks are recorded in final checkpoints.

### Current functionality matrix

| Capability | Status | Evidence / limit |
|---|---|---|
| Basic registry, exact retrieval, no-AI availability | Retained / partially verified | Existing regression cases pass; prior large-index latency remains historical evidence. |
| General objective understanding and plans | Partially verified | Typed read-only objective route plus bounded investigation; one unfamiliar analytical objective still declined. |
| Literal written-content answers | Partially verified | New purpose/role/Amharic cases answered with source-aligned statements. Two actual-document questions failed. |
| Abstract explanation, novel relationships, unrestricted synthesis/inference | Blocked on correctness | Self-review approved unsupported relationships. Not enabled as trusted prose. |
| Summary/comparison | Partially verified | Existing deterministic label comparisons/extractive summaries retained; not proof of abstract understanding. |
| Numerical/statistical/spreadsheet analysis | Backend retained; semantic planning partial | Six authored API numeric cases pass; novel live method wording declined. Plans remain deterministic once validated. |
| Source references and grounding | Partially verified | Literal assertion support, exact ID/ref checks, own-source citation pruning, stable IDs, freshness and scope guards. Relevance/completeness still imperfect. |
| Image metadata/OCR | Retained / partially verified | Existing format/metadata/OCR regressions; on-demand text-only inspection. Real-photo transcript accuracy not established. |
| AV | Metadata only | Content/transcription/frame inspection remains unavailable. |
| File/folder operations, history, undo/recovery | Retained / partially verified | Regression suite and actual UI rename/source-link/undo path pass, even after a partial AI answer. No unconfirmed model mutation path. |
| Fallbacks and adaptive investigation | Partially verified | Specific status outcomes, original refresh, changed-source rejection and no unrelated excerpt fallback. Native I/O is cooperative, not forcibly killed. |
| Concurrent indexing/chat | Prior retained evidence only | Earlier real-copy 167-file / 240-interactive-check evidence remains; new generative-answer concurrency not measured. |
| Launcher/runtime handoff | Verified isolated shell contract | Default and explicit host/store propagate; existing user daemon/preferences not rewritten; full fresh-machine setup pending. |
| Actual UI generated-answer acceptance | Failed / partial | Source contract and source opening pass; requested answer completeness fails. Independent file-operation/navigation steps pass. |
| Generalization / real-world readiness | Not accepted | Small authored probes are insufficient, and real-document failures remain. |
| Human UAT | Pending human verification | No actual user has completed acceptance for these changes. |

### Remaining defects and next dependency-ready work

1. **Critical quality blocker:** Qwen3.5:0.8b self-review is not a trustworthy semantic oracle.
   The retained literal-source policy prevents the demonstrated factual paraphrase/role errors,
   but cannot supply every requested interpretation or conclusion. A stronger independently
   validated support method or human-confirmed inference workflow is needed before widening
   displayed claims. No larger model, download or major dependency was authorized/introduced.
2. Completeness remains wrong in the actual UI: a relevant secondary condition was omitted.
   A relevance reviewer accepting the remaining sentence does not fix missing answer aspects.
3. Real-document context remains a bottleneck. Input budgeting is conservative UTF-8 bytes,
   not the exact model tokenizer. It can underuse the available context. The actual-document
   failures examined only 4/20 and 2/24 available windows; these are not complete investigations.
   Validate token-aware accounting and question-aware multi-pass coverage with independent
   ground truth, rather than tuning individual document questions or claiming a model-only cause.
4. Unknown analytical language can still produce an invalid/uncertain plan. Do not silently
   substitute a method, drop predicates or return files as an analytical answer. Current rejection
   is safer than invented mathematics but does not meet the generalized analytical objective.
5. Large scopes enumerate registry metadata; only eight originals/120,000 characters per file
   enter bounded inspection, and at most four windows fit one draft. These limits are disclosed,
   not proof of complete collection understanding. Original extraction/OCR can outlast cooperative
   deadlines; very large files, complex layouts and formula caches require further verification.
6. Cached reads now validate known filesystem mtime/fingerprints; missing freshness metadata
   is not a guarantee of current originals. Stable IDs resolve current files, not archived versions.
   Original/text extraction coverage is explicitly not certified.
7. Add independently checked unfamiliar real-file answers, typo/informal/multilingual questions,
   conflicting evidence and actual photo/scan transcripts. Our authored minimum-word probes are
   not a replacement for this dataset or for human judgment of meaning and readability.
8. Repeat full response/resource/concurrency measurements after quality improves. Current general
   answers cost seconds/tens of seconds; new full-system peaks and cold-pipeline timing remain
   unknown. Do not infer them from millisecond deterministic answers or the old retrieval profile.

Work stops short of general-purpose/release acceptance at these documented quality blockers.
The code, failures and verification artifacts are reviewable; the requested broad intelligence
objective is **not complete**. The next task is independently grounded coverage/intent evaluation
and a validated support method within the authorized local/lightweight constraints, followed by
actual human UAT. No commit, branch reset or unrelated-user-change removal was performed.

Current-task files: new `local_rag/question_execution.py`, `investigation_tools.py`,
`table_planning.py`; integrations in `server.py`, `local_ai.py`, `extract.py`; launcher
`scripts/run_shelf.sh`; new tests `test_question_execution.py`, `test_launcher_environment.py`;
public datasets/runners and expanded browser verification; workflow progress, architecture/model
role/testing notes and evidence. Earlier uncommitted Phase 16 work is preserved.


Final shared-scope checkpoint: the same SQL/chat/UI scope now precedes all query paths, including
fast direct extraction and complete collection analysis; the direct folder-neighbor regression
passes. Final public API repeat on this exact code: **19/19**, 20 repetitions, zero model calls.
Artifacts: `retained-public-api-final-scope.json`, `final-checkpoints.json`, `retained-code-hashes.json`.
The actual public repository inputs from the real-document failure were frozen byte-for-byte;
the reconstructed input SHA matches the recorded run (`real-documents-frozen-inputs.json`).
This preserves reproducibility after the workflow documents themselves were updated.
Final `git diff --check`, staged diff check, shipped inline JS syntax and launcher Bash syntax
all pass. Main/legacy branches, uncommitted user work and local model assets are preserved.

## Follow-up: concise factual response correction

User feedback exposed the still-active legacy evidence-overview fallback. See
`concise_grounded_answers.md`: failed answers no longer dump passages, structured numeric facts
are directly extracted with their own column labels/source, and the UI keeps diagnostics behind
an optional disclosure. Full regression **275 run / one optional skip**; actual concise-fact
Firefox workflow passed. This fixes presentation and a bounded direct-fact category, while the
broader semantic/reasoning blockers documented above remain open. Human retry on the original
personal reports is pending.

## Resumption after the interrupted audit

The prior agent completed a read-only audit and stopped with an HTTP 429 from its own
service. The project’s existing model and settings were used to reproduce the open
document-answer issue in an isolated local runtime. On the same two public repository
documents, the previous pipeline answered neither question. It examined only 6 of 30
and 5 of 33 evidence windows, respectively. One paragraph was split across hard wraps.
The model also had to reproduce passage text verbatim, and a duplicate reference from
the review discarded an otherwise supported answer.

The qualitative path now selects IDs for original passages and assembles the quoted
answer in the backend. Soft-wrapped prose stays together, longer paragraphs separate at
sentence breaks, and Markdown rows keep their boundaries. Narrative table cells can
participate with their row topic and exact source span. The ranker considers related word
forms, phrases and rarity, and can use bounded aspect hints on recovery. The reviewer
still checks whether the selected evidence covers the actual question. Repeated references
count once. Unknown ones remain invalid. A cautious topical filter removes some common-word
matches before review. The answer keeps supporting links, and unverified questions use the
existing brief fallback. The read-only scope and original provenance checks still apply.

The first wider-selection attempt still missed both document questions. Accepting duplicate
references and revising selection improved recall, but a review also admitted unrelated
testing instructions. The topical filter removed those extras. Replacing an entire table row
with a shorter note led the reviewer to reject it, so the retained version keeps the
reviewed row and presents its cells without the raw table delimiters.

Using `scripts/evaluate_general_questions.py --real-documents --split all` on the same
inputs and existing Qwen3.5 model, the retained run met **2/2** source and answer checks,
up from **0/2**. The clean acceptance answer cites human review and human acceptance.
The model choice answer cites the preferred model and the resource figure. Wall time for
the two requests was **17.448s**, compared with **109.415s** before the change. These are
individual runs on the same machine. They do not establish a general latency target.

Changed `investigation_tools.py`, `question_execution.py`, their regression tests and the
Firefox verification script. This is a scoped improvement in passage coverage and
validation. Unseen questions and broader inference still require separate evaluation.

`python -m unittest tests.test_question_execution tests.test_launcher_environment -v`
passed 30 focused checks during development. The retained full suite passed **285 of 286**
with one optional vision skip in **101.727s** using the offline settings from the previous
checkpoint. The two reproduced document inputs have the same SHA-256 in the before and
retained runs. Aggregate timing and results are recorded in the ignored local verification
directory. Working and staged diff checks passed.

Firefox with `--with-ai --concise-facts --base-url http://127.0.0.1:11438` passed the
independent UI flows for OCR, direct grounded answers, source links, calculations, history,
and confirmed rename/undo on a temporary copy. The live qualitative timing answer still
abstained despite selecting a passage containing both relevant conditions. A traced run
showed the reviewer demanding an unrequested exact date and person. A prompt revision
still failed the timing case and regressed one of the two public document questions, so it
was reverted. The live qualitative browser acceptance and general semantic coverage remain
open. The next dependency-ready work is an independently tested method for validating relative
conditions and multipart coverage. The existing Ollama model and original files were preserved.
