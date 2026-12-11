# Concise grounded factual answers — 2026-12-11

Status: **VERIFIED for the defined public/API/UI regression scope**. Human retry on the user's
original documents remains pending. This does not complete the broader general-reasoning scope.

## Assessment and problem

User feedback showed factual questions displaying a failed-verification banner, duplicate
passages and unrelated files. One report already contained a numeric result row, but the
response made the user interpret its columns. The legacy `grounding.evidence_overview` still
selected two excerpts per retrieved file after validation failed. The new investigator had a
safer fallback, so behavior depended on the entry path/version. Ranking could also omit the
needed source even inside a small explicitly permitted collection.

## Implemented correction

- Added `fact_answers.py`, a domain-independent reader for unambiguous labelled numeric fields
  and header-aligned rows. It preserves the source's numeric strings and column labels without
  calculations, percentile conversions or guessed denominators. A multi-measure result retains
  its distinct measures. Results render as natural sentences, preserving abbreviations and exact
  numeric strings. Personal questions use “Your”; other questions use “The”. Column headings stay
  unchanged in evidence metadata. Conflicting values or ambiguous column alignment decline.
- Requested document qualifiers are checked against the same source; a value from another
  report cannot fill that qualifier. No exam names, private filenames or expected answers are
  embedded in product code. Public tests use calibration reports and equipment measurements.
- A small explicit scope can be inspected before top-k ranking discards its factual source:
  at most eight files, bounded indexed text. Existing scope filters and canonical permissions
  remain in force. Native on-demand inspection retains complete record text for the same
  verified fact reader; it can return a fact before calling the model.
- Plain label extraction no longer treats an unlabelled vector of numbers as one scalar value.
  Current question text, rather than an appended conversation label, drives field extraction.
  Successful grounded answers update conversation focus to their actual supporting source.
- Failed verification now returns a short uncertainty statement with no arbitrary claims or
  unrelated source cards. Abstention clears stale claim/source metadata. Valid statements are
  deduplicated and lose the diagnostic heading. Genuine multi-source answers retain attribution
  where the reader needs it; single-source answers use the source link below the answer.
- The UI renders simple bold emphasis after HTML escaping. Main source chips hide internal
  chunk/character-position labels while preserving meaningful document anchors and internal
  provenance. Old saved fallback dumps are collapsed behind optional search details without
  rewriting stored history. Their raw contents are escaped, not executed.

Modified files: new `local_rag/fact_answers.py`; `grounding.py`, `content_inspect.py`,
`investigation_tools.py`, `question_execution.py`, `server.py`; `static/index.html`;
`tests/test_fact_answers.py`, affected grounding/embedding-failure expectations;
`scripts/verify_desktop_browser.py`; workflow records. Existing staged and unstaged work preserved.
No commits, new models/dependencies, external transfers or original-document mutations.

## Actual verification

Commands used offline/fast-index settings, with Florence, PaddleOCR and Qwen reranking disabled:

```
PYTHONPATH=. .venv/bin/python -m unittest tests.test_fact_answers tests.test_grounding tests.test_question_execution -v
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=. .venv/bin/python scripts/verify_desktop_browser.py --concise-facts
node --check /tmp/shelf-concise-final-ui.js
```

- First focused run exposed a column-selection defect: a shared word in two headers selected
  both instead of the specifically requested measure. Distinct header terms and uncovered
  requested terms now resolve selection; repeat passed.
- API regression exposed the requested source being absent from the initial ranking. Bounded
  permitted-scope fact inspection fixed it. Focused API/grounding/investigation run: **44 passed**,
  4.326s. Includes correct field context, multi-measure labels, ambiguity/conflicts, duplicates,
  native inspection with no model, and brief failures with no unrelated source chips.
- Initial full checkpoint: **275 run, one failure, one optional skip**, 94.795s. The failure was
  an old exact-copy assertion expecting “couldn't find”; its replacement also asserts abstention,
  no borrowed value, no source cards and a short message. No factual expectation was relaxed.
- Final full run: **275 run, 274 passed, one optional vision skip**, **49.733s**. This is test-run
  duration, not an application performance benchmark.
- Actual Firefox verification passed: collapsed old diagnostics, escaped emphasis formatting,
  calculations/filter follow-up, concise labelled measures, exactly one supporting source,
  short missing-value uncertainty, confirmed rename, historical source opening after rename,
  history/undo and navigation. The original controlled copy was restored.
  Early harness checks required history-load/response synchronization; the final test waits on
  actual UI/API completion and retains all numeric/source/abstention assertions.
- The user's pasted numeric row was checked locally for correct header/value association and
  rejected for the unrelated document qualifier. Original personal files were not read or copied
  for that check; no identifiable example or personal value is stored in fixtures/reports.
- Git working/staged diff checks and shipped JavaScript syntax passed.
- After the user's explicit natural-sentence clarification, the focused fact/API suite passed
  **11 tests in 1.637s**. It checks sentence wording, neutral versus personal phrasing, acronym
  preservation and unchanged numeric strings. Actual Firefox verification passed again with an
  additional assertion requiring the visible factual answer to begin with a natural sentence.
  The complete 275-test checkpoint above precedes this final presentation-only refinement.

Aggregate evidence: `evidence/2026-12-11/concise-answers/full-regression.json` and
`evidence/2026-12-11/concise-answers/firefox-concise-facts.json`; final wording checks are in
`natural-sentences.json` and `firefox-natural-sentences.json` alongside them. Detailed transient logs live in
ignored `data/verification/concise-answers/`, not in Git.

## Limits and next task

Irregular OCR/table structure or missing column labels can still prevent reliable extraction.
The fact reader is conservative, not universal semantic interpretation. Missing results receive
one short uncertainty response instead of a passage dump. No actual private Grade 8 result or
real-photo OCR accuracy is newly verified here. Broader model reasoning/completeness limitations
in `general_question_pipeline.md` remain open.

## Follow-up on the three source files

Read-only inspection of the completed chat showed that the successful score result used the
labelled numeric parser. The original PDF contains all three values in its native text, and
the application source contains neither the values nor the source filename. The other two
replies came from the model's evidence rejection path. The score report has a complete
table row. The certificate OCR separates the percentile label from its numeric value. It
also labels an average mark, which cannot establish an overall raw score. The PDF and image
versions match closely at the pixel level. The passport OCR separates the printed identifier
from its label and captures both machine-readable lines.

The numeric reader now recognizes a standalone field followed immediately by a numeric
line, and resolves coordinated measures in a shared context. A partial result states the
verified fact and names the missing measure in plain language. The passport reader validates
the number, date and composite check digits and rejects conflicting identifiers. It cites
only the matching number span when using the machine-readable lines. The API can consider
up to 32 explicitly scoped files within one 120,000-character total budget, skipping stale
or missing originals. Native investigation uses the shared grounded extractor. Changes are in
`fact_answers.py`, `content_inspect.py`, `server.py`, `question_execution.py` and `test_fact_answers.py`.

An isolated HTTP replay used the original chat's 17 indexed attachments. All three questions
returned the expected source and answer with no model calls. Fresh local extraction from each
cited original reproduced the answer. The certificate returned the percentile and marked the
raw score unverified. The passport number also matched the printed identifier in fresh OCR.
Only pass/fail summaries were recorded. The original files and chat history were read-only.

The offline full suite ran with `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v`
and the lightweight settings above. **278 ran, 277 passed and one optional vision test was
skipped** in 56.374s. This covered the new partial and complete field lookup cases, a corrupt
machine-readable line, conflicting identifiers and minimal evidence. The first sandboxed test
attempt stalled in local ASGI and was stopped. The isolated replay and complete suite ran
successfully outside that sandbox. Working and staged diff checks passed.

The remaining limit is identifying an explicitly labelled overall raw score. Human review
of the refreshed Shelf UI and broader document reasoning remain separate from this replay.

## Graduation field and repeated statements

The saved prompt asked for the field of study. Its model review accepted GPA and exam
passages, and the renderer repeated accepted statements under each supporting filename.
The relevant certificate instead contains an awarded degree statement with the field of
study. The direct lookup now extracts that field, including across short OCR line breaks.
It requires award wording, asks for clarification on conflicting fields and declines a GPA
substitute. Program names and file paths come from the sources.

Reviewed answers now render each matching normalized statement once and keep source links
below the body. Comparisons still identify the files being compared. A relevant, complete
answer can have an OCR warning recorded internally without a generic partial-answer banner.
If requested information remains missing, the answer gives a brief verification note.
Historical responses remain stored as originally displayed. This formatter deduplicates
matching statements. Semantic equivalence of different phrasings still requires support
from the field lookup or the reasoning path.

Modified `credential_answers.py`, `fact_answers.py`, `content_inspect.py`,
`question_execution.py` and `test_question_execution.py`. The focused run of
`python -m unittest tests.test_question_execution tests.test_fact_answers -v` passed all
37 tests in 1.652s with the offline settings above. The original request passed in both local
answer modes in an isolated HTTP replay with its original attachment scope. Each response had
one natural sentence and one citation. Fresh PDF extraction independently reproduced the field.
The same offline full-suite command ran 280 tests in 84.839s with 279 passing and one
optional vision skip. Working and staged diff checks passed.
Only aggregate verification results were retained outside the private index. The next step is
human review of newly asked questions in the desktop UI.

## Shared image text and answer verification

File metadata and inferred image tags could make the cache appear to contain readable image
text. Local mode bypassed investigation, and an incomplete model review could leave related
but unhelpful excerpts in the visible answer.

The shared text paths now exclude generated metadata and inferred image annotations. If
cached text cannot answer the question, the reader can use local OCR on up to two relevant
authorized images per request. A successful fresh read replaces cached text for that source.
Short labels can pass the interactive OCR quality check. Both local answer modes can use
the same scoped reader. Common field question phrasings share a general label parser, and
explicit transcription returns the readable text with its source and original line breaks.

A quoted fragment must preserve its sentence boundaries and qualifications. Model-reviewed
statements are shown only when the review supports an answer to the requested question. If the
information is unverified, Shelf replies with one sentence and omits unrelated citations.
Indexing and execution details remain in metadata. Independently verified partial field results
can still state which requested value is missing.

Implementation touched `chunking.py`, `content_inspect.py`, `extract.py`, `fact_answers.py`,
`investigation_tools.py`, `models/ocr_engine.py`, `question_execution.py`, `question_intent.py`,
`server.py`, `vision.py`, `static/index.html`, the desktop harness and investigation tests.
No new subject-specific handlers, dependencies or external transfers were needed.

Focused execution, fact, intent, grounding and launcher tests passed all **65** checks in
16.368s. The offline full suite ran **283** tests in 80.604s with **282 passing and one optional
vision skip**. The HTTP tests rendered a real PNG, seeded a metadata-only cache and verified a
grounded field answer, explicit transcription and a brief missing-field response. The verified
OCR result came from the original image without a model call. Tests also verified rejection of
a clipped condition and an incomplete model review. Firefox passed
`python scripts/verify_desktop_browser.py --concise-facts` with **13 checks**, including local
OCR on a different image and display of one grounded sentence with its source. JavaScript
syntax and both Git diff checks passed.

OCR depends on image quality and installed language support. Relevance review remains fallible
for qualitative questions. The next generalization check should use unfamiliar image layouts,
languages and questions that require reasoning across sources.
