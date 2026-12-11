# Testing and acceptance
Run unit, integration and end-to-end tests using isolated temporary folders and authorized copies of real files. Never test destructive behavior against originals. Keep private files, embeddings, credentials and logs out of Git. Record commands, versions, hardware, corpus size, expected and actual outcomes. Mark blocked tests explicitly.

## Critical regressions
- More than 120 files; large valid video >80 MB; unsupported and empty file metadata.
- Incomplete/permission-denied/disconnected scans never purge existing entries; confirmed deletion soft-marks only.
- Same-size files with identical head/tail but differing middle are not confirmed duplicates.
- Pause/resume/cancel during scanning and processing; restart job recovery; no lock deadlock.
- Unauthorized paths, symlink escape, arbitrary preview paths and unconfirmed rename are rejected.
- No media transcription/frame analysis; model failures preserve basic search; no unapproved cloud transfers.
- Long documents retain final sections and valid source anchors.

## User acceptance examples
- `wer is my cv` → relevant CV files; `bring me pic from dubi` → Dubai-related images, with capture-location uncertainty handled.
- `how much pdf i have` → deterministic count with scope/coverage.
- `vedio more than 2 hrs` → metadata duration filter, no media content analysis.
- `show photos taken in Italy` → distinguish depicted vs capture location; `only Rome` → retain photo and capture constraints; `last year` → add time constraint; `open second one` → stable result reference.
- `find agrement money part` → coherent payment-related answer or source excerpts, with clickable evidence.
- Mixed English/Amharic, paraphrases, spelling errors, ambiguous and no-answer cases; preserve filenames and negation.
- Receipt totals must be deterministic, handle currency and duplicate records, and disclose incomplete coverage.

## Metrics
Discovery coverage, false deletions, duplicate accuracy, OCR CER/WER, geo country/city/distance accuracy and abstention, retrieval Recall@K/MRR/nDCG, intent and constraint accuracy, answer correctness/coherence/readability/citation accuracy, latency and peak RAM. Proposed targets (not measured): >=98% supported indexing, >=90% Recall@10, >=90% typo/broken-English understanding, >=95% citation correctness. Set realistic thresholds after baseline and document deviations. Human review for nontechnical readability.

## General question execution follow-up

Run `tests.test_question_execution` and `tests.test_launcher_environment`, then the complete
suite. The launcher test executes the actual shell handoff with isolated fake binaries and
requires no network/models. `scripts/evaluate_general_questions.py` uses an existing local
runtime and public authored fixtures; `--real-documents` copies actual repository documents.
Record dataset/code hashes and initial versus regression status. A historical `split=holdout`
label does not keep cases independent after outputs guide a correction. Minimum words and
source sets are not semantic correctness. Preserve failed/incomplete actual browser answers,
including when later independent rename/undo assertions succeed. Human UAT stays pending
until an actual user performs it. See `reports/general_question_pipeline.md` for current blockers.
