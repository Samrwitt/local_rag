# Phase 13 — Testing and evaluation
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 99. Real-world file testing
Use authorized real documents, spreadsheets, photos, screenshots, receipts, media and multilingual files; include corrupt, large, nested and restricted files. Keep private fixtures out of Git.

## 100. Discovery and indexing evaluation
Measure coverage, completion, sync accuracy, duplicates and recovery; regression-test incomplete scans, 120-file and 80 MB caps, cancellation and symlink escapes.

## 101. OCR and image understanding evaluation
Measure OCR CER/WER, caption/object correctness, visual retrieval, speed and memory on real English/Amharic data.

## 102. Geographic metadata evaluation
Test GPS extraction, offline reverse geocoding and visual prediction separately with known locations; measure country/city accuracy, distance and abstention.

## 103. Retrieval quality evaluation
Measure Recall@K, Precision@K, MRR and nDCG; compare lexical, semantic, hybrid and reranked systems on labeled real questions.

## 104. Question understanding evaluation
Test typos, broken English, paraphrases, ambiguity, mixed languages, temporal/geographic constraints and follow-ups; measure intent and constraint accuracy.

## 105. Answer quality evaluation
Assess factual correctness, grounding, readability, coherence, completeness and source accuracy with/without LLM; include conflicting and missing evidence.

## 106. Performance evaluation
Measure throughput, latency, model time, RAM/CPU/GPU and responsiveness across hardware and corpus sizes; report actual conditions.

## 107. Security and reliability testing
Test unauthorized paths, symlinks, prompt injection, external consent, interrupted jobs, database failures and unavailable models; verify no unauthorized modifications.

## 108. End-to-end user acceptance testing
Have nontechnical users perform real tasks; document problems and improve onboarding, search, answers and file interactions.

## 109. Final system validation and documentation
Audit architecture, dependencies, regressions and gaps; document installation, configuration, API, hardware requirements, test results and known limitations.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
