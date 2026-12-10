# Phase 16 — Shelf V1 core verification and performance

Read ../../AGENTS.md and ../TESTING.md. The user's 2026-12-10 V1 request is the
acceptance scope. Earlier narrow phase summaries do not defer required analysis,
copy/folder management or safe undo. Prior 109-task totals are historical evidence.

## Dependency-ready execution
1. Fix confirmation, canonical authorization, tool scoping and external-transfer bypasses.
   Preserve originals in all tests; use temporary copies for mutations.
2. Establish failure-path API availability and profile the existing local index.
   Cache reusable work only with correct content/scope invalidation.
3. Verify unseen written-content questions on supported formats and real OCR documents;
   keep source/page/sheet/cell references. File lists are insufficient content answers.
4. Complete validated general-purpose collection analysis with complete enumeration,
   deterministic numbers, duplicate/missing-data handling and explicit coverage.
5. Finish operation journaling/recovery/undo and remaining file/folder actions before
   calling file management complete. Verify with interrupted operations on copies.
6. Measure OCR/metadata, indexing/chat concurrency, Qwen inference and desktop usability.
   Keep heavyweight vision deferred by default and audio/video metadata-only.
7. Repeat labeled accuracy/performance cases, then human UAT and final acceptance.

## Current evidence
See ../reports/phase_16_performance_core.md for the functionality matrix, test commands,
measured before/after results and practical UAT checklist. Current scope is PARTIAL.
No historical VERIFIED count or passing unit suite establishes overall V1 completion.
