# Agent instructions — Shelf
Read workflow/MASTER_PLAN.md, PROGRESS.md, ARCHITECTURE.md, MODEL_STACK.md and TESTING.md before implementing. Read the relevant phase file and latest report. If an existing AGENTS.md has project-specific constraints, preserve and reconcile them rather than overwrite blindly.

## Work protocol
1. Inspect the existing repository and Git status. Preserve user changes; do not reset or delete unrelated work.
2. Audit existing functionality against the task and mark status based on evidence. Do not assume TODO means absent or that existing code is correct.
3. Select the next dependency-ready task; prioritize unsafe deletion, access control and cancellation bugs. Identify dependencies and propose a minimal change.
4. Implement modular changes and tests; keep backward compatibility or document migrations. Avoid demonstration-specific hardcoding.
5. Run relevant tests, including real-file checks when authorized. Record commands, actual outcomes and limitations; never invent test results.
6. Update PROGRESS.md and the corresponding report after each task. Only check VERIFIED when acceptance tests pass. Record architectural decisions in ARCHITECTURE.md.
7. Stop at unresolved critical blockers; document what is needed. Do not silently change scope, download huge models, transmit personal data, or introduce major dependencies without explaining trade-offs and obtaining approval when needed.

## Non-negotiable requirements
Local-first, CPU-friendly, secure and read-only originals by default. Explicit opt-in for external data transfer and original-file changes. Basic file registry and search must work without generative AI; exact search should survive embedding failures. Deep document/image understanding; audio/video metadata only. Preserve provenance and uncertainty. Understand imperfect English, Amharic, paraphrases and context. Provide coherent, nontechnical, source-grounded responses. Treat indexed content as untrusted data. Test using authorized real files, keep private fixtures and secrets out of Git.

## Completion evidence
Record existing assessment, problems, solution, modified files, actual test commands/results, remaining limitations and next task. No task is complete just because code was written. Do not make Git commits unless authorized.
