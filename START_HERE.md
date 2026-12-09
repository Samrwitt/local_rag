# Setup
Extract this ZIP into the Shelf repository root (the directory containing local_rag/ or your application source). It contains AGENTS.md and workflow/. If AGENTS.md or workflow/ already exists, merge or back up rather than overwrite. No application code is included or modified.

Open the project folder in your coding agent and paste:

> Read AGENTS.md and workflow/MASTER_PLAN.md, PROGRESS.md, ARCHITECTURE.md, MODEL_STACK.md and TESTING.md. Audit the existing codebase against the 109 tasks; record verified, partial, missing and blocked functionality with evidence. Prioritize the critical discovery/indexing and security bugs. Begin the first dependency-ready Phase 1 task, run tests and update progress and the phase report. Do not implement every phase at once or claim untested work is complete.

For later sessions:

> Read AGENTS.md, workflow/PROGRESS.md and the latest phase report. Continue with the next dependency-ready incomplete task. Run tests and update workflow records.

The folder is a specification, not an executable workflow engine. The coding agent must be instructed to read it and needs filesystem access. Some agents need their own project instruction file pointing to AGENTS.md. Review changes and test evidence before advancing. Commit workflow documents to Git if appropriate; do not commit personal test files or secrets.
