# Phase 12 — Performance, privacy and reliability
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 88. Hardware-aware resource management
Detect CPU, RAM and GPU; configure bounded resources and model profiles; avoid degrading computer responsiveness.

## 89. Lazy model loading
Load and unload OCR, vision, embeddings, geo, reranker and LLM on demand; avoid simultaneous residency.

## 90. Background processing optimization
Use bounded workers, batch operations, persistent queues and priority for interactive search.

## 91. Intelligent caching
Cache OCR, extraction, captions, embeddings and geolocation keyed by content and component version; invalidate appropriately.

## 92. Database and vector index optimization
Optimize transactions, indexes and incremental vector updates; ensure consistency of metadata, chunks and vectors.

## 93. Secure filesystem access
Enforce authorized canonical paths on crawl, preview, retrieval and mutations; prevent symlink escape and arbitrary absolute-path access.

## 94. Local API security
Bind loopback, authenticate privileged requests, validate origins and arguments; default rename confirmation to false and restrict provider endpoints.

## 95. Privacy and external data protection
Keep personal data and embeddings local by default; explicitly authorize external transfer; protect credentials and redact logs.

## 96. Prompt injection protection
Treat files, OCR, metadata and retrieved passages as untrusted data; prevent instructions from invoking unauthorized tools or overriding rules.

## 97. Processing failure recovery
Isolate errors, bounded retries, timeouts and crash recovery; ensure failed models do not prevent basic registry/search operations.

## 98. Index and model version management
Track extraction, OCR, embedding and schema versions; use compatible migrations and targeted reprocessing.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
