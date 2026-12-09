# Phase 05 — Text embeddings, search and retrieval
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 31. Multilingual text embeddings
Evaluate Qwen3-Embedding-0.6B against current model and lightweight alternatives. Embed document text, OCR, captions and metadata; version vectors and benchmark English/Amharic.

## 32. Exact and keyword search
Implement filename, substring, exact phrase and identifier retrieval via SQLite FTS5 or equivalent; preserve emails and technical terms.

## 33. Semantic vector search
Retrieve by meaning, synonyms, informal wording and related concepts; evaluate on real queries.

## 34. Hybrid retrieval
Combine lexical, filename, semantic, visual and metadata retrieval selectively; evaluate reciprocal rank fusion.

## 35. Metadata filtering
Apply type, location, category, folder, language, date, size and duration constraints before candidate ranking where possible; handle unknown values explicitly.

## 36. Intelligent reranking
Evaluate Qwen3-Reranker-0.6B selectively; prevent one document's repetitive chunks from dominating.

## 37. Multi-document retrieval
Retrieve complementary evidence and surrounding context across files; avoid fixed top-k for comprehensive requests.

## 38. Retrieval confidence and fallback
Assess evidence sufficiency and retry alternative searches; distinguish no match, partial index, unavailable file and insufficient evidence.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
