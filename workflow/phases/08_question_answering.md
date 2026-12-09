# Phase 08 — Question answering and language models
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 56. Question answering without a generative LLM
Return extractive facts, passages, structured results and files using coherent templates. Basic search must work even if embeddings fail.

## 57. Local language model integration
Evaluate quantized Qwen3-4B-Instruct-2507 via llama.cpp or Ollama for question interpretation, QA, summarization and reasoning; keep interchangeable.

## 58. Optional external LLM integration
Use provider-independent adapters; require explicit consent before sending selected personal evidence outside the computer; never silently fall back to cloud.

## 59. Evidence-grounded answer generation
Ground personal-file claims in retrieved evidence; separate general knowledge and inferred claims; never invent filenames, values or locations.

## 60. Multi-document answer synthesis
Combine evidence coherently, remove repetition and flag conflicting facts; do not concatenate raw passages.

## 61. Answer verification
Verify claims, numbers and citations against actual retrieved evidence; remove or qualify unsupported statements.

## 62. Missing and uncertain information
Explain what was found and what remains unknown; suggest useful alternatives; abstain rather than fabricate.

## 63. General knowledge questions
Route unrelated questions to the available LLM; label general knowledge distinctly and explain limitations when no LLM is available.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
