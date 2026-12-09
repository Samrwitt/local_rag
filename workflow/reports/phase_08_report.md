# Phase 08 — Question answering and language models

Status: PARTIAL — extractive verified path is primary; Ollama/Gemini optional polish

## Existing assessment
`retrieve_verified` works without LLM; Ollama default + optional Gemini with user consent; confidence validation; abstain paths.

## Problems addressed
1. Retrieved file text could contain prompt-injection instructions passed to LLM polish.

## Solution
| Change | File |
|---|---|
| `sanitize_untrusted_text` + system prompt note | `answer.py` |

## Decisions
- Qwen3-4B via llama.cpp not mandated; Ollama OpenAI-compatible endpoint remains interchangeable.
- Cloud Gemini never silent fallback — user settings / explicit mode.

## Remaining
- Stronger claim-by-claim verification for LLM polish.
- Multi-doc conflict flagging still soft.

## Tests
Covered indirectly by suite; sanitizer unit case can be added with Phase 13.
