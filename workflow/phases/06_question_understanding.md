# Phase 06 — Advanced question understanding
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 39. Robust natural-language question understanding
Understand broken English, typos, abbreviations, incomplete sentences and informal requests (e.g. bring me pic from dubi; wer is my cv; how much pdf i have; vedio more than 2 hrs). Do not hardcode examples.

## 40. Contextual spelling correction
Use SymSpell, RapidFuzz and contextual evidence; retain original input and protect filenames, names, identifiers and technical terms.

## 41. Semantic question equivalence
Ensure paraphrases such as Italy pics, bring me Italy trip images and show photos I took in Italy retrieve consistently when intent is equivalent; preserve meaningful differences.

## 42. Intelligent intent classification
Route file/content/visual search, filtering, counting, calculation, summarization, comparison, explanation and general knowledge; support compound requests.

## 43. Entity and constraint extraction
Extract people, locations, organizations, dates, filenames, quantities, file types and actions into validated structured fields.

## 44. Temporal question understanding
Resolve relative dates using local timezone and current date; distinguish capture, creation, modification and content dates; clarify ambiguous meanings only when material.

## 45. Geographic question understanding
Distinguish places mentioned, depicted, captured at or associated with events; normalize aliases and retain uncertainty.

## 46. Conversational context understanding
Retain constraints across follow-ups and stable references to displayed files; understand that file, second one, only Rome, what about last year; update only changed constraints.

## 47. Ambiguity detection and clarification
Use context and indexed evidence to resolve ambiguity; ask a brief question only when interpretations materially change outcomes; avoid invented constraints.

## 48. Multilingual and mixed-language questions
Support English, Amharic, code-switching and transliteration where feasible; evaluate cross-language retrieval explicitly.

## 49. Adaptive query reformulation
Retry weak searches using spelling variants, synonyms and alternative phrasing without changing intent; retain original query for exact matching.

## 50. Structured query planning
Produce validated executable plans with operation, terms, entities, filters, tools and response format. Use rules or lightweight models first and local LLM for difficult cases; no arbitrary code execution.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
