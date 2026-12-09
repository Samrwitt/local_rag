# Phase 06 — Advanced question understanding

Status: PARTIAL — spelling/synonym/language path strengthened; full SymSpell stack optional

## Existing assessment
`preprocess.prepare_query`, conversation sticky constraints, place aliases, verified intent routing already present.

## Problems addressed
1. Informal typos (dubi, vedio, pic) not normalized while preserving raw.
2. Missing regression tests for spelling + Amharic detection.

## Solution
| Change | File |
|---|---|
| Spell map + optional RapidFuzz + protect spans | `preprocess.py` |
| Tests | `tests/test_question_understanding.py` |

## Test commands and actual results

```text
PYTHONPATH=. python3 -m unittest discover -s tests
```

**Result:** 36 OK (includes 4 question-understanding tests).

## Decisions
- SymSpell dictionary download not required; small map + RapidFuzz if installed.
- Always retain `PreparedQuery.raw`.

## Remaining limitations
- Limited typo lexicon; Amharic spelling correction not implemented.
- Full structured query planner / LLM planning still rule-based in verified path.

## Next
Continue phases 07–13 audits and gaps.
