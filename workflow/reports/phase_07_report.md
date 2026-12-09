# Phase 07 — Structured queries and reasoning

Status: PARTIAL — SQL library stats + intent routing; spreadsheet Pandas analysis still light

## Existing assessment
Metadata answers, chat overview, relations expansion already present in verified retrieval.

## Problems addressed
1. “How many PDFs” fell through to semantic search instead of exact counts.
2. No reusable stats helper with coverage percentages.

## Solution
| Change | File |
|---|---|
| `library_stats` / `format_stats_answer` | `analytics.py` |
| `_wants_library_stats` early path | `retrieval/verified.py` |
| Tests | `tests/test_analytics_security.py` |

## Test results
Full suite **39 OK** (includes analytics + ACL tests).

## Remaining
- Spreadsheet cell-level Pandas analysis incomplete.
- Cross-file conflicting-fact detection soft.

## Next
Phases 08–13.
