# Phase 12 — Performance, privacy and reliability

Status: PARTIAL — loopback default + ACL hardened; more rate-limit/auth work remains

## Existing assessment
Default host `127.0.0.1`, ONNX lazy embed, CLIP opt-in, job requeue, preview ACL, soft model failure → registry still works.

## Problems addressed
1. Symlink escape: indexed link path could authorize a different resolved target.
2. ACL regression coverage.
3. No hardware-aware default batch/worker sizing.

## Solution
| Change | File |
|---|---|
| Authorize only resolved path | `server.py` `_authorized_local_path` |
| Symlink escape test | `tests/test_analytics_security.py` |
| CPU/RAM profile + env defaults | `ops/hardware.py`, startup `/api/info` |

## Decisions
- Empty `authorized_roots` does not open whole filesystem for preview.
- Privileged remote bind remains opt-in via `--host`.

## Remaining
- No API token auth yet (local-only assumption).
- Prompt-injection sanitize added for LLM source packs (Phase 08).
- Hardware auto-profile present; GPU detection not required for CPU path.
- Rename `confirm` now defaults to **false** (plan-first).

## Next
Phase 08–11 / 13 audits and remaining gaps.
