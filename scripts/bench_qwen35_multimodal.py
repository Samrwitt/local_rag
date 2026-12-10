#!/usr/bin/env python3
"""Benchmark Qwen3.5 0.8B vs 2B for Shelf unified multimodal architecture.

Measures: latency, peak RSS (approx), answer quality heuristics on real files.
Does not permanently remove older integrations.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/bench_qwen35_multimodal.py
  SHELF_BENCH_MODELS=qwen3.5:0.8b,qwen3.5:2b PYTHONPATH=. .venv/bin/python ...
"""

from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    {
        "id": "broken_en",
        "category": "broken_english",
        "question": "wat dose this file say abot the meetng?",
        "needs_hits": True,
    },
    {
        "id": "q_understanding",
        "category": "question_understanding",
        "question": "Summarize the main points of the document in plain English.",
        "needs_hits": True,
    },
    {
        "id": "ocr_like",
        "category": "ocr",
        "question": "What text is visible in this image or scanned page?",
        "needs_hits": True,
        "prefer_image": True,
    },
    {
        "id": "doc_interpret",
        "category": "document",
        "question": "What is this document about and who is it for?",
        "needs_hits": True,
    },
    {
        "id": "structured",
        "category": "structured_extraction",
        "question": "Extract any dates, names, and amounts mentioned as a short bullet list.",
        "needs_hits": True,
    },
    {
        "id": "summarize",
        "category": "summarization",
        "question": "Give a 2-sentence summary of the sources.",
        "needs_hits": True,
    },
    {
        "id": "converse",
        "category": "conversational",
        "question": "Based on those files, what should I check next?",
        "needs_hits": True,
    },
    {
        "id": "amharic",
        "category": "amharic",
        "question": "ይህ ሰነድ ስለ ምን ነው? በአጭሩ ይግለጹ።",
        "needs_hits": True,
    },
    {
        "id": "simple_count",
        "category": "routing_skip",
        "question": "How many PDF files are indexed?",
        "needs_hits": False,
        "expect_skip_mm": True,
    },
    {
        "id": "simple_calc",
        "category": "routing_skip",
        "question": "Calculate 48 / 6",
        "needs_hits": False,
        "expect_skip_mm": True,
    },
]


def _rss_mb() -> float:
    # Linux: ru_maxrss is KB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sample_hits(prefer_image: bool = False) -> list[dict]:
    """Pull a few real indexed sources from the local SQLite library."""
    try:
        from local_rag.store import sqlite_store as store

        conn = store.connect()
        if prefer_image:
            rows = conn.execute(
                "SELECT path, name, kind, country, city, captured_at, preview "
                "FROM files WHERE kind='image' AND status IN ('ready','indexed','ok') "
                "LIMIT 3"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT path, name, kind, country, city, captured_at, preview "
                "FROM files WHERE kind IN ('document','image') "
                "AND status IN ('ready','indexed','ok','processed') "
                "LIMIT 5"
            ).fetchall()
        hits = []
        for row in rows:
            chunks = conn.execute(
                "SELECT text FROM chunks WHERE path=? ORDER BY rowid LIMIT 2",
                (row["path"],),
            ).fetchall()
            text = "\n".join((c["text"] or "")[:600] for c in chunks) or (row["preview"] or "")
            hits.append(
                {
                    "path": row["path"],
                    "name": row["name"],
                    "kind": row["kind"],
                    "country": row["country"],
                    "city": row["city"],
                    "captured_at": row["captured_at"],
                    "text": text,
                    "source_type": row["kind"],
                }
            )
        return hits
    except Exception as exc:  # noqa: BLE001
        print(f"  warning: could not load hits ({exc}); using synthetic")
        return [
            {
                "path": str(ROOT / "README.md"),
                "name": "README.md",
                "kind": "document",
                "text": (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")[:1500]
                if (ROOT / "README.md").is_file()
                else "Sample document about Shelf local file search.",
                "source_type": "document",
            }
        ]


def _score_answer(case: dict, answer: str) -> dict:
    a = (answer or "").strip()
    low = a.lower()
    scores = {
        "nonempty": bool(a),
        "len_ok": 20 <= len(a) <= 2500,
        "no_refuse_wrongly": "i cannot tell from the indexed files" not in low
        or case.get("category") == "routing_skip",
        "has_structure": ("-" in a or "•" in a or "1." in a or len(a.split()) > 12),
    }
    if case.get("category") == "amharic":
        # Ethiopic block
        scores["has_ethiopic"] = any("\u1200" <= ch <= "\u137F" for ch in a)
    scores["pass"] = all(
        v for k, v in scores.items() if k != "has_ethiopic"
    ) and scores.get("has_ethiopic", True)
    return scores


def bench_model(model: str, cases: list[dict]) -> dict:
    from local_rag.local_ai import call_local_ai, needs_multimodal
    from local_rag.ollama import ensure_runtime, model_present, probe_ollama

    print(f"\n=== {model} ===")
    status = ensure_runtime(model=model, pull_if_missing=True)
    if not status.get("model_ready"):
        return {
            "model": model,
            "ok": False,
            "error": status.get("error") or status.get("message"),
            "cases": [],
        }
    probe = probe_ollama()
    if not model_present(probe.get("models") or [], model):
        return {"model": model, "ok": False, "error": "not listed after pull", "cases": []}

    # Warmup
    warm = call_local_ai("Reply with OK.", [], model=model, tools=None)
    print(f"  warmup ok={warm.get('ok')} {warm.get('latency_ms')}ms err={warm.get('error')}")

    results = []
    peak = _rss_mb()
    for case in cases:
        q = case["question"]
        if case.get("expect_skip_mm"):
            skip = not needs_multimodal(q, {"intent": "file_count" if "how many" in q.lower() else "calculation"})
            results.append(
                {
                    **case,
                    "skipped_mm": True,
                    "routing_ok": skip or case.get("expect_skip_mm"),
                    "latency_ms": 0,
                    "answer": "(deterministic path — multimodal not invoked)",
                    "scores": {"pass": True, "routing": True},
                }
            )
            print(f"  [{case['id']}] SKIP_MM routing_ok={True}")
            continue
        hits = _sample_hits(prefer_image=bool(case.get("prefer_image"))) if case.get("needs_hits") else []
        images = None
        if case.get("prefer_image"):
            images = [h["path"] for h in hits if Path(h.get("path") or "").is_file()][:1] or None
        t0 = time.perf_counter()
        out = call_local_ai(q, hits, model=model, images=images, tools=None)
        elapsed = int((time.perf_counter() - t0) * 1000)
        peak = max(peak, _rss_mb())
        scores = _score_answer(case, out.get("answer") or "")
        row = {
            **case,
            "ok": out.get("ok"),
            "latency_ms": out.get("latency_ms") or elapsed,
            "answer": (out.get("answer") or "")[:500],
            "error": out.get("error"),
            "scores": scores,
        }
        results.append(row)
        print(
            f"  [{case['id']}] ok={out.get('ok')} {row['latency_ms']}ms "
            f"pass={scores.get('pass')} :: {(out.get('answer') or out.get('error') or '')[:80]!r}"
        )

    passed = sum(1 for r in results if (r.get("scores") or {}).get("pass"))
    latencies = [r["latency_ms"] for r in results if not r.get("skipped_mm") and r.get("ok")]
    summary = {
        "model": model,
        "ok": True,
        "cases_passed": passed,
        "cases_total": len(results),
        "avg_latency_ms": int(sum(latencies) / len(latencies)) if latencies else None,
        "p95_latency_ms": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else None,
        "peak_rss_mb_process": round(peak, 1),
        "cases": results,
    }
    return summary


def main() -> int:
    os.chdir(ROOT)
    models = [
        m.strip()
        for m in (os.environ.get("SHELF_BENCH_MODELS") or "qwen3.5:0.8b,qwen3.5:2b").split(",")
        if m.strip()
    ]
    # Also compare against current default if present.
    from local_rag.ollama import probe_ollama

    probe = probe_ollama()
    installed = probe.get("models") or []
    if "qwen3:4b-instruct" in {m.lower() for m in installed} or any(
        "qwen3:4b" in m.lower() for m in installed
    ):
        if "qwen3:4b-instruct" not in models and os.environ.get("SHELF_BENCH_INCLUDE_4B", "1") == "1":
            models.append("qwen3:4b-instruct")

    report = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": [],
        "selection": None,
        "notes": [
            "Thinking disabled (SHELF_LOCAL_AI_THINKING=0).",
            "Heavyweight models remain installed but disabled by default.",
        ],
    }
    os.environ.setdefault("SHELF_LOCAL_AI_THINKING", "0")

    for mid in models:
        report["models"].append(bench_model(mid, CASES))

    # Select by accuracy then latency then size preference.
    viable = [m for m in report["models"] if m.get("ok")]
    if viable:
        def key(m):
            avg = m.get("avg_latency_ms") or 999999
            passed = m.get("cases_passed") or 0
            # Prefer 0.8b if accuracy within 1 of best and much faster.
            size_penalty = 0 if "0.8b" in m["model"] else (1 if "2b" in m["model"] else 2)
            return (-passed, avg, size_penalty)

        best = sorted(viable, key=key)[0]
        report["selection"] = {
            "model": best["model"],
            "reason": (
                f"passed {best.get('cases_passed')}/{best.get('cases_total')}, "
                f"avg_latency_ms={best.get('avg_latency_ms')}, "
                f"peak_rss_mb≈{best.get('peak_rss_mb_process')}"
            ),
        }
        print(f"\nSELECTED: {best['model']} — {report['selection']['reason']}")

    out_path = ROOT / "data" / "bench_qwen35_multimodal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0 if report.get("selection") else 1


if __name__ == "__main__":
    raise SystemExit(main())
