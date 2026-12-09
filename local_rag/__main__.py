"""Command line: index, ask (verified), eval, or serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from local_rag.envload import load_dotenv

load_dotenv()

from local_rag.answer import ask_verified, local_preview
from local_rag.pipeline import index_folder, index_paths
from local_rag.settings import EMBEDDING_CANDIDATES


def main():
    parser = argparse.ArgumentParser(description="Local hybrid retrieval")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="Index selected files or a folder")
    index.add_argument("path", nargs="?", help="Folder to crawl (scale-up path)")
    index.add_argument("--files", nargs="+", help="Selected file paths (v1)")
    index.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Soft discovery batch size; 0 = unlimited",
    )
    index.add_argument("--purge-missing", action="store_true")
    index.add_argument("--watch", action="store_true", help="Keep watching folder after index")

    ask = sub.add_parser("ask", help="Verified multi-stage retrieval (no LLM)")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=5)
    ask.add_argument("--session-id", default=None)
    ask.add_argument("--json", action="store_true")

    ev = sub.add_parser("eval", help="Run retrieval eval against the sample set")
    ev.add_argument("--path", default=None)

    fe = sub.add_parser("file-eval", help="Eval personal-file search against real indexed files")
    fe.add_argument("--path", default=None)

    rel = sub.add_parser("relations", help="Discover and store cross-file relationships")
    rel.add_argument("--max-files", type=int, default=400)

    bench = sub.add_parser("benchmark-models", help="Print embedding candidates to benchmark")
    bench.add_argument("--download", action="store_true", help="Attempt to load each candidate")

    serve = sub.add_parser("serve", help="Start the local web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    gem = sub.add_parser("gemini-check", help="Verify GEMINI_API_KEY without printing it")
    desk = sub.add_parser("desktop", help="Launch the desktop app window")
    desk.add_argument("--browser", action="store_true")
    desk.add_argument("--host", default="127.0.0.1")
    desk.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()
    if args.command == "index":
        if args.files:
            stats = index_paths(args.files, on_event=print)
        elif args.path:
            limit = args.max_files if args.max_files and args.max_files > 0 else None
            stats = index_folder(
                args.path,
                max_files=limit,
                on_event=print,
                purge_missing=args.purge_missing,
            )
            if args.watch:
                from local_rag.indexing import start_watching

                watch = start_watching([args.path], on_event=print)
                stats = {**stats, "watch": watch}
        else:
            raise SystemExit("Provide --files or a folder path")
        print(json.dumps(stats))
        return
    if args.command == "ask":
        result = ask_verified(args.question, k=args.k, session_id=args.session_id)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(local_preview(args.question, result=result))
        return
    if args.command == "eval":
        from local_rag.eval_harness import run_eval

        report = run_eval(Path(args.path) if args.path else None)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if args.command == "file-eval":
        from local_rag.file_eval import run_file_eval

        report = run_file_eval(Path(args.path) if args.path else None)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        passes = report.get("passes") or {}
        if passes and not all(passes.values()):
            failed = [k for k, ok in passes.items() if not ok]
            raise SystemExit(f"file-eval gate failed: {', '.join(failed)}")
        return
    if args.command == "relations":
        from local_rag import relations, store

        found = relations.discover_relations(max_files=args.max_files)
        print(json.dumps({"relations": len(found), "stored": store.relation_count()}, indent=2))
        for item in found[:15]:
            print(f"{item.score:.2f} {item.relation_type}: {Path(item.path_a).name} ↔ {Path(item.path_b).name}")
            print("   ", "; ".join(item.reasons))
        return
    if args.command == "benchmark-models":
        print(json.dumps(EMBEDDING_CANDIDATES, indent=2))
        if args.download:
            from transformers import AutoModel, AutoTokenizer

            for key, meta in EMBEDDING_CANDIDATES.items():
                mid = meta["id"]
                try:
                    AutoTokenizer.from_pretrained(mid)
                    AutoModel.from_pretrained(mid)
                    print(f"OK {key}: {mid}")
                except Exception as exc:  # noqa: BLE001
                    print(f"FAIL {key}: {mid} — {exc}")
        return
    if args.command == "serve":
        import uvicorn

        # warning: hide per-request access lines (job polling spam) in the terminal.
        uvicorn.run(
            "local_rag.server:app",
            host=args.host,
            port=args.port,
            reload=False,
            log_level="warning",
            access_log=False,
        )
        return
    if args.command == "gemini-check":
        from local_rag.gemini import verify_gemini

        report = verify_gemini()
        # Never print the API key — only ok/model/error.
        safe = {k: v for k, v in report.items() if k != "key"}
        print(json.dumps(safe, indent=2))
        raise SystemExit(0 if report.get("ok") else 1)
    if args.command == "desktop":
        from desktop_app import main as desktop_main
        import sys

        sys.argv = ["desktop_app.py"]
        if args.browser:
            sys.argv.append("--browser")
        sys.argv.extend(["--host", args.host, "--port", str(args.port)])
        raise SystemExit(desktop_main())


if __name__ == "__main__":
    main()
