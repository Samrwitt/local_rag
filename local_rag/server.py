"""Local web UI and JSON API. Access is treated as allowed for this host user."""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from local_rag.envload import load_dotenv

load_dotenv()

from local_rag.answer import ask_verified, call_llm, llm_request_body, local_preview
from local_rag.browse import list_dir, roots
from local_rag.gemini import call_gemini, gemini_configured, verify_gemini
from local_rag.pipeline import index_folder, index_paths
from local_rag.gemini import default_model
from local_rag.settings import EMBEDDING_CANDIDATES, MODEL_ID, RERANKER_CANDIDATES
from local_rag import kb, store

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static" / "index.html"

app = FastAPI(title="Shelf", version="0.3.0")

_job_lock = threading.Lock()
_job = {
    "state": "idle",
    "log": [],
    "stats": None,
    "error": None,
    "cancel": False,
}


def _should_cancel_job() -> bool:
    with _job_lock:
        return bool(_job.get("cancel"))


@app.on_event("startup")
def _warm_models() -> None:
    def run():
        try:
            from local_rag.embedder import warm
            from local_rag.vector_index import get_index
            from local_rag.vision import clip_text_embedding

            warm()
            get_index()
            # Preload CLIP so the first photo query is not a multi-second stall.
            clip_text_embedding("warm-up photo query")
        except Exception:
            pass

    threading.Thread(target=run, daemon=True).start()


class IndexRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    path: str | None = None
    max_files: int = Field(default=400, ge=1, le=5000)
    purge_missing: bool = False


class QueryRequest(BaseModel):
    question: str
    # auto = Gemini first when configured, else local; also: local | gemini | llm
    mode: str = "auto"
    k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None
    kind: str | None = None
    country: str | None = None
    year: str | None = None
    city: str | None = None
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: str = ""
    gemini_model: str | None = None


def _log(message: str) -> None:
    with _job_lock:
        _job["log"].append(message)
        _job["log"] = _job["log"][-200:]


@app.get("/")
def home():
    return FileResponse(STATIC)


@app.get("/api/info")
def info():
    files = store.list_files()
    kb.load_entries()
    return {
        "embedding_model": MODEL_ID,
        "embedding_candidates": EMBEDDING_CANDIDATES,
        "reranker_candidates": RERANKER_CANDIDATES,
        "retrieval": "preprocess → dense + BM25 → RRF → optional rerank → confidence",
        "kb_entries": len(kb.load_entries()),
        "ocr_language": "eng+am possible later",
        "indexed_files": len(files),
        "access": "allowed for the running user; selected files now, auto-crawl later",
        "llm_api": "optional final step only; default path is verified retrieval",
        "gemini_configured": gemini_configured(),
        "gemini_model": default_model(),
        "default_llm_base_url": "http://127.0.0.1:11434/v1",
    }


@app.get("/api/gemini/status")
def gemini_status():
    return verify_gemini()


@app.get("/api/documents")
def documents():
    return {"files": store.list_files()}


@app.post("/api/clear")
def clear_index():
    """Remove all cached/indexed content. Original files on disk are untouched."""
    with _job_lock:
        if _job["state"] == "running":
            raise HTTPException(status_code=409, detail="Wait until indexing finishes, then clear")
        stats = store.clear_all()
        from local_rag.vector_index import invalidate

        invalidate()
        _job["state"] = "idle"
        _job["log"] = ["Shelf cleared. Add files to start again."]
        _job["stats"] = None
        _job["error"] = None
        _job["cancel"] = True  # stop any in-flight indexer
    return {"ok": True, **stats}


@app.get("/api/file")
def open_file(path: str):
    """Serve an original local file for preview / download (host user access)."""
    target = Path(path).expanduser()
    if not target.is_absolute():
        raise HTTPException(status_code=400, detail="Absolute path required")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target, filename=target.name)


@app.post("/api/relations/rebuild")
def rebuild_relations(max_files: int = 400):
    from local_rag import relations

    found = relations.discover_relations(max_files=max_files)
    return {"relations": len(found), "stored": store.relation_count()}


@app.get("/api/browse/roots")
def browse_roots():
    return {"roots": roots()}


@app.get("/api/browse")
def browse(path: str | None = None):
    try:
        return list_dir(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/job")
def job():
    with _job_lock:
        return dict(_job)


@app.post("/api/index/cancel")
def cancel_index():
    """Stop the current indexing job so the user can add other files."""
    with _job_lock:
        if _job["state"] != "running":
            return {"ok": True, "state": _job["state"], "message": "Nothing to stop"}
        _job["cancel"] = True
        _job["log"].append("Stopping… finish the current file, then you can add again.")
        _job["log"] = _job["log"][-200:]
    return {"ok": True, "state": "cancelling"}


@app.post("/api/index")
def start_index(body: IndexRequest):
    paths = [p.strip() for p in body.paths if p and p.strip()]
    folder = body.path.strip() if body.path else None
    if not paths and not folder:
        raise HTTPException(status_code=400, detail="Provide selected file paths, or a folder path")

    with _job_lock:
        if _job["state"] == "running":
            raise HTTPException(
                status_code=409,
                detail="Shelf is still adding files. Wait, or click Stop indexing first.",
            )
        _job["state"] = "running"
        _job["log"] = ["Starting index"]
        _job["stats"] = None
        _job["error"] = None
        _job["cancel"] = False

    def run():
        try:
            if paths:
                stats = index_paths(paths, on_event=_log, should_cancel=_should_cancel_job)
            else:
                # Keep folder adds bounded so the UI does not lock for ages.
                limit = min(int(body.max_files or 80), 120)
                stats = index_folder(
                    folder,
                    max_files=limit,
                    on_event=_log,
                    purge_missing=body.purge_missing,
                    should_cancel=_should_cancel_job,
                )
            from local_rag.vector_index import invalidate

            invalidate()
            with _job_lock:
                cancelled = bool(_job.get("cancel"))
                _job["state"] = "cancelled" if cancelled else "done"
                _job["stats"] = stats
                _job["cancel"] = False
                if cancelled:
                    _log("Indexing stopped. You can add files again.")
        except Exception as exc:
            _log(str(exc))
            with _job_lock:
                _job["state"] = "error"
                _job["error"] = str(exc)
                _job["cancel"] = False

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


@app.post("/api/query")
def query(body: QueryRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    kind = None if not body.kind or body.kind == "any" else body.kind
    result = ask_verified(
        question,
        k=body.k,
        session_id=body.session_id,
        kind=kind,
        country=body.country or None,
        year=body.year or None,
        city=body.city or None,
    )
    hits = result.get("sources") or []
    mode = (body.mode or "auto").lower()
    if mode in {"auto", "default", ""}:
        mode = "gemini" if gemini_configured() else "local"
    payload = {
        "mode": mode,
        "question": question,
        "resolved_question": result.get("resolved_question"),
        "session_id": result.get("session_id"),
        "language": result.get("language"),
        "intent": result.get("intent"),
        "confidence": result.get("confidence"),
        "abstained": result.get("abstained"),
        "stages": result.get("stages"),
        "sources": hits,
        "llm_used": False,
        "answer": result.get("answer"),
        "llm_error": None,
        "preview": local_preview(question, hits, result=result),
    }

    if mode in {"local", "verified"}:
        return payload

    if result.get("abstained") or not hits:
        return payload

    if mode in {"gemini", "ai"}:
        if not gemini_configured():
            return payload
        try:
            payload["answer"] = call_gemini(
                question,
                hits,
                model=body.gemini_model or default_model(),
            )
            payload["llm_used"] = True
            payload["llm_provider"] = "gemini"
        except Exception as exc:
            # Keep the local verified answer if Gemini fails.
            payload["llm_error"] = str(exc)
        return payload

    if mode == "llm":
        request_body = llm_request_body(question, hits, body.llm_model)
        try:
            payload["answer"] = call_llm(
                body.llm_base_url, body.llm_model, body.llm_api_key, request_body
            )
            payload["llm_used"] = True
            payload["llm_provider"] = "openai_compatible"
        except Exception as exc:
            payload["llm_error"] = str(exc)
        return payload

    raise HTTPException(status_code=400, detail=f"Unknown mode: {body.mode}")
