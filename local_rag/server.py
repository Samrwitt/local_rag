"""Local web UI and JSON API. Access is treated as allowed for this host user."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from local_rag.envload import load_dotenv

load_dotenv()

from local_rag.answer import ask_verified, call_llm, llm_request_body, local_preview
from local_rag.browse import list_dir, roots
from local_rag.crawl.config import DEFAULT_CONFIG_PATH, load_crawl_config
from local_rag.gemini import call_gemini, default_model, gemini_configured, verify_gemini
from local_rag.library import build_library, filter_library
from local_rag.permissions import load_permissions, save_permissions
from local_rag.pipeline import index_folder, index_paths
from local_rag.settings import MODEL_ID
from local_rag import kb, store

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static" / "index.html"

app = FastAPI(title="Shelf", version="0.4.0")

_job_lock = threading.Lock()
_job = {
    "state": "idle",
    "log": [],
    "stats": None,
    "error": None,
    "cancel": False,
    "pause": False,
    "progress": {
        "discovered": 0,
        "processed": 0,
        "pending": 0,
        "failed": 0,
        "unchanged": 0,
    },
}


def _empty_progress() -> dict:
    return {"discovered": 0, "processed": 0, "pending": 0, "failed": 0, "unchanged": 0}


def _should_cancel_job() -> bool:
    """Return True if cancelled. Block while paused so indexing can resume."""
    while True:
        with _job_lock:
            if _job["cancel"]:
                return True
            if not _job.get("pause"):
                return False
        time.sleep(0.35)


def _set_progress(update: dict) -> None:
    with _job_lock:
        prog = dict(_job.get("progress") or _empty_progress())
        prog.update({k: int(v) for k, v in update.items() if k in prog})
        _job["progress"] = prog


@app.on_event("startup")
def _warm_models() -> None:
    def run():
        try:
            from local_rag.embedder import warm
            from local_rag.vector_index import get_index
            from local_rag.vision import clip_text_embedding

            warm()
            get_index()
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
    mode: str = "local"
    k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None
    kind: str | None = None
    country: str | None = None
    year: str | None = None
    city: str | None = None
    category: str | None = None
    folder: str | None = None
    size_min: int | None = None
    size_max: int | None = None
    date_from: str | None = None
    date_to: str | None = None
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: str = ""
    gemini_model: str | None = None


class CrawlConfigUpdate(BaseModel):
    exclude_dirs: list[str] | None = None
    exclude_filenames: list[str] | None = None
    max_depth: int | None = None


class PermissionsUpdate(BaseModel):
    file_modify: bool | None = None
    asked_file_modify: bool | None = None


class RenameRequest(BaseModel):
    items: list[dict] = Field(default_factory=list)
    session_id: str | None = None
    confirm: bool = True


def _log(message: str) -> None:
    with _job_lock:
        _job["log"].append(message)
        _job["log"] = _job["log"][-200:]


@app.get("/")
def home():
    return FileResponse(
        STATIC,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/info")
def info():
    files = store.list_files()
    return {
        "name": "Shelf",
        "indexed_files": len(files),
        "ready": len(files) > 0,
        "gemini_configured": gemini_configured(),
        "gemini_model": default_model(),
        "embedding_model": MODEL_ID,
        "kb_entries": len(kb.load_entries()),
        "permissions": load_permissions(),
    }


@app.get("/api/permissions")
def get_permissions():
    return load_permissions()


@app.post("/api/permissions")
def set_permissions(body: PermissionsUpdate):
    update = {k: v for k, v in body.model_dump().items() if v is not None}
    if "file_modify" in update:
        update["asked_file_modify"] = True
    return {"ok": True, **save_permissions(update)}


@app.post("/api/files/rename")
def rename_files(body: RenameRequest):
    from local_rag.file_actions import RenameOp, apply_renames, clear_pending, get_pending, set_pending

    if not load_permissions().get("file_modify"):
        raise HTTPException(status_code=403, detail="Rename access is off")
    ops = []
    if body.items:
        for item in body.items:
            path = (item.get("path") or "").strip()
            new_name = (item.get("new_name") or "").strip()
            old_name = (item.get("old_name") or Path(path).name).strip()
            if path and new_name:
                ops.append(RenameOp(path=path, old_name=old_name, new_name=new_name))
    else:
        ops = get_pending(body.session_id)
    if not ops:
        raise HTTPException(status_code=400, detail="No rename plan to apply")
    if not body.confirm:
        set_pending(body.session_id, ops)
        return {"ok": True, "needs_confirm": True, "rename_plan": [op.to_dict() for op in ops]}
    result = apply_renames(ops)
    clear_pending(body.session_id)
    return {"ok": result.get("ok", False), **result}


@app.get("/api/gemini/status")
def gemini_status():
    return verify_gemini()


@app.get("/api/documents")
def documents():
    return {"files": store.list_files()}


@app.get("/api/library")
def library():
    return build_library()


@app.get("/api/library/filter")
def library_filter(
    kind: str | None = None,
    year: str | None = None,
    country: str | None = None,
    city: str | None = None,
    category: str | None = None,
    folder: str | None = None,
    size_min: int | None = None,
    size_max: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
):
    return {
        "files": filter_library(
            kind=kind,
            year=year,
            country=country,
            city=city,
            category=category,
            folder=folder,
            size_min=size_min,
            size_max=size_max,
            date_from=date_from,
            date_to=date_to,
        )
    }


@app.get("/api/crawl/config")
def get_crawl_config():
    cfg = load_crawl_config()
    return {
        "exclude_dirs": sorted(cfg.exclude_dirs),
        "exclude_filenames": sorted(cfg.exclude_filenames),
        "exclude_name_prefixes": list(cfg.exclude_name_prefixes),
        "exclude_suffixes": sorted(cfg.exclude_suffixes),
        "max_depth": cfg.max_depth,
        "path": str(DEFAULT_CONFIG_PATH),
    }


@app.post("/api/crawl/config")
def save_crawl_config(body: CrawlConfigUpdate):
    current = get_crawl_config()
    payload = {
        "exclude_dirs": body.exclude_dirs if body.exclude_dirs is not None else current["exclude_dirs"],
        "exclude_filenames": body.exclude_filenames
        if body.exclude_filenames is not None
        else current["exclude_filenames"],
        "exclude_name_prefixes": current["exclude_name_prefixes"],
        "exclude_suffixes": current["exclude_suffixes"],
        "max_depth": body.max_depth if body.max_depth is not None else current["max_depth"],
        "follow_symlinks": False,
    }
    DEFAULT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_CONFIG_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, **payload}


@app.post("/api/clear")
def clear_index():
    """Remove all cached/indexed content. Original files on disk are untouched."""
    with _job_lock:
        if _job["state"] == "running":
            raise HTTPException(status_code=409, detail="Wait until adding finishes, then clear")
        stats = store.clear_all()
        from local_rag.vector_index import invalidate

        invalidate()
        _job["state"] = "idle"
        _job["log"] = ["Shelf cleared. Add folders to start again."]
        _job["stats"] = None
        _job["error"] = None
        _job["cancel"] = True
        _job["pause"] = False
        _job["progress"] = _empty_progress()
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


@app.get("/api/reveal")
def reveal_folder(path: str):
    """Return the containing folder so the UI can jump there."""
    target = Path(path).expanduser()
    if not target.is_absolute():
        raise HTTPException(status_code=400, detail="Absolute path required")
    folder = target.parent if target.is_file() else target
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Folder not found")
    return {"folder": str(folder), "file": str(target) if target.is_file() else None}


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
    with _job_lock:
        if _job["state"] != "running":
            return {"ok": True, "state": _job["state"], "message": "Nothing to stop"}
        _job["cancel"] = True
        _job["pause"] = False
        _job["log"].append("Stopping… finish the current file, then you can add again.")
        _job["log"] = _job["log"][-200:]
    return {"ok": True, "state": "cancelling"}


@app.post("/api/index/pause")
def pause_index():
    with _job_lock:
        if _job["state"] != "running":
            return {"ok": False, "state": _job["state"], "message": "Nothing to pause"}
        _job["pause"] = True
        _job["log"].append("Paused. Resume when you are ready.")
        _job["log"] = _job["log"][-200:]
    return {"ok": True, "state": "paused"}


@app.post("/api/index/resume")
def resume_index():
    with _job_lock:
        if _job["state"] != "running":
            return {"ok": False, "state": _job["state"], "message": "Nothing to resume"}
        _job["pause"] = False
        _job["log"].append("Resumed.")
        _job["log"] = _job["log"][-200:]
    return {"ok": True, "state": "running"}


@app.post("/api/index")
def start_index(body: IndexRequest):
    paths = [p.strip() for p in body.paths if p and p.strip()]
    folder = body.path.strip() if body.path else None
    if not paths and not folder:
        raise HTTPException(status_code=400, detail="Choose a file or folder first")

    with _job_lock:
        if _job["state"] == "running":
            raise HTTPException(
                status_code=409,
                detail="Shelf is still adding files. Pause, resume, or stop first.",
            )
        _job["state"] = "running"
        _job["log"] = ["Starting…"]
        _job["stats"] = None
        _job["error"] = None
        _job["cancel"] = False
        _job["pause"] = False
        _job["progress"] = _empty_progress()

    def run():
        try:
            from local_rag import store as store_mod

            if paths:
                job_id = store_mod.enqueue_job("index_paths", {"paths": paths})
                _log(f"Queued add #{job_id}")
                stats = index_paths(
                    paths,
                    on_event=_log,
                    should_cancel=_should_cancel_job,
                    on_progress=_set_progress,
                )
                store_mod.update_job(
                    job_id,
                    state="cancelled" if _should_cancel_job() else "done",
                )
            else:
                limit = min(int(body.max_files or 80), 120)
                job_id = store_mod.enqueue_job(
                    "index_folder",
                    {"root": folder, "max_files": limit, "purge_missing": body.purge_missing},
                )
                _log(f"Queued add #{job_id}")
                if body.purge_missing:
                    from local_rag.indexing import sync_roots

                    stats = sync_roots(
                        [folder],
                        max_files=limit,
                        on_event=_log,
                        should_cancel=_should_cancel_job,
                    )
                else:
                    stats = index_folder(
                        folder,
                        max_files=limit,
                        on_event=_log,
                        purge_missing=False,
                        should_cancel=_should_cancel_job,
                        on_progress=_set_progress,
                    )
                store_mod.update_job(
                    job_id,
                    state="cancelled" if _should_cancel_job() else "done",
                )
            from local_rag.vector_index import invalidate

            invalidate()
            with _job_lock:
                cancelled = bool(_job.get("cancel"))
                _job["state"] = "cancelled" if cancelled else "done"
                _job["stats"] = stats
                _job["cancel"] = False
                _job["pause"] = False
                if cancelled:
                    _log("Stopped. You can add files again.")
        except Exception as exc:
            _log(str(exc))
            with _job_lock:
                _job["state"] = "error"
                _job["error"] = str(exc)
                _job["cancel"] = False
                _job["pause"] = False

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


def _apply_source_filters(hits: list[dict], body: QueryRequest) -> list[dict]:
    out = []
    for hit in hits:
        path = hit.get("path") or ""
        if body.folder and body.folder.lower() not in path.lower():
            continue
        if body.category:
            cat = (hit.get("category") or "").lower()
            if cat != body.category.lower():
                # category may only live on files table — soft skip if missing
                if cat:
                    continue
        if body.size_min is not None or body.size_max is not None:
            size = hit.get("size")
            if size is None:
                try:
                    size = Path(path).stat().st_size if path else None
                except OSError:
                    size = None
            if body.size_min is not None and (size is None or int(size) < body.size_min):
                continue
            if body.size_max is not None and (size is None or int(size) > body.size_max):
                continue
        when = (hit.get("captured_at") or "")[:10]
        if body.date_from and when and when < body.date_from:
            continue
        if body.date_to and when and when > body.date_to:
            continue
        out.append(hit)
    return out


@app.post("/api/query")
def query(body: QueryRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Type something to search")
    kind = None if not body.kind or body.kind == "any" else body.kind
    result = ask_verified(
        question,
        k=max(body.k, 8),
        session_id=body.session_id,
        kind=kind,
        country=body.country or None,
        year=body.year or None,
        city=body.city or None,
    )
    hits = _apply_source_filters(result.get("sources") or [], body)[: body.k]
    mode = (body.mode or "local").lower()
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
        "abstained": result.get("abstained") or not hits,
        "needs_access": bool(result.get("needs_access")),
        "access_kind": result.get("access_kind"),
        "needs_confirm": bool(result.get("needs_confirm")),
        "rename_plan": result.get("rename_plan") or [],
        "rename_result": result.get("rename_result"),
        "stages": result.get("stages"),
        "sources": hits if not result.get("rename_plan") else (result.get("sources") or hits),
        "llm_used": False,
        "answer": result.get("answer"),
        "llm_error": None,
        "preview": local_preview(question, hits, result=result),
        "permissions": load_permissions(),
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
