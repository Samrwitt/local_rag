"""Local web UI and JSON API. Access is treated as allowed for this host user."""

from __future__ import annotations

from local_rag.performance import profile_request

import json
import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from local_rag.envload import load_dotenv

load_dotenv()

from local_rag.answer import ask_verified, call_llm, llm_request_body, local_preview
from local_rag.browse import list_dir, personal_pc_root, roots
from local_rag.crawl.config import DEFAULT_CONFIG_PATH, load_crawl_config
from local_rag.gemini import call_gemini, default_model, gemini_configured, verify_gemini
from local_rag.library import build_library, filter_library
from local_rag.local_ai import call_local_ai, needs_multimodal
from local_rag.permissions import load_permissions, save_permissions
from local_rag.pipeline import index_folder, index_paths
from local_rag.question_intent import (
    answer_addresses_question,
    classify_question,
    wants_content_inspection,
)
from local_rag.settings import MODEL_ID, ROOT, STATIC_DIR
from local_rag.ollama import DEFAULT_BASE_URL as OLLAMA_DEFAULT_URL
from local_rag.ollama import DEFAULT_MODEL as OLLAMA_DEFAULT_MODEL
from local_rag.ollama import ensure_runtime_async, get_ai_status, probe_ollama
from local_rag.setup_ai import (
    bundled_model_dir,
    ensure_bundled_model_async,
    get_setup_status,
)
from local_rag.user_settings import (
    get_settings,
    public_settings,
    resolved_answer_mode,
    resolved_gemini_key,
    resolved_ollama,
    save_settings,
)
from local_rag import kb, store

STATIC = STATIC_DIR / "index.html"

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
        "registered": 0,
        "processed": 0,
        "pending": 0,
        "failed": 0,
        "unchanged": 0,
        "skipped": 0,
        "incomplete": 0,
        "coverage_gaps": 0,
        "searchable": 0,
        "stage": "idle",
        "files_per_min": None,
        "eta_seconds": None,
        "chat_ready": False,
    },
}


def _empty_progress() -> dict:
    return {
        "discovered": 0,
        "registered": 0,
        "processed": 0,
        "pending": 0,
        "failed": 0,
        "unchanged": 0,
        "skipped": 0,
        "incomplete": 0,
        "coverage_gaps": 0,
        "searchable": 0,
        "stage": "idle",
        "files_per_min": None,
        "eta_seconds": None,
        "chat_ready": False,
        "reasons": {},
        "last_path": None,
    }


def _job_cancelled() -> bool:
    """Non-blocking cancel check — never waits on pause."""
    with _job_lock:
        return bool(_job["cancel"])


def _wait_if_paused() -> bool:
    """Block while paused. Return True if cancelled (including during pause)."""
    while True:
        with _job_lock:
            if _job["cancel"]:
                return True
            if not _job.get("pause"):
                return False
        time.sleep(0.35)


def _should_cancel_job() -> bool:
    """For indexing loops: honor pause, then report cancel. Never deadlocks at end-of-job."""
    if _wait_if_paused():
        return True
    return _job_cancelled()


def _set_progress(update: dict) -> None:
    with _job_lock:
        prog = dict(_job.get("progress") or _empty_progress())
        for key, value in update.items():
            if key == "reasons" and isinstance(value, dict):
                merged = dict(prog.get("reasons") or {})
                for reason, count in value.items():
                    try:
                        merged[str(reason)] = int(count)
                    except (TypeError, ValueError):
                        continue
                prog["reasons"] = merged
                continue
            if key in {"last_path", "stage"}:
                prog[key] = value
                continue
            if key == "chat_ready":
                prog[key] = bool(value)
                continue
            if key in {"files_per_min", "eta_seconds"}:
                if value is None:
                    prog[key] = None
                else:
                    try:
                        prog[key] = float(value) if key == "files_per_min" else int(value)
                    except (TypeError, ValueError):
                        continue
                continue
            if key in prog or key in {
                "discovered",
                "registered",
                "processed",
                "pending",
                "failed",
                "unchanged",
                "skipped",
                "incomplete",
                "coverage_gaps",
                "searchable",
            }:
                try:
                    prog[key] = int(value)
                except (TypeError, ValueError):
                    continue
        # Existing searchable library also unlocks chat during a new job.
        if not prog.get("chat_ready"):
            try:
                with store.connect() as conn:
                    existing = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM files WHERE COALESCE(status,'active') "
                            "NOT IN ('missing','error','discovered')"
                        ).fetchone()[0]
                    )
                if existing >= 5:
                    prog["chat_ready"] = True
            except Exception:
                pass
        _job["progress"] = prog


def _indexing_coverage() -> dict:
    """Snapshot for answers while a background job is still running."""
    with _job_lock:
        running = _job.get("state") == "running"
        prog = dict(_job.get("progress") or {})
    if not running:
        return {"indexing": False}
    pending = int(prog.get("pending") or 0)
    searchable = int(prog.get("searchable") or 0)
    discovered = int(prog.get("discovered") or 0)
    note = None
    if pending > 0:
        note = (
            f"Indexing is still running — about {searchable} files are searchable so far"
            + (f" of {discovered} found" if discovered else "")
            + f", with roughly {pending} left. Matching files may still be processing."
        )
    return {
        "indexing": True,
        "pending": pending,
        "searchable": searchable,
        "discovered": discovered,
        "stage": prog.get("stage"),
        "chat_ready": bool(prog.get("chat_ready")),
        "note": note,
    }


@app.on_event("startup")
def _warm_models() -> None:
    def run():
        try:
            from local_rag.ops.hardware import apply_env_defaults

            applied = apply_env_defaults()
            if applied.get("applied"):
                _log(
                    f"Hardware profile {applied['resources'].get('profile')}: "
                    + ", ".join(f"{k}={v}" for k, v in applied["applied"].items())
                )
        except Exception:
            pass
        try:
            n = store.requeue_interrupted_jobs()
            if n:
                _log(f"Requeued {n} interrupted indexing job(s)")
        except Exception:
            pass
        # Resume one pending job if any (crash recovery).
        try:
            from local_rag.indexing import run_job

            pending = store.next_job(("pending",))
            if pending:
                _log(f"Resuming persistent job #{pending['id']} ({pending['type']})")
                with _job_lock:
                    if _job["state"] != "running":
                        _job["state"] = "running"
                        _job["cancel"] = False
                        _job["pause"] = False
                        _job["progress"] = _empty_progress()
                stats_wrap = run_job(
                    pending["id"],
                    on_event=_log,
                    should_cancel=_should_cancel_job,
                )
                with _job_lock:
                    _job["state"] = "done" if stats_wrap.get("ok") else "error"
                    _job["stats"] = stats_wrap.get("stats")
                    _job["error"] = stats_wrap.get("error")
                    _job["cancel"] = False
                    _job["pause"] = False
        except Exception:
            pass
        # Auto-watch authorized roots when configured.
        try:
            cfg = load_crawl_config()
            if cfg.authorized_roots:
                from local_rag.indexing import start_watching

                start_watching(cfg.authorized_roots, on_event=_log)
        except Exception:
            pass
        try:
            from local_rag.embedder import warm

            # Chunk snapshots load lazily for the selected chat. An eager global
            # snapshot blocks scoped reads and allocates unrelated document text.
            warm()
        except Exception:
            pass
        # Built-in local AI — prefer bundled weights (no network); else Ollama pull.
        try:
            prefs = get_settings()
            if bundled_model_dir():
                ensure_bundled_model_async(pull_if_missing=False)
            else:
                ensure_runtime_async(
                    model=prefs.get("ollama_model") or OLLAMA_DEFAULT_MODEL,
                    base_url=prefs.get("ollama_base_url") or OLLAMA_DEFAULT_URL,
                    pull_if_missing=True,
                )
        except Exception:
            pass

    threading.Thread(target=run, daemon=True).start()


class IndexRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    path: str | None = None
    # None / 0 = unlimited discovery (processed in batches).
    max_files: int | None = Field(default=None)
    purge_missing: bool = False
    watch: bool = False
    chat_id: str | None = None
    # Continue a truncated folder walk from a prior checkpoint last_path.
    resume_after: str | None = None


class QueryRequest(BaseModel):
    question: str
    mode: str = "auto"
    k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None
    chat_id: str | None = None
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
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str = ""
    gemini_model: str | None = None
    gemini_api_key: str | None = None


class SettingsUpdate(BaseModel):
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    answer_mode: str | None = None
    clear_gemini_key: bool = False
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    onboarding_complete: bool | None = None


class ChatCreate(BaseModel):
    title: str | None = None


class ChatUpdate(BaseModel):
    title: str


class ChatDetach(BaseModel):
    path: str


class CrawlConfigUpdate(BaseModel):
    exclude_dirs: list[str] | None = None
    exclude_filenames: list[str] | None = None
    max_depth: int | None = None


class PermissionsUpdate(BaseModel):
    file_modify: bool | None = None
    asked_file_modify: bool | None = None
    external_llm: bool | None = None
    asked_external_llm: bool | None = None


class RenameRequest(BaseModel):
    items: list[dict] = Field(default_factory=list)
    session_id: str | None = None
    # Default false — first call returns a plan for explicit confirmation.
    confirm: bool = False


from local_rag.collection_analysis import AnalysisPlan


class AnalysisRequest(BaseModel):
    plan: AnalysisPlan
    chat_id: str | None = None
    paths: list[str] | None = None


@app.post("/api/analyze")
def analyze_collection(body: AnalysisRequest):
    from local_rag.collection_analysis import analyze
    from local_rag.ops.interactive import interactive_session

    scope = set(store.list_chat_paths(body.chat_id)) if body.chat_id else None
    if body.paths is not None:
        requested = set(body.paths)
        if scope is not None and not requested <= scope:
            raise HTTPException(status_code=403, detail="Analysis paths must belong to this chat")
        scope = requested
    if scope is None and not body.plan.folder:
        raise HTTPException(status_code=400, detail="Choose files, a chat, or a folder to analyze")
    with interactive_session():
        try:
            return analyze(body.plan, allowed_paths=scope)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    migration = store.ensure_chats_migrated()
    # COUNT(*) — never materialize the full library (can be hundreds of thousands).
    try:
        with store.connect() as conn:
            indexed_n = int(
                conn.execute(
                    "SELECT COUNT(*) FROM files WHERE COALESCE(status,'active') != 'missing'"
                ).fetchone()[0]
            )
    except Exception:
        indexed_n = len(store.list_files())
    prefs = public_settings()
    try:
        from local_rag.ops.hardware import detect_resources

        hardware = detect_resources()
    except Exception:
        hardware = None
    return {
        "name": "Shelf",
        "indexed_files": indexed_n,
        "ready": indexed_n > 0,
        "gemini_configured": gemini_configured(),
        "gemini_model": prefs.get("gemini_model") or default_model(),
        "embedding_model": MODEL_ID,
        "kb_entries": len(kb.load_entries()),
        "permissions": load_permissions(),
        "default_chat_id": migration.get("default_chat_id"),
        "settings": prefs,
        "hardware": hardware,
        "versions": {
            "embedding_model": MODEL_ID,
            "extractor_rev": __import__("local_rag.ops.limits", fromlist=["EXTRACTOR_REV"]).EXTRACTOR_REV,
        },
    }


@app.get("/api/settings")
def settings_get():
    return {"ok": True, **public_settings()}


@app.post("/api/settings")
def settings_set(body: SettingsUpdate):
    update: dict = {}
    if body.clear_gemini_key:
        update["gemini_api_key"] = ""
    elif body.gemini_api_key is not None:
        update["gemini_api_key"] = body.gemini_api_key
    if body.gemini_model is not None:
        update["gemini_model"] = body.gemini_model
    if body.answer_mode is not None:
        update["answer_mode"] = body.answer_mode
    if body.ollama_base_url is not None:
        update["ollama_base_url"] = body.ollama_base_url
    if body.ollama_model is not None:
        update["ollama_model"] = body.ollama_model
    if body.onboarding_complete is not None:
        update["onboarding_complete"] = bool(body.onboarding_complete)
    saved = save_settings(update) if update else get_settings()
    # Optional live check when a Gemini key was just set.
    check = None
    if body.gemini_api_key is not None and body.gemini_api_key.strip():
        check = verify_gemini(
            api_key=body.gemini_api_key.strip(),
            model=saved.get("gemini_model") or None,
        )
    return {
        "ok": True,
        **public_settings(),
        "gemini_check": check,
        "ollama": probe_ollama(saved.get("ollama_base_url")),
    }


@app.get("/api/onboarding")
def onboarding_status():
    prefs = get_settings()
    pc = personal_pc_root()
    return {
        "ok": True,
        "complete": bool(prefs.get("onboarding_complete")),
        "pc_root": pc,
        "indexed_files": len(store.list_files()),
    }


@app.post("/api/onboarding/complete")
def onboarding_complete():
    save_settings({"onboarding_complete": True})
    return {"ok": True, "complete": True, **public_settings()}


@app.post("/api/onboarding/index-pc")
def onboarding_index_pc():
    """First-run: create a 'My computer' chat and index the user's home folder."""
    pc = personal_pc_root()
    folder = pc["path"]
    chat = store.create_chat(title="My computer")
    chat_id = chat["id"]

    # Reuse the normal index job with this chat attached.
    body = IndexRequest(path=folder, max_files=None, chat_id=chat_id, purge_missing=False)
    result = start_index(body)
    return {
        "ok": True,
        "chat_id": chat_id,
        "path": folder,
        "job": result,
    }


@app.get("/api/ollama/status")
def ollama_status():
    prefs = get_settings()
    probe = probe_ollama(prefs.get("ollama_base_url") or OLLAMA_DEFAULT_URL)
    return {**probe, "ai": get_ai_status()}


@app.get("/api/ai/status")
def ai_status():
    setup = get_setup_status()
    ai = get_ai_status()
    return {
        "ok": True,
        **ai,
        **public_settings(),
        "setup": setup,
        "bundled_model": bool(bundled_model_dir()),
    }


@app.post("/api/ai/setup")
def ai_setup():
    """Install bundled local AI (preferred) or start Ollama + pull as fallback."""
    prefs = get_settings()
    if bundled_model_dir():
        # Offline path: copy/register weights shipped inside the zip/exe.
        ensure_bundled_model_async(pull_if_missing=False)
    else:
        ensure_runtime_async(
            model=prefs.get("ollama_model") or OLLAMA_DEFAULT_MODEL,
            base_url=prefs.get("ollama_base_url") or OLLAMA_DEFAULT_URL,
            pull_if_missing=True,
        )
    return {"ok": True, **get_ai_status(), "setup": get_setup_status()}


@app.get("/api/chats")
def chats_list():
    store.ensure_chats_migrated()
    return {"chats": store.list_chats()}


@app.post("/api/chats")
def chats_create(body: ChatCreate | None = None):
    store.ensure_chats_migrated()
    title = body.title if body else None
    chat = store.create_chat(title=title)
    return {"ok": True, "chat": chat}


@app.patch("/api/chats/{chat_id}")
def chats_rename(chat_id: str, body: ChatUpdate):
    chat = store.rename_chat(chat_id, body.title)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"ok": True, "chat": chat}


@app.delete("/api/chats/{chat_id}")
def chats_delete(chat_id: str):
    if not store.delete_chat(chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    # Always keep at least one chat.
    if not store.list_chats(limit=1):
        store.create_chat(title="My files")
    return {"ok": True}


@app.get("/api/chats/{chat_id}/messages")
def chats_messages(chat_id: str):
    if not store.get_chat(chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"messages": store.list_chat_messages(chat_id)}


@app.get("/api/chats/{chat_id}/files")
def chats_files(chat_id: str):
    if not store.get_chat(chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    files = store.list_files(chat_id=chat_id)
    return {"files": files, "library": build_library(files)}


@app.post("/api/chats/{chat_id}/detach")
def chats_detach(chat_id: str, body: ChatDetach):
    if not store.get_chat(chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    ok = store.detach_path(chat_id, body.path)
    return {"ok": ok}


@app.get("/api/permissions")
def get_permissions():
    return load_permissions()


@app.post("/api/permissions")
def set_permissions(body: PermissionsUpdate):
    update = {k: v for k, v in body.model_dump().items() if v is not None}
    if "file_modify" in update:
        update["asked_file_modify"] = True
    if "external_llm" in update:
        update["asked_external_llm"] = True
    return {"ok": True, **save_permissions(update)}


@app.post("/api/files/rename")
def rename_files(body: RenameRequest):
    from local_rag.file_actions import RenameOp, apply_renames, clear_pending, get_pending, set_pending

    if not load_permissions().get("file_modify"):
        raise HTTPException(status_code=403, detail="Advanced access is off")
    ops = []
    if body.items:
        for item in body.items:
            path = (item.get("path") or "").strip()
            new_name = (item.get("new_name") or "").strip()
            old_name = (item.get("old_name") or Path(path).name).strip()
            action = (item.get("action") or "rename").strip().lower()
            dest_dir = (item.get("dest_dir") or "").strip()
            if path and (new_name or action in {"move", "mkdir"}):
                ops.append(
                    RenameOp(
                        path=path,
                        old_name=old_name or Path(path).name,
                        new_name=new_name or old_name or Path(path).name,
                        action=action,
                        dest_dir=dest_dir,
                    )
                )
    else:
        ops = get_pending(body.session_id)
    if not ops:
        raise HTTPException(status_code=400, detail="No rename plan to apply")
    if not body.confirm:
        from local_rag.operation_history import preview_conflicts
        conflicts = preview_conflicts(ops)
        if conflicts:
            clear_pending(body.session_id)
            return {'ok': False, 'needs_confirm': False, 'rename_plan': [op.to_dict() for op in ops], 'conflicts': conflicts}
        set_pending(body.session_id, ops)
        return {"ok": True, "needs_confirm": True, "rename_plan": [op.to_dict() for op in ops]}
    pending = get_pending(body.session_id)
    if not pending or ops != pending:
        raise HTTPException(status_code=409, detail="Preview these exact changes before confirming")
    # Revalidate both ends after confirmation, including resolved symlinks.
    for op in pending:
        _authorized_local_path(op.path)
        if op.action in {"move", "copy"}:
            _authorized_local_path(op.dest_dir)
        elif op.action == "mkdir":
            _authorized_local_path(op.dest_dir or str(Path(op.path) / op.new_name))
    result = apply_renames(ops)
    clear_pending(body.session_id)
    return {"ok": result.get("ok", False), **result}


class UndoRequest(BaseModel):
    operation_id: str
    confirm: bool = False


class CancelFilePlan(BaseModel):
    session_id: str | None = None


@app.post("/api/files/cancel")
def cancel_file_plan(body: CancelFilePlan):
    from local_rag.file_actions import clear_pending
    clear_pending(body.session_id)
    return {"ok": True}


@app.get("/api/files/history")
def file_operation_history():
    from local_rag.operation_history import history
    return {"operations": history()}


@app.post("/api/files/undo")
def undo_file_operation(body: UndoRequest):
    if not load_permissions().get('file_modify'):
        raise HTTPException(status_code=403, detail="Advanced access is off")
    from local_rag.operation_history import undo
    try:
        return undo(body.operation_id, confirm=body.confirm)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/files/recover")
def recover_file_operations():
    if not load_permissions().get('file_modify'):
        raise HTTPException(status_code=403, detail="Advanced access is off")
    from local_rag.operation_history import recover
    return {"operations": recover()}


@app.get("/api/gemini/status")
def gemini_status():
    return verify_gemini()


@app.post("/api/gemini/check")
def gemini_check(body: SettingsUpdate | None = None):
    key = None
    model = None
    if body:
        key = body.gemini_api_key
        model = body.gemini_model
    return verify_gemini(api_key=key, model=model)


@app.get("/api/documents")
def documents():
    return {"files": store.list_files()}


@app.get("/api/library")
def library(chat_id: str | None = None):
    if chat_id:
        return build_library(store.list_files(chat_id=chat_id))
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
    chat_id: str | None = None,
):
    scoped = store.list_files(chat_id=chat_id) if chat_id else None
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
            files=scoped,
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


def _authorized_local_path(path: str) -> Path:
    from local_rag.path_access import authorized_local_path

    return authorized_local_path(path)


def _resolve_source_path(source_id, fallback_path=None):
    from local_rag.provenance_ids import legacy_source_id
    with store.connect() as conn:
        row=conn.execute("SELECT path,name FROM files WHERE source_uid=? AND COALESCE(status,'active')!='missing'",(source_id,)).fetchone()
        if row is None and fallback_path and source_id==legacy_source_id(fallback_path):
            row=conn.execute("SELECT path,name FROM files WHERE path=? AND source_uid IS NULL AND COALESCE(status,'active')!='missing'",(fallback_path,)).fetchone()
    if row is None:raise HTTPException(status_code=404,detail='The supporting source is no longer indexed')
    target=_authorized_local_path(row['path'])
    if not target.is_file():raise HTTPException(status_code=404,detail='The supporting source is unavailable')
    return target


@app.get('/api/source')
def resolve_source(source_id:str,path:str|None=None):
    target=_resolve_source_path(source_id,path)
    return {'path':str(target),'name':target.name,'source_id':source_id}


@app.get("/api/file")
def open_file(path: str | None = None, source_id: str | None = None):
    """Serve an indexed/authorized local file for preview (no arbitrary paths)."""
    if not path and not source_id:raise HTTPException(status_code=400,detail='Choose a file or source')
    target=_resolve_source_path(source_id,path) if source_id else _authorized_local_path(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target, filename=target.name)


@app.get("/api/reveal")
def reveal_folder(path: str):
    """Return the containing folder so the UI can jump there."""
    target = _authorized_local_path(path)
    folder = target.parent if target.is_file() else target
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Folder not found")
    return {"folder": str(folder), "file": str(target) if target.is_file() else None}


@app.post("/api/relations/rebuild")
def rebuild_relations(max_files: int = 400):
    from local_rag import relations

    found = relations.discover_relations(max_files=max_files)
    return {"relations": len(found), "stored": store.relation_count()}


@app.get("/api/trips")
def list_trip_groups(chat_id: str | None = None):
    """Virtual trip/event buckets (country+year) — does not move files."""
    from local_rag import relations

    files = store.list_files()
    if chat_id:
        allowed = set(store.list_chat_paths(chat_id))
        files = [f for f in files if f.get("path") in allowed]
    groups = relations.group_summary(files)
    return {
        "groups": [
            {"label": label, "count": len(paths), "paths": paths[:50]}
            for label, paths in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
    }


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
        _job["log"].append("Stopping… finishing files already in progress.")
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


class WatchRequest(BaseModel):
    roots: list[str] = Field(default_factory=list)


@app.get("/api/watch")
def watch_status():
    from local_rag.indexing import watched_roots, watchdog_available

    return {"available": watchdog_available(), "watching": watched_roots()}


@app.post("/api/watch/start")
def watch_start(body: WatchRequest):
    from local_rag.indexing import start_watching

    roots_list = [r.strip() for r in body.roots if r and r.strip()]
    if not roots_list:
        cfg = load_crawl_config()
        roots_list = list(cfg.authorized_roots or [])
    if not roots_list:
        raise HTTPException(status_code=400, detail="No folders to watch")
    return start_watching(roots_list, on_event=_log)


@app.post("/api/watch/stop")
def watch_stop(body: WatchRequest | None = None):
    from local_rag.indexing import stop_watching

    root = None
    if body and body.roots:
        root = body.roots[0]
    stop_watching(root)
    return {"ok": True}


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
        durable_id = {"id": None}
        store_mod = store
        try:
            chat_id = (body.chat_id or "").strip() or None
            if chat_id and not store_mod.get_chat(chat_id):
                raise ValueError("Chat not found — open or create a chat first")

            def persist_progress(counters: dict) -> None:
                _set_progress(counters)
                jid = durable_id["id"]
                if jid is not None:
                    try:
                        with _job_lock:
                            log_tail = list(_job.get("log") or [])[-40:]
                        ck = {
                            "phase": "processing",
                            "updated_at": __import__("time").time(),
                        }
                        if counters.get("last_path"):
                            ck["last_path"] = counters["last_path"]
                        store_mod.update_job(
                            jid,
                            progress=dict(counters),
                            checkpoint=ck,
                            log_tail=log_tail,
                        )
                    except Exception:
                        pass

            if paths:
                job_id = store_mod.enqueue_job(
                    "index_paths",
                    {"paths": paths, "chat_id": chat_id},
                )
                durable_id["id"] = job_id
                store_mod.update_job(job_id, state="running", bump_attempts=True)
                _log("Starting to add your files…")
                stats = index_paths(
                    paths,
                    on_event=_log,
                    should_cancel=_should_cancel_job,
                    on_progress=persist_progress,
                )
                if chat_id and not _should_cancel_job():
                    attached = store_mod.attach_paths(chat_id, [str(p) for p in paths])
                    _log(f"Attached {attached} file(s) to this chat")
                    stats = {**(stats or {}), "attached": attached, "chat_id": chat_id}
                with _job_lock:
                    log_tail = list(_job.get("log") or [])[-40:]
                store_mod.update_job(
                    job_id,
                    state="cancelled" if _should_cancel_job() else "done",
                    progress=dict((_job.get("progress") or {})),
                    checkpoint={"phase": "finished", "stats": stats},
                    log_tail=log_tail,
                )
            else:
                # None / 0 = unlimited discovery; process in pipeline batches.
                limit = body.max_files
                if limit is not None and int(limit) <= 0:
                    limit = None
                resume_after = (body.resume_after or "").strip() or None
                job_id = store_mod.enqueue_job(
                    "index_folder",
                    {
                        "root": folder,
                        "max_files": limit,
                        "purge_missing": body.purge_missing,
                        "chat_id": chat_id,
                        "resume_after": resume_after,
                    },
                )
                durable_id["id"] = job_id
                store_mod.update_job(job_id, state="running", bump_attempts=True)
                _log("Starting to add your files…")
                if body.purge_missing:
                    from local_rag.indexing import sync_roots

                    stats = sync_roots(
                        [folder],
                        max_files=limit,
                        on_event=_log,
                        should_cancel=_should_cancel_job,
                        hard_delete=False,
                    )
                else:
                    stats = index_folder(
                        folder,
                        max_files=limit,
                        on_event=_log,
                        purge_missing=False,
                        should_cancel=_should_cancel_job,
                        on_progress=persist_progress,
                        resume_after=resume_after,
                    )
                if chat_id and not _should_cancel_job():
                    # Attach every discovered path under this folder that exists in the index.
                    prefix = str(Path(folder).expanduser().resolve())
                    to_attach = [
                        row["path"]
                        for row in store_mod.list_files()
                        if row["path"] == prefix or row["path"].startswith(prefix + "/")
                    ]
                    attached = store_mod.attach_paths(chat_id, to_attach)
                    _log(f"Attached {attached} file(s) from this folder to the chat")
                    stats = {**(stats or {}), "attached": attached, "chat_id": chat_id}
                if body.watch and folder:
                    from local_rag.indexing import start_watching

                    watch_stats = start_watching([folder], on_event=_log)
                    stats = {**(stats or {}), "watch": watch_stats}
                with _job_lock:
                    log_tail = list(_job.get("log") or [])[-40:]
                finish_ck = {
                    "phase": "finished",
                    "stats": stats,
                }
                if stats and stats.get("last_path"):
                    finish_ck["last_path"] = stats["last_path"]
                if stats and stats.get("truncated"):
                    finish_ck["phase"] = "truncated"
                    finish_ck["resume_after"] = stats.get("last_path")
                store_mod.update_job(
                    job_id,
                    state="cancelled" if _should_cancel_job() else "done",
                    progress=dict((_job.get("progress") or {})),
                    checkpoint=finish_ck,
                    log_tail=log_tail,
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
            jid = durable_id.get("id")
            if jid is not None:
                try:
                    store.update_job(jid, state="error", error=str(exc))
                except Exception:
                    pass

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


def _apply_source_filters(hits: list[dict], body: QueryRequest) -> list[dict]:
    out = []
    for hit in hits:
        path = hit.get("path") or ""
        if body.folder:
            try:
                if not path or not Path(path).expanduser().resolve().is_relative_to(Path(body.folder).expanduser().resolve()):continue
            except OSError:continue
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


def _investigation_scope(body,chat_id):
    """Apply UI/chat restrictions in SQLite before loading source metadata."""
    paths=set(store.list_chat_paths(chat_id)) if chat_id else None
    clauses=[];params=[]
    if paths is not None:
        clauses.append('path IN (SELECT value FROM json_each(?))');params.append(json.dumps(sorted(paths)))
    for field,value in [('kind',body.kind if body.kind!='any' else None),('category',body.category),
                        ('country',body.country),('city',body.city)]:
        if value:clauses.append(f'{field} = ? COLLATE NOCASE');params.append(value)
    if body.folder:
        folder=str(Path(body.folder).expanduser().resolve()).rstrip('/')
        clauses.append('(path=? OR substr(path,1,?)=?)');params.extend([folder,len(folder)+1,folder+'/'])
    for field,op,value in [('size','>=',body.size_min),('size','<=',body.size_max),
                          ('captured_at','>=',body.date_from),('captured_at','<=',body.date_to+'T23:59:59.999999' if body.date_to else None)]:
        if value is not None:clauses.append(f'{field} {op} ?');params.append(value)
    if body.year:clauses.append('captured_at LIKE ?');params.append(body.year+'%')
    if not clauses:return None
    with store.connect() as conn:
        return {row['path'] for row in conn.execute('SELECT path FROM files WHERE '+' AND '.join(clauses),params)}


def _should_polish_with_llm(result: dict, question: str) -> bool:
    """Use Ollama/Gemini for content questions — not filename/metadata/count/calc."""
    q = result.get("resolved_question") or question or ""
    plan = classify_question(q)
    if plan.is_retrieval_only and not plan.needs_llm:
        return False
    if not needs_multimodal(q, result) and not plan.needs_llm:
        return False
    intent = (result.get("intent") or "").strip()
    stages = result.get("stages") or {}
    skip_intents = {
        "greeting",
        "chat_overview",
        "file_metadata",
        "file_rename",
        "file_action_guided",
        "needs_file_access",
        "file_count",
        "library_stats",
        "calculation",
    }
    if intent in skip_intents and not plan.needs_content:
        return False
    if stages.get("chat_overview") or stages.get("file_metadata") or stages.get("greeting"):
        # Still allow polish when the ask is clearly content/extraction despite stage.
        if not plan.needs_content:
            return False
    if stages.get("photo_heavy_fallback") or stages.get("content_to_overview"):
        if not plan.needs_content:
            return False
    if stages.get("needs_llm") or stages.get("needs_content") or stages.get("file_content"):
        return True
    if plan.needs_llm or wants_content_inspection(q, result):
        return True
    if intent in {
        "file_content",
        "information_extraction",
        "language_identification",
        "summarization",
        "visual_understanding",
        "reasoning",
        "attribute_identification",
        "comparison",
    }:
        return True
    from local_rag.retrieval.verified import _wants_file_content

    if _wants_file_content(q):
        return True
    if re.search(
        r"\b(summarize|summary|summarise|key points?|main topics?|explain (this|the) (doc|document|note|file|pdf))\b",
        (q or "").lower(),
    ):
        return True
    if re.search(
        r"\b(what does|what is this|describe|interpret|translate|in amharic|በአማርኛ|"
        r"passport number|what language)\b",
        (q or "").lower(),
    ):
        return True
    # Incomplete extractive answer for a content ask → keep polishing.
    if plan.needs_content and not answer_addresses_question(q, result.get("answer") or ""):
        return True
    return False


@app.post("/api/query")
@profile_request
def query(body: QueryRequest):
    from local_rag.ops.interactive import interactive_session

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Type something to search")
    kind = None if not body.kind or body.kind == "any" else body.kind
    chat_id = (body.chat_id or body.session_id or "").strip() or None
    if chat_id and not store.get_chat(chat_id):
        # Auto-create missing chat id from client so sessions stay durable.
        store.create_chat(title="New chat", chat_id=chat_id)
    if chat_id:
        store.append_chat_message(chat_id, "user", question)
    from local_rag.collection_analysis import try_question
    query_scope=_investigation_scope(body,chat_id)
    previous_plan = None
    if chat_id:
        with store.connect() as conn:
            previous = conn.execute("SELECT meta_json FROM chat_messages WHERE chat_id=? AND role='assistant' ORDER BY id DESC LIMIT 1", (chat_id,)).fetchone()
            if previous:
                try:
                    previous_plan = json.loads(previous['meta_json'] or '{}').get('analysis_plan')
                except (ValueError, TypeError):
                    pass

    with interactive_session():
        analysis = try_question(question, allowed_paths=query_scope,
                                folder=body.folder, previous_plan=previous_plan)
    if analysis is not None:
        if analysis.get('needs_clarification') and analysis.get('available_columns') and resolved_answer_mode(body.mode) not in {'local', 'verified', 'gemini', 'ai'}:
            from local_rag.collection_analysis import interpret_analysis
            url, model = resolved_ollama(body.llm_base_url, body.llm_model)
            with interactive_session():
                analysis = interpret_analysis(question, analysis, allowed_paths=query_scope,
                                              base_url=url, model=model)
        if not analysis.get('calculated') and analysis.get('results') and resolved_answer_mode(body.mode) not in {'local', 'verified', 'gemini', 'ai'}:
            from local_rag.collection_analysis import synthesize_evidence
            url, model = resolved_ollama(body.llm_base_url, body.llm_model)
            with interactive_session():
                if not analysis.get('source_analysis_complete'):
                    from local_rag.question_execution import execute_question
                    source_hits=[{'path':item['path'],'name':item['name']} for item in analysis['results']]
                    scoped_paths={item['path'] for item in analysis['results']}
                    investigated=execute_question(question,source_hits,allowed_paths=scoped_paths,base_url=url,model=model)
                    analysis={**analysis,**investigated,'complete':analysis.get('complete',False) and not investigated.get('answer_incomplete',True)}
                else:
                    analysis = synthesize_evidence(analysis, question, base_url=url, model=model)
        payload = {**analysis, "question": question, "intent": "collection_analysis", "mode": "local",
                   "llm_used": bool(analysis.get('llm_used')), "chat_id": chat_id, "session_id": chat_id,
                   "abstained": not bool(analysis.get("results")), "needs_confirm": False}
        if chat_id:
            store.append_chat_message(chat_id, "assistant", analysis["answer"],
                                      meta={"sources": analysis.get("sources", []), "coverage": analysis.get("coverage", {}), 'analysis_plan': analysis.get('plan'),'execution':analysis.get('execution'),'claims':analysis.get('claims',[]),'evidence':analysis.get('evidence',[]),'grounding':analysis.get('grounding')})
        return payload
    # Yield CPU/RAM from indexing workers; unload exclusive vision/OCR models.
    with interactive_session(hold_s=3.0):
        try:
            from local_rag.models.registry import release_all

            release_all()
        except Exception:
            pass
        result = ask_verified(
            question,
            k=max(body.k, 8),
            session_id=chat_id or body.session_id,
            chat_id=chat_id,
            kind=kind,
            country=body.country or None,
            year=body.year or None,
            city=body.city or None,
            allowed_paths=query_scope,
        )
    hits = _apply_source_filters(result.get("sources") or [], body)[: body.k]
    # Indexed factual extraction is independent of generative model mode/status.
    # Inspect all chunks in each selected file so a late section is not omitted.
    direct_answer = None
    direct_grounding = None
    direct_plan = classify_question(result.get('resolved_question') or question)
    file_action_flow=bool(result.get('rename_plan') or result.get('rename_result') or result.get('needs_confirm') or result.get('intent') in {'file_rename','file_action_guided','needs_file_access'})
    if file_action_flow:
        from dataclasses import replace
        direct_plan=replace(direct_plan,intent='file_operation',needs_content=False,needs_llm=False,needs_vision=False,needs_language_id=False)
    from local_rag.question_intent import INTENT_TRANSCRIPTION
    transcribe_image=direct_plan.intent==INTENT_TRANSCRIPTION
    if direct_plan.needs_content and not transcribe_image and not file_action_flow:
        from local_rag.fact_answers import indexed_fact_answer
        direct_grounding=indexed_fact_answer(question,query_scope)
        if direct_grounding:
            direct_answer=direct_grounding['answer']
            result.update(answer=direct_answer,abstained=False)
    if direct_plan.needs_content and hits and not direct_answer:
        from local_rag.content_inspect import _requested_source_hits
        selected_hits=_requested_source_hits(question,hits)
        if not selected_hits:
            result.update(answer='Choose the exact named source first; it was missing or ambiguous in these results.',abstained=True,needs_clarification=True)
        hits=selected_hits
    if direct_plan.needs_content and hits and not direct_answer and not transcribe_image:
        from local_rag.content_inspect import extraction_grounded_answer, language_grounded_answer
        from local_rag.chunking import indexed_body
        complete_hits = []
        with store.connect() as conn:
            for hit in hits:
                path=hit.get('path')
                if not path:continue
                file=conn.execute('SELECT name,kind,warning,mtime_ns,status FROM files WHERE path=?',(path,)).fetchone()
                if file is None or file['status']=='missing':continue
                try:
                    original=Path(path)
                    if original.resolve()!=original or not original.is_file():continue
                    if file['mtime_ns'] is not None and original.stat().st_mtime_ns!=file['mtime_ns']:continue
                except (OSError,RuntimeError):continue
                chunks = conn.execute('SELECT ordinal,text FROM chunks WHERE path=? ORDER BY ordinal', (path,)).fetchall()
                parts=[];segments=[];offset=0
                for chunk in chunks:
                    text=indexed_body(chunk['text'] or '',file['name'],file['kind'],file['warning'] or '')
                    if not text.strip():continue
                    parts.append(text);length=len(text)
                    segments.append({'ordinal':chunk['ordinal'],'start':offset,'end':offset+length});offset+=length+1
                complete_hits.append({**hit,'text':'\n'.join(parts),
                                      'ordinal':None,'text_segments':segments,'text_origin':'joined_indexed_chunks'})
        if direct_plan.needs_language_id:
            direct_grounding = language_grounded_answer(complete_hits)
            direct_answer = direct_grounding.get('answer') if direct_grounding else None
        else:
            direct_grounding = extraction_grounded_answer(question,complete_hits)
            direct_answer = direct_grounding.get('answer') if direct_grounding else None
        if direct_answer:
            result['answer'] = direct_answer
            result['abstained'] = False
    mode = resolved_answer_mode(body.mode)
    gemini_key = resolved_gemini_key(body.gemini_api_key)
    prefs = get_settings()
    ollama_url, ollama_model = resolved_ollama(
        body.llm_base_url or prefs.get("ollama_base_url"),
        body.llm_model or prefs.get("ollama_model"),
    )
    if mode in {"auto", "default", ""}:
        mode = "ollama"
    if mode in {"ollama", "llm"}:
        from local_rag.inference_access import validate_inference_url

        try:
            validate_inference_url(ollama_url)
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
    polish = not file_action_flow and not direct_answer and _should_polish_with_llm(result, question)
    # Content/extraction/language asks always continue past filename lists.
    if not direct_answer and direct_plan.needs_content and hits:
        polish = True
    # Keep AI runtime warm in the background, but don't block overview/metadata on it.
    ai = get_ai_status()
    objective_route=None
    objective_elapsed=0.0
    if (mode in {'ollama','llm'} and not file_action_flow and not direct_answer
            and direct_plan.intent=='file_retrieval' and hits
            and ai.get('reachable') and ai.get('model_ready')):
        from local_rag.question_execution import route_objective
        # Keep an explicit existing filename lookup on its deterministic path.
        exact_lookup=any(re.fullmatch(r'\s*(?:(?:please\s+)?(?:find|open|locate|show(?: me)?|where is)\s+(?:my\s+)?)?["\']?'+re.escape(hit.get('name') or '')+r'["\']?[?!.]?\s*',question,re.I) for hit in hits if hit.get('name'))
        table_scope=all(str(hit.get('name') or '').lower().endswith(('.csv','.tsv','.xlsx','.xlsm')) for hit in hits)
        if not exact_lookup and (len(question.split())>=5 or table_scope):
            route_started=time.monotonic()
            with interactive_session():
                objective_route=route_objective(question,hits,base_url=ollama_url,model=ollama_model)
            objective_elapsed=time.monotonic()-route_started
            if objective_route in {'content','analysis'}:polish=True
    if mode == "ollama" and polish and not transcribe_image and not (ai.get("reachable") and ai.get("model_ready")):
        if ai.get("phase") in {"idle", "needs_install", "error"}:
            if bundled_model_dir():
                ensure_bundled_model_async(pull_if_missing=False)
            else:
                ensure_runtime_async(
                    model=ollama_model,
                    base_url=ollama_url,
                    pull_if_missing=False,
                )
    effective_mode = mode
    if mode in {"ollama", "llm", "gemini", "ai"} and not polish:
        effective_mode = "local"
    payload = {
        "mode": effective_mode,
        "question": question,
        "resolved_question": result.get("resolved_question"),
        "session_id": result.get("session_id"),
        "chat_id": chat_id or result.get("chat_id"),
        "language": result.get("language"),
        "intent": result.get("intent"),
        "confidence": result.get("confidence"),
        "abstained": result.get("abstained") or not hits,
        "needs_access": bool(result.get("needs_access")),
        "needs_clarification": bool(result.get('needs_clarification')),
        "access_kind": result.get("access_kind"),
        "needs_confirm": bool(result.get("needs_confirm")),
        "rename_plan": result.get("rename_plan") or [],
        "rename_result": result.get("rename_result"),
        "stages": result.get("stages"),
        "sources": hits if not result.get("rename_plan") else (result.get("sources") or hits),
        "llm_used": False,
        "llm_skipped": "indexed_content_extraction" if direct_answer else (None if polish else "overview_or_metadata"),
        "answer": result.get("answer"),
        "llm_error": None,
        "claims": result.get('claims') or [],
        "evidence": result.get('evidence') or [],
        "grounding": result.get('grounding'),
        "preview": local_preview(question, hits, result=result),
        "permissions": load_permissions(),
    }
    if objective_route:
        payload['objective_route']=objective_route
        payload['llm_used']=True
    from local_rag.question_execution import MISSING_ANSWER
    from local_rag.extract import IMAGE_EXT
    small_image_scope = bool(query_scope and len(query_scope) <= 8 and
                             any(Path(path).suffix.casefold() in IMAGE_EXT for path in query_scope))
    read_image_locally = transcribe_image or (mode in {'local','verified'} and
                         (small_image_scope or any(hit.get('kind')=='image' for hit in hits)))
    if (direct_plan.needs_content and read_image_locally
            and not direct_answer and not payload['needs_access'] and not payload['needs_clarification']):
        from local_rag.question_execution import execute_question
        with interactive_session():
            payload.update(execute_question(result.get('resolved_question') or question,hits,
                allowed_paths=query_scope,base_url=ollama_url,model=ollama_model,seconds=35,allow_model=False))
        payload.update(mode='local',intent=direct_plan.intent)

    # Content / extraction asks: inspect file contents even if retrieval already
    # returned a filename list (that list is evidence, not the final answer).
    q_plan = direct_plan
    if (
        (polish or q_plan.needs_content)
        and not direct_answer
        and not transcribe_image
        and mode not in {"local", "verified"}
        and not payload.get('needs_access')
        and not payload.get('needs_clarification')
    ):
        if mode in {"ollama", "llm"}:
            from local_rag.question_execution import execute_question
            scope=query_scope
            with interactive_session():
                investigated=execute_question(result.get('resolved_question') or question,hits,
                    allowed_paths=scope,base_url=ollama_url,model=ollama_model,seconds=max(.1,90-objective_elapsed),max_calls=4 if objective_route else 5)
            payload.update(investigated)
            if objective_route:payload['llm_used']=True
            if investigated.get('calculated'):payload['intent']='collection_analysis'
            payload.update(llm_provider='ollama' if investigated.get('llm_used') else None,
                           llm_model=ollama_model,mode='ollama' if investigated.get('llm_used') else 'local')
        elif mode in {"gemini", "ai"}:
            perms = load_permissions()
            if not perms.get("external_llm"):
                payload["llm_error"] = (
                    "Cloud AI is off until you allow sending selected file evidence "
                    "outside this computer (Settings → external AI consent)."
                )
                payload["needs_access"] = True
                payload["access_kind"] = "external_llm"
            elif gemini_key:
                try:
                    payload["answer"] = call_gemini(
                        question,
                        hits,
                        api_key=gemini_key,
                        model=body.gemini_model or prefs.get("gemini_model") or default_model(),
                    )
                    payload["llm_used"] = True
                    payload["llm_provider"] = "gemini"
                except Exception as exc:
                    payload["llm_error"] = str(exc)
        elif mode not in {"local", "verified", "gemini", "ai", "ollama", "llm"}:
            raise HTTPException(status_code=400, detail=f"Unknown mode: {body.mode}")

    if direct_grounding:
        payload.update(direct_grounding)
        payload['intent']=direct_plan.intent
    if q_plan.needs_content and payload.get('abstained'):
        payload.update(claims=[],evidence=[],sources=[],grounding={'valid':True,'mode':'insufficient_evidence','inferred':False})
    if q_plan.needs_content and not payload.get('grounding') and not payload.get('needs_access'):
        payload.update(answer=MISSING_ANSWER,
                       claims=[],evidence=[],sources=[],abstained=True,answer_incomplete=True,llm_used=False,
                       failure={'reason':'interpretation_unavailable'},
                       grounding={'valid':True,'mode':'interpretation_unavailable','inferred':False})

    # Keep chat answers short and organized (fact first, clean Source line).
    try:
        from local_rag.answer_format import organize_answer

        if not payload.get('grounding'):
            payload["answer"] = organize_answer(
                payload.get("answer") or "",question=question,sources=payload.get("sources") or hits)

    except Exception:
        pass

    coverage = _indexing_coverage()
    payload["indexing"] = coverage
    note = coverage.get("note")
    if note and not q_plan.needs_content:
        answer = (payload.get("answer") or "").strip()
        # Never claim absence when the library is still being processed.
        if payload.get("abstained") or not hits:
            lowered = answer.lower()
            if any(
                phrase in lowered
                for phrase in (
                    "couldn't find",
                    "could not find",
                    "didn't find",
                    "no matching",
                    "nothing matching",
                    "no files",
                )
            ):
                answer = (
                    "I don't see a clear match in the files already searchable. "
                    + note
                    + " Try again in a moment, or name a file you remember."
                )
            elif answer:
                answer = f"{answer}\n\n{note}"
            else:
                answer = note
        elif coverage.get("pending", 0) > 5:
            answer = f"{answer}\n\n{note}" if answer else note
        payload["answer"] = answer

    if not file_action_flow and not payload.get('abstained') and payload.get('claims') and any(source.get('path') for source in payload.get('sources',[])):
        from local_rag import conversation
        conversation.remember(conversation.get_or_create(chat_id or body.session_id or payload.get('session_id')),
            intent=payload.get('intent'),category=None,entry_id=None,language=payload.get('language'),
            question=question,answer_preview=payload.get('answer') or '',sources=payload['sources'])
    if chat_id:
        store.append_chat_message(
            chat_id,
            "assistant",
            payload.get("answer") or "",
            meta={
                "sources": payload.get('sources') or [],
                "claims": payload.get('claims') or [],
                "evidence": payload.get('evidence') or [],
                "grounding": payload.get('grounding'),
                "intent": payload.get("intent"),
                "llm_used": bool(payload.get("llm_used")),
                "needs_access": bool(result.get("needs_access")),
                "access_kind": result.get("access_kind"),
                "needs_confirm": bool(result.get("needs_confirm")),
                "rename_plan": result.get("rename_plan") or [],
                "indexing": coverage,
                "execution": payload.get("execution"),
                "analysis_plan": payload.get("plan"),
                "failure": payload.get("failure"),
            },
        )
    return payload
