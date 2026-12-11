"""Allowlisted tools the local multimodal model may call.

All tools are read-only against the Shelf index / filesystem metadata.
No original-file mutation. Results are truncated and sanitized.
"""

from __future__ import annotations

import ast
import json
from contextvars import ContextVar
from decimal import Decimal, Inexact, localcontext
import operator
import re
from pathlib import Path
from typing import Any, Callable

from local_rag.answer import sanitize_untrusted_text

_allowed_paths: ContextVar[frozenset[str] | None] = ContextVar("tool_allowed_paths", default=None)
_question_context: ContextVar[str] = ContextVar('tool_question_context', default='')


def _scope_sql() -> tuple[str, tuple]:
    paths = _allowed_paths.get()
    if paths is None:
        return "1=1", ()
    # One bound value avoids SQLite parameter limits for large chat collections.
    return "path IN (SELECT value FROM json_each(?))", (json.dumps(sorted(paths)),)


def scoped_tool_executor(paths: set[str] | None, *, question: str = ''):
    """Bind server-selected scope; model arguments cannot widen it."""
    scope = frozenset(paths) if paths is not None else None

    def run(name: str, args: dict) -> str:
        token = _allowed_paths.set(scope)
        question_token = _question_context.set(question)
        try:
            return execute_tool(name, args)
        finally:
            _allowed_paths.reset(token)
            _question_context.reset(question_token)

    return run


# OpenAI/Ollama-style tool schemas exposed to the model.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "file_search",
            "description": "Search indexed files by keywords (FTS + filename). Use for finding documents or photos by name/content terms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords"},
                    "kind": {
                        "type": "string",
                        "description": "Optional filter: document, image, video, audio, other",
                    },
                    "limit": {"type": "integer", "description": "Max results (1-12)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "metadata_filter",
            "description": "Filter indexed files by country, city, year, or kind using stored metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "city": {"type": "string"},
                    "year": {"type": "string"},
                    "kind": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_retrieve",
            "description": "Fetch text snippets from an indexed document by path or filename.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path or filename"},
                    "query": {"type": "string", "description": "Optional focus terms"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "image_inspect",
            "description": "Return stored image metadata, OCR text, and captions already indexed for a photo. Does not run heavy vision models.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a simple arithmetic expression (+ - * / // % ** and parentheses).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        },
    },
]


def _clip(text: str, limit: int = 2500) -> str:
    return sanitize_untrusted_text(text or "", limit=limit)


def tool_file_search(args: dict) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        return "error: query required"
    kind = (args.get("kind") or "").strip() or None
    limit = max(1, min(int(args.get("limit") or 8), 12))
    try:
        from local_rag.retrieval.verified import retrieve_verified

        result = retrieve_verified(query, k=limit, kind=kind, allowed_paths=_allowed_paths.get())
        sources = result.get("sources") or []
        if not sources:
            return "No matching files."
        lines = []
        for i, s in enumerate(sources[:limit], 1):
            name = s.get("name") or (Path(s["path"]).name if s.get("path") else "?")
            lines.append(
                f"{i}. {name} | {s.get('kind') or s.get('source_type') or '—'} | "
                f"{(s.get('path') or '')[:120]}\n{(s.get('text') or '')[:240]}"
            )
        return _clip("\n".join(lines))
    except Exception as exc:  # noqa: BLE001
        return f"search error: {exc}"


def tool_metadata_filter(args: dict) -> str:
    from local_rag.store import sqlite_store as store

    country = (args.get("country") or "").strip() or None
    city = (args.get("city") or "").strip() or None
    year = (args.get("year") or "").strip() or None
    kind = (args.get("kind") or "").strip() or None
    limit = max(1, min(int(args.get("limit") or 10), 20))
    try:
        conn = store.connect()
        scope_sql, scope_params = _scope_sql()
        clauses = [scope_sql]
        params: list[Any] = list(scope_params)
        if country:
            clauses.append("lower(country)=lower(?)")
            params.append(country)
        if city:
            clauses.append("lower(city)=lower(?)")
            params.append(city)
        if year:
            clauses.append("captured_at LIKE ?")
            params.append(f"{year}%")
        if kind:
            clauses.append("kind=?")
            params.append(kind)
        sql = (
            f"SELECT path, name, kind, country, city, captured_at FROM files "
            f"WHERE {' AND '.join(clauses)} LIMIT ?"
        )
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
    except Exception as exc:  # noqa: BLE001
        return f"metadata error: {exc}"
    if not rows:
        return "No files matched those metadata filters."
    lines = []
    for i, row in enumerate(rows, 1):
        lines.append(
            f"{i}. {row['name']} | {row['kind']} | "
            f"{row['city'] or '—'}, {row['country'] or '—'} | {row['captured_at'] or '—'}"
        )
    return _clip("\n".join(lines))


def tool_document_retrieve(args: dict) -> str:
    from local_rag.store import sqlite_store as store

    path = str(args.get("path") or "").strip()
    query = str(args.get("query") or "").strip()
    limit = max(1, min(int(args.get("limit") or 5), 10))
    if not path:
        return "error: path required"
    try:
        conn = store.connect()
        scope_sql, scope_params = _scope_sql()
        # Resolve only within the server-selected scope, before LIMIT.
        row = conn.execute(
            f"SELECT path, name, kind FROM files WHERE (path=? OR name=?) AND {scope_sql} LIMIT 1",
            (path, path, *scope_params),
        ).fetchone()
        if not row:
            row = conn.execute(
                f"SELECT path, name, kind FROM files WHERE name LIKE ? AND {scope_sql} LIMIT 1",
                (f"%{Path(path).name}%", *scope_params),
            ).fetchone()
        if not row:
            return f"No indexed file matching {path!r}."
        fpath = row["path"]
        if query:
            chunks = conn.execute(
                "SELECT text FROM chunks WHERE path=? AND text LIKE ? LIMIT ?",
                (fpath, f"%{query}%", limit),
            ).fetchall()
        else:
            chunks = conn.execute(
                "SELECT text FROM chunks WHERE path=? ORDER BY rowid LIMIT ?",
                (fpath, limit),
            ).fetchall()
        if not chunks:
            return f"File {row['name']} is indexed but has no text chunks yet."
        parts = [f"Document: {row['name']} ({row['kind']})\nPath: {fpath}"]
        for i, c in enumerate(chunks, 1):
            parts.append(f"[{i}] {(c['text'] or '')[:800]}")
        return _clip("\n\n".join(parts), limit=5000)
    except Exception as exc:  # noqa: BLE001
        return f"document error: {exc}"


def tool_image_inspect(args: dict) -> str:
    from local_rag.store import sqlite_store as store

    path = str(args.get("path") or "").strip()
    if not path:
        return "error: path required"
    try:
        conn = store.connect()
        scope_sql, scope_params = _scope_sql()
        row = conn.execute(
            "SELECT path, name, kind, country, city, captured_at, preview, enrichment_json AS meta_json "
            f"FROM files WHERE (path=? OR name=?) AND {scope_sql} LIMIT 1",
            (path, path, *scope_params),
        ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT path, name, kind, country, city, captured_at, preview, enrichment_json AS meta_json "
                f"FROM files WHERE name LIKE ? AND {scope_sql} LIMIT 1",
                (f"%{Path(path).name}%", *scope_params),
            ).fetchone()
        if not row:
            return f"No indexed image matching {path!r}."
        chunks = conn.execute(
            "SELECT text FROM chunks WHERE path=? ORDER BY rowid LIMIT 4",
            (row["path"],),
        ).fetchall()
        text = "\n".join((c["text"] or "")[:400] for c in chunks)
        meta = row["meta_json"] or ""
        if len(meta) > 600:
            meta = meta[:600] + "…"
        return _clip(
            f"Image: {row['name']}\n"
            f"Place: {row['city'] or '—'}, {row['country'] or '—'}\n"
            f"When: {row['captured_at'] or '—'}\n"
            f"Preview: {(row['preview'] or '')[:300]}\n"
            f"Indexed text/OCR/caption:\n{text or '(none yet)'}\n"
            f"Meta: {meta}"
        )
    except Exception as exc:  # noqa: BLE001
        return f"image inspect error: {exc}"


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_ast(node: ast.AST, source: str = "") -> Decimal:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, source)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Decimal(ast.get_source_segment(source, node) or str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left, right = _eval_ast(node.left, source), _eval_ast(node.right, source)
        if isinstance(node.op, ast.Pow) and (right != right.to_integral_value() or abs(right) > 100):
            raise ValueError("power requires an integer exponent between -100 and 100")
        value = _ALLOWED_BINOPS[type(node.op)](left, right)
        if not value.is_finite() or abs(value.adjusted()) > 1000:
            raise ValueError("result exceeds calculator limits")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_eval_ast(node.operand, source))
    raise ValueError("unsupported expression")


def tool_calculate(args: dict) -> str:
    expr = str(args.get("expression") or "").strip()
    if not expr or len(expr) > 120:
        return "error: invalid expression"
    if not re.fullmatch(r"[0-9\.\+\-\*/\(\)\s%]+", expr.replace("**", "")):
        # Allow ** separately
        cleaned = expr.replace("**", "")
        if not re.fullmatch(r"[0-9\.\+\-\*/\(\)\s%]+", cleaned):
            return "error: only basic arithmetic allowed"
    try:
        tree = ast.parse(expr, mode="eval")
        with localcontext() as context:
            context.prec = 512
            context.Emax = 1000
            context.Emin = -1000
            value = _eval_ast(tree, expr)
            rounded = context.flags[Inexact]
            text = format(value, "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return (text or "0") + (" (rounded to 512 significant digits)" if rounded else "")
    except Exception as exc:  # noqa: BLE001
        return f"calc error: {exc}"


_DISPATCH: dict[str, Callable[[dict], str]] = {
    "file_search": tool_file_search,
    "metadata_filter": tool_metadata_filter,
    "document_retrieve": tool_document_retrieve,
    "image_inspect": tool_image_inspect,
    "calculate": tool_calculate,
}


def tool_collection_analysis(args: dict) -> str:
    from local_rag.collection_analysis import AnalysisPlan, analyze

    if _allowed_paths.get() is None:
        return "Choose a chat collection before using collection analysis."
    try:
        from local_rag.collection_analysis import normalized
        arguments = dict(args)
        keys = arguments.get('record_keys') or []
        question = normalized(_question_context.get())
        if keys and (not re.search(r'\b(deduplicate|duplicates?|unique|distinct)\b',question) or not all(normalized(key) in question for key in keys)):
            arguments['record_keys'] = []
        result = analyze(AnalysisPlan.model_validate(arguments), allowed_paths=_allowed_paths.get())
        compact = {'coverage': result['coverage'], 'complete': result['complete'], 'results': result['results'],
                   'answer': result['answer'], 'calculated': result['calculated']}
        encoded = json.dumps(compact, ensure_ascii=False)
        if len(encoded) > 3500:
            return json.dumps({'coverage': result['coverage'], 'complete': result['complete'],
                               'explanation_available': False, 'answer': 'The full result exceeds the verified explanation context. Do not infer conclusions from an omitted subset; ask for a narrower grouping.'})
        return encoded
    except (ValueError, TypeError) as exc:
        return f"analysis error: {exc}"


_DISPATCH['collection_analysis'] = tool_collection_analysis
from local_rag.collection_analysis import AnalysisPlan
TOOL_SCHEMAS.append({'type': 'function', 'function': {
    'name': 'collection_analysis',
    'description': 'Analyze every file in the attached collection. Exact table statistics/frequencies or attributed document comparisons. No top-k collection cap. Choose actual column names; set record_keys only for real unique keys.',
    'parameters': AnalysisPlan.model_json_schema(),
}})


def execute_tool(name: str, args: dict | None = None) -> str:
    """Run one allowlisted tool; unknown names are rejected."""
    fn = _DISPATCH.get((name or "").strip())
    if not fn:
        return f"error: unknown tool {name!r}"
    return fn(args or {})


def tool_executor(name: str, args: dict) -> str:
    """Callable matching ``local_ai.call_local_ai(..., tool_executor=...)``."""
    return execute_tool(name, args)
