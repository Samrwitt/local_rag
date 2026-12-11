"""Scoped read-only tools for bounded question investigation.

Models receive source aliases, never choose filesystem paths or executable code.
Coverage describes inspected text, not certainty that an original was fully understood.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from fastapi import HTTPException
from local_rag import store
from local_rag.chunking import indexed_body
from local_rag.grounding import evidence_item
from local_rag.path_access import authorized_local_path
from local_rag.performance import timed


_BLOCK_LINE = re.compile(r'^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|```|~~~)')
_SENTENCE_BREAK = re.compile(r'[.!?።]["”’)]*\s+(?=[A-Z\u1200-\u137f]|$)')


def _passage_blocks(text, *, prose):
    """Keep a text paragraph together across line wraps and retain row boundaries."""
    start = None
    offset = 0
    for line in text.splitlines(keepends=True):
        separate = not prose or not line.strip() or bool(_BLOCK_LINE.match(line))
        if separate:
            if start is not None:
                yield start, text[start:offset]
                start = None
            if line.strip():
                yield offset, line
        elif start is None:
            start = offset
        offset += len(line)
    if start is not None:
        yield start, text[start:offset]


def _passage_spans(block):
    if len(block) <= 280 or _BLOCK_LINE.match(block):
        yield 0, len(block)
        return
    start = 0
    for boundary in _SENTENCE_BREAK.finditer(block):
        yield start, boundary.end()
        start = boundary.end()
    if start < len(block):
        yield start, len(block)


def _table_notes(block):
    """Expose full narrative table cells with their row topic as context."""
    if not block.strip().startswith('|') or not block.strip().endswith('|') or '\\|' in block:
        return
    cells = list(re.finditer(r'(?<=\|)[^|]+(?=\|)', block))
    if len(cells) < 2:
        return
    topic = cells[0][0].strip()
    for cell in cells[1:]:
        marker = re.match(r'\s*\*\*[^*]+\*\*;\s*', cell[0])
        start = cell.start() + (marker.end() if marker else 0)
        raw = block[start:cell.end()]
        quote = raw.strip()
        if len(re.findall(r'[^\W\d_]+', quote)) >= 5 and re.search(r'\w', topic):
            yield start+len(raw)-len(raw.lstrip()), quote, topic


class ReadRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    source: str=Field(min_length=1,max_length=32)
    refresh: bool=False


class SearchRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    query: str=Field(min_length=1,max_length=240)
    limit: int=Field(default=8,ge=1,le=12)


class ToolOutcome(BaseModel):
    model_config=ConfigDict(extra='forbid')
    status: Literal['ok','empty','denied','missing','unreadable','unsupported','budget','low_quality']
    evidence: list[dict]=Field(default_factory=list)
    records: list[dict]=Field(default_factory=list)
    warnings: list[str]=Field(default_factory=list)
    complete: bool=False


class InvestigationTools:
    """Request-bound capabilities. No mutation tools are available here."""
    def __init__(self,allowed_paths,initial_hits=(),*,max_files=8,max_chars=120000,max_image_reads=2):
        self.allowed=None if allowed_paths is None else frozenset(allowed_paths)
        self.max_files=max_files;self.max_chars=max_chars
        self.sources={};self.trace=[];self.read_paths=set();self.cache={}
        self.max_image_reads=max_image_reads
        self.image_reads=set()
        initial={h.get('path'):h for h in initial_hits if h.get('path')}
        with store.connect() as conn:
            paths=list(self.allowed) if self.allowed is not None else list(initial)
            rows=conn.execute('SELECT path,name,kind,status,source_uid,warning,mtime_ns FROM files WHERE path IN (SELECT value FROM json_each(?)) ORDER BY path',(json.dumps(paths),)).fetchall()
        for row in rows:self._add(dict(row))

    def _add(self,row):
        if self.allowed is not None and row['path'] not in self.allowed:return
        if any(item['path']==row['path'] for item in self.sources.values()):return
        self.sources['S'+str(len(self.sources)+1)]=row

    def catalog(self):
        return [{'source':alias,'name':row['name'],'kind':row['kind']} for alias,row in list(self.sources.items())[:32]]

    @timed('investigation_search')
    def search(self,args):
        request=SearchRequest.model_validate(args)
        # Apply scope before ranking/LIMIT; a global top-k can starve a small chat.
        from local_rag.store.sqlite_store import _fts_query
        match=_fts_query(request.query)
        if not match:return []
        with store.connect() as conn:
            scope='';params=[match]
            if self.allowed is not None:
                scope=' AND c.path IN (SELECT value FROM json_each(?))';params.append(json.dumps(sorted(self.allowed)))
            params.append(request.limit*12)
            rows=conn.execute("SELECT f.path,f.name,f.kind,f.status,f.source_uid,f.warning,f.mtime_ns FROM chunks_fts c JOIN files f ON f.path=c.path WHERE chunks_fts MATCH ? AND COALESCE(f.status,'active')!='missing'"+scope+' ORDER BY bm25(chunks_fts) LIMIT ?',params).fetchall()
            rows=list({row['path']:row for row in reversed(rows)}.values())[::-1][:request.limit]
        for row in rows:self._add(dict(row))
        self.trace.append({'tool':'search','matches':len(rows)})
        return [a for a,r in self.sources.items() if r['path'] in {row['path'] for row in rows}]

    @timed('investigation_read')
    def read(self,args):
        request=ReadRequest.model_validate(args)
        row=self.sources.get(request.source)
        if not row:return ToolOutcome(status='denied')
        path=row['path']
        if row.get('status')=='missing':return ToolOutcome(status='missing')
        with store.connect() as conn:
            current=conn.execute('SELECT source_uid FROM files WHERE path=?',(path,)).fetchone()
        if current is None or current['source_uid']!=row.get('source_uid'):return ToolOutcome(status='missing')
        if self.allowed is not None and path not in self.allowed:return ToolOutcome(status='denied')
        try:
            stat=Path(path).lstat();fingerprint=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
        except OSError:
            return ToolOutcome(status='missing')
        if Path(path).is_symlink():return ToolOutcome(status='denied')
        cache_key=(path,request.refresh,fingerprint)
        if cache_key in self.cache:return self.cache[cache_key]
        stale=bool(stat is not None and row.get('mtime_ns') is not None and stat.st_mtime_ns!=row['mtime_ns'])
        if path not in self.read_paths and len(self.read_paths)>=self.max_files:return ToolOutcome(status='budget')
        if row['kind'] in {'audio','video'}:return ToolOutcome(status='unsupported',warnings=['Audio/video content inspection is disabled; metadata only.'])
        self.read_paths.add(path)
        warnings=[str(row['warning'])[:240]] if row.get('warning') else []
        records=[];complete=not any(word in ' '.join(warnings).casefold() for word in ['truncat','partial','could not read','discarded'])
        with store.connect() as conn:
            rows=conn.execute('SELECT c.ordinal,c.text FROM chunks c JOIN files f ON f.path=c.path WHERE c.path=? AND f.source_uid IS ? ORDER BY c.ordinal',(path,row.get('source_uid')))
            total=0
            for chunk in rows:
                text=indexed_body(chunk['text'] or '',row['name'],row['kind'],row.get('warning') or '')
                if not text.strip():continue
                remaining=self.max_chars-total
                if remaining<=0:complete=False;break
                records.append({**row,'text':text[:remaining],'ordinal':chunk['ordinal'],'text_origin':'indexed_chunk'})
                total+=len(text)
                if len(text)>remaining:complete=False;break
        indexed_text=any(r['text'].strip() for r in records)
        if request.refresh or stale or not indexed_text:
            try:
                target=authorized_local_path(path)
                if target!=Path(path).absolute():return ToolOutcome(status='denied')
                if not target.is_file():return ToolOutcome(status='missing')
                if target.stat().st_size>8*1024*1024:return ToolOutcome(status='budget',warnings=['Original exceeds interactive extraction size budget.'])
                # Native parsers only. Never toggle process-global extraction settings.
                from local_rag import extract
                parsers={'text':extract._extract_text,'pdf':extract._extract_pdf,'docx':extract._extract_docx,'pptx':extract._extract_pptx,'xlsx':extract._extract_xlsx,'image':lambda target:extract._extract_image(target,text_only=True)}
                parser=parsers.get(row['kind'])
                if parser is None:return ToolOutcome(status='unsupported')
                if row['kind']=='image':
                    if path in self.image_reads or len(self.image_reads)>=self.max_image_reads:
                        return ToolOutcome(status='budget')
                    self.image_reads.add(path)
                before=target.stat()
                result=parser(target);text=result.text or ''
                after=target.stat()
                if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns):
                    return ToolOutcome(status='unreadable',warnings=['Original changed during reading; retry after it is saved.'])
                with store.connect() as conn:
                    current=conn.execute('SELECT source_uid FROM files WHERE path=?',(path,)).fetchone()
                if current is None or current['source_uid']!=row.get('source_uid'):return ToolOutcome(status='missing')
                warnings=['Extraction warning: '+str(w)[:180] for w in result.warnings if not str(w).startswith('no GPS;')]
                if not text.strip():
                    outcome=ToolOutcome(status='unreadable',warnings=warnings)
                    self.cache[cache_key]=outcome
                    self.trace.append({'tool':'read','source':request.source,'refresh':request.refresh,'status':outcome.status,'passages':0,'complete':False})
                    return outcome
                complete=len(text)<=self.max_chars and not warnings
                records=[{**row,'text':text[:self.max_chars],'ordinal':None,'text_origin':'on_demand_native'}]
            except HTTPException:return ToolOutcome(status='denied')
            except (OSError,ValueError,RuntimeError):return ToolOutcome(status='unreadable')
        text_blob=''.join(record['text'] for record in records)
        if text_blob and (text_blob.count('\ufffd')/len(text_blob)>.01 or sum(ord(c)<32 and c not in '\n\t\r' for c in text_blob)/len(text_blob)>.01):
            return ToolOutcome(status='low_quality',warnings=['Text contains too many decoding errors for a supported answer.'])
        # Paragraph windows preserve related sentences (conditions, causes, negation).
        evidence=[]
        for record in records:
            text=record['text']
            for offset,paragraph in _passage_blocks(text,prose=record['kind'] in {'text','pdf','docx'}):
                for start,end in _passage_spans(paragraph):
                    raw=paragraph[start:end];quote=raw.strip()
                    if quote:
                        begin=offset+start+len(raw)-len(raw.lstrip())
                        evidence.append(evidence_item(record,quote,start=begin,end=begin+len(quote)))
                if record['kind'] in {'text','pdf','docx'}:
                    for start,quote,topic in _table_notes(paragraph):
                        begin=offset+start
                        item=evidence_item(record,quote,start=begin,end=begin+len(quote))
                        evidence.append({**item,'context':topic})
        outcome=ToolOutcome(status='ok' if evidence else 'empty',evidence=evidence,records=records,warnings=warnings,complete=complete)
        self.cache[cache_key]=outcome
        self.trace.append({'tool':'read','source':request.source,'refresh':request.refresh,'status':outcome.status,'passages':len(evidence),'complete':complete})
        return outcome
