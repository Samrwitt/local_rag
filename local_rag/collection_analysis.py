"""Complete-scope, read-only analysis. No model code, SQL or arithmetic execution.

Numerical operations use original table cells, not arbitrary numbers in prose.
Qualitative operations return attributed excerpts and lexical distributions, not
unverified inferred conclusions. Coverage explicitly records every selected file.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import statistics
import time
import os
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from local_rag import store
from local_rag.path_access import authorized_local_path

VERSION = 'tables-v1'


class AnalysisPlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    operation: Literal['sum', 'mean', 'median', 'min', 'max', 'count', 'statistics', 'frequency', 'summary', 'compare'] = 'summary'
    field: str | None = None
    group_by: list[str] = Field(default_factory=list, max_length=6)
    record_keys: list[str] = Field(default_factory=list, max_length=6)
    folder: str | None = None
    query: str = ''
    header_row: int = Field(default=1, ge=1, le=1048576)
    sheet: str | None = None


def normalized(value):
    return re.sub(r'[^\w]+', ' ', str(value).casefold()).strip()


def select_files(*, allowed_paths=None, folder=None):
    clauses, params = [], []
    if allowed_paths is not None:
        clauses.append('path IN (SELECT value FROM json_each(?))')
        params.append(json.dumps(sorted(allowed_paths)))
    if folder:
        base = Path(folder).expanduser().resolve()
        # Match path boundaries, never a textual prefix such as /work vs /work2.
        clauses.append('(path = ? OR substr(path,1,?) = ?)')
        prefix = str(base).rstrip('/') + '/'
        params.extend([str(base), len(prefix), prefix])
    with store.connect() as conn:
        return [dict(r) for r in conn.execute('SELECT path,name,kind,status,content_hash FROM files' +
                                             (' WHERE ' + ' AND '.join(clauses) if clauses else ''), params)]


def _cache(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS analysis_cache (path TEXT PRIMARY KEY, signature TEXT, digest TEXT, payload TEXT)')


def _signature(target, before=None, header_row=1, sheet=None):
    before = before or target.stat()
    version = 'xlsx-v4' if target.suffix.lower() in {'.xlsx','.xlsm'} else (VERSION if target.suffix.lower() in {'.csv','.tsv'} else 'labeled-v2')
    return f'{version}:{before.st_dev}:{before.st_ino}:{before.st_size}:{before.st_mtime_ns}:{before.st_ctime_ns}:{header_row}:{sheet}'


def _table(path, header_row=1, sheet=None):
    target = authorized_local_path(path)
    signature = _signature(target, header_row=header_row, sheet=sheet)
    with store.connect() as conn:
        _cache(conn)
        cached = conn.execute('SELECT digest,payload FROM analysis_cache WHERE path=? AND signature=?',(path,signature)).fetchone()
        if cached:
            payload = json.loads(cached['payload'])
            if isinstance(payload,list):
                return cached['digest'],payload,True
            if payload.get('retry_after',0)>time.time():
                raise ValueError(payload['error'])
            conn.execute('DELETE FROM analysis_cache WHERE path=?',(path,));conn.commit()
    try:
        return _load_table(path, header_row, sheet)
    except Exception as exc:
        # Brief negative caching avoids repeating OCR during schema discovery and
        # aggregation, but retries after backend availability may have changed.
        try:
            if _signature(target, header_row=header_row, sheet=sheet)==signature:
                with store.connect() as conn:
                    _cache(conn)
                    conn.execute('INSERT OR REPLACE INTO analysis_cache VALUES (?,?,?,?)',
                                 (path,signature,'',json.dumps({'error':str(exc),'retry_after':time.time()+60})))
                    conn.commit()
        except Exception:
            pass
        raise


def _load_table(path, header_row=1, sheet=None):
    target = authorized_local_path(path)
    before = target.stat()
    signature = _signature(target,before,header_row,sheet)
    with store.connect() as conn:
        _cache(conn)
        cached = conn.execute('SELECT digest,payload FROM analysis_cache WHERE path=? AND signature=?', (path, signature)).fetchone()
        if cached:
            return cached['digest'], json.loads(cached['payload']), True
    raw_hash = hashlib.sha256()
    with target.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            raw_hash.update(block)
    records = []
    if target.suffix.lower() in {'.csv', '.tsv'}:
        with target.open(encoding='utf-8-sig', newline='') as source:
            sample = source.read(8192)
            source.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
            except csv.Error:
                dialect = csv.excel_tab if target.suffix.lower() == '.tsv' else csv.excel
            reader = csv.reader(source, dialect)
            for _ in range(header_row - 1):
                if next(reader, None) is None:
                    raise ValueError('Chosen header row is beyond the end of this file')
            headers = next(reader, [])
            if len({normalized(h) for h in headers}) != len(headers) or any(not normalized(h) for h in headers):
                raise ValueError('Missing or duplicate column headings; select a clean header row first')
            for row in reader:
                if not any(cell.strip() for cell in row):
                    continue
                if len(row) != len(headers):
                    raise ValueError(f'Row ending at line {reader.line_num} has a different column count')
                records.append({'values': dict(zip(headers, row)), 'anchor': f'line {reader.line_num}'})
    elif target.suffix.lower() in {'.xlsx', '.xlsm'}:
        from local_rag.extract import _extract_xlsx
        headings, available = {}, set()
        def row_cells(sheet_name, row_number, cells):
            available.add(sheet_name)
            if sheet is not None and sheet_name.casefold() != sheet.casefold():
                return
            if row_number == 0 or row_number < header_row:
                return
            values = {re.sub(r'\d+$','',ref): value for ref,value in cells}
            if row_number == header_row:
                header = {col:str(value).strip() for col,value in values.items() if value is not None and str(value).strip()}
                labels = [normalized(value) for value in header.values()]
                if not labels or len(set(labels)) != len(labels):
                    raise ValueError(f'{sheet_name}: missing or duplicate headings in row {header_row}')
                headings[sheet_name] = header
                return
            if not values:
                return
            if sheet_name not in headings:
                raise ValueError(f'{sheet_name}: choose the actual header_row first')
            header = headings[sheet_name]
            if any(col not in header for col in values):
                raise ValueError(f'{sheet_name}: cells have no matching column heading')
            record = {label: (str(values[col]) if values.get(col) is not None else '') for col,label in header.items()}
            records.append({'values': record, 'anchor': f'{sheet_name}!row {row_number}',
                            'field_anchors': {label:f'{sheet_name}!{col}{row_number}' for col,label in header.items()}})
        extracted = _extract_xlsx(target, on_row=row_cells)
        if any('could not read' in warning for warning in extracted.warnings):
            raise ValueError('; '.join(extracted.warnings))
        if sheet is not None and sheet.casefold() not in {name.casefold() for name in available}:
            raise ValueError(f'No sheet named {sheet!r}')
        if not headings:
            raise ValueError(f'No usable header row {header_row} in the selected sheets')

    else:
        from local_rag import extract as extraction
        kind = extraction.kind_for(target)
        native = {'pdf': extraction._extract_pdf, 'docx': extraction._extract_docx,
                  'pptx': extraction._extract_pptx, 'text': extraction._extract_text,
                  'image': extraction._extract_image}.get(kind)
        if native is None:
            raise ValueError('No supported written records; audio/video remain metadata-only')
        document = native(target)
        if not document.text.strip() or any(re.search(r'truncat|partial|first \d+ pages', warning, re.I) for warning in document.warnings):
            raise ValueError('Written content is empty or partially extracted; complete analysis is unavailable')
        values, first_line, repeated_labels = {}, 1, False
        lines = document.text.splitlines()
        for line_number, line in enumerate(lines, 1):
            pair = re.match(r'^\s*([^:\n]{2,80}):\s*(.*?)\s*$', line)
            if not pair:
                pair = re.match(r'^\s*([\w /\-]{2,80}?)\s+((?:[$€£]|[A-Z]{3})?\s*[+\-]?[\d.,]+(?:\s+[^\d\n]+)?)\s*$', line)
            if not pair or not any(char.isalpha() for char in pair[1]):
                continue
            label, value = pair[1].strip(), pair[2].strip()
            if not value:
                following = next((item.strip() for item in lines[line_number:] if item.strip()), '')
                if following and ':' not in following:
                    value = following
            if any(normalized(key) == normalized(label) for key in values):
                repeated_labels = True
                records.append({'values': values, 'anchor': f'lines {first_line}-{line_number-1}'})
                values, first_line = {}, line_number
            values[label] = value
        if values:
            records.append({'values': values, 'anchor': f'lines {first_line}-{len(lines)}'})
        if not records:
            raise ValueError('No unambiguous labeled records found; arbitrary prose numbers are not added together')
        if repeated_labels:
            for record in records:
                record['ambiguous_repeated_labels'] = True
    after = target.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError('File changed while reading; retry after it is saved')
    digest = raw_hash.hexdigest()
    with store.connect() as conn:
        _cache(conn)
        conn.execute('INSERT OR REPLACE INTO analysis_cache VALUES (?,?,?,?)', (path, signature, digest, json.dumps(records)))
        conn.commit()
    return digest, records, False


def number(value):
    """Preserve explicit units. Ambiguous number formats are rejected, never guessed."""
    text = str(value).strip()
    if not text:
        return None, '', 'missing'
    match = re.fullmatch(r'(?P<prefix>[$€£¥₹]|[A-Z]{3})?\s*(?P<value>[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d{1,3})?)\s*(?P<unit>[^\d\s]+)?', text)
    if not match:
        return None, '', 'invalid'
    try:
        value = Decimal(match['value'].replace(',', ''))
    except InvalidOperation:
        return None, '', 'invalid'
    if not value.is_finite() or len(value.as_tuple().digits) > 100 or abs(value.adjusted()) > 1000:
        return None, '', 'invalid'
    return value, ' '.join(x for x in [match['prefix'], match['unit']] if x), None


def _column(values, name):
    matches = [value for key, value in values.items() if normalized(key) == normalized(name)]
    return matches[0] if len(matches) == 1 else None


def analyze(plan: AnalysisPlan, *, allowed_paths=None, cancelled=None):
    report = _analyze(plan, allowed_paths=allowed_paths, cancelled=cancelled)
    evidence = report.get('sources', [])
    by_path = {}
    for item in evidence:
        if item['path'] not in by_path:
            by_path[item['path']] = {**item, 'anchors': [], 'evidence_count': 0}
        source = by_path[item['path']]
        source['evidence_count'] += 1
        anchor = item.get('anchor') or (f"Part {item['ordinal'] + 1}" if item.get('ordinal') is not None else None)
        if anchor and anchor not in source['anchors']:
            source['anchors'].append(anchor)
    report['evidence'] = evidence
    report['sources'] = list(by_path.values())
    return report


def _analyze(plan: AnalysisPlan, *, allowed_paths=None, cancelled=None):
    files = select_files(allowed_paths=allowed_paths, folder=plan.folder)
    coverage = {'selected_files': len(files), 'processed_files': 0, 'duplicate_files': [], 'excluded_files': [],
                'rows_seen': 0, 'valid_values': 0, 'missing_values': 0, 'invalid_values': 0,
                'duplicate_records': 0, 'conflicting_records': 0, 'conflicts': [], 'cache_hits': 0, 'cancelled': False}
    sources, groups, seen_files, seen_records = [], defaultdict(list), {}, {}
    if plan.operation in {'summary', 'compare'}:
        return _qualitative(plan, files, coverage, cancelled)
    if not plan.field and plan.operation != 'count':
        raise ValueError('Choose a column for this analysis')
    for file in files:
        path = file['path']
        if cancelled and cancelled():
            coverage['cancelled'] = True
            break
        try:
            if file.get('status') in {'missing', 'error', 'discovered'}:
                raise ValueError(f"File status is {file['status']}")
            digest, records, cached = _table(path, plan.header_row, plan.sheet)
            coverage['cache_hits'] += int(cached)
            if digest in seen_files:
                coverage['duplicate_files'].append({'path': path, 'duplicate_of': seen_files[digest]})
                continue
            seen_files[digest] = path
            if any(record.get('ambiguous_repeated_labels') for record in records) and not plan.record_keys:
                raise ValueError('Repeated prose labels require an explicit record key; totals would otherwise be ambiguous')
            # Validate the whole schema before including any rows from this file.
            required = [x for x in [plan.field, *plan.group_by, *plan.record_keys] if x]
            if records and any(_column(records[0]['values'], name) is None for name in required):
                raise ValueError('Requested column missing: ' + ', '.join(required))
            for record in records:
                if cancelled and cancelled():
                    coverage['cancelled'] = True
                    break
                coverage['rows_seen'] += 1
                cells = record['values']
                if plan.record_keys:
                    identity = tuple(_column(cells, key) for key in plan.record_keys)
                    if any(not str(v or '').strip() for v in identity):
                        coverage['missing_values'] += 1
                        continue
                    if identity in seen_records:
                        coverage['duplicate_records'] += 1
                        if seen_records[identity]['values'] != cells:
                            coverage['conflicting_records'] += 1
                            first = seen_records[identity]
                            coverage['conflicts'].append({'key': list(identity), 'first_path': first['path'],
                                'first_anchor': first['anchor'], 'other_path': path, 'other_anchor': record['anchor'],
                                'differing_columns': [key for key in cells if cells[key] != first['values'].get(key)]})
                        continue
                    seen_records[identity] = {'values': cells, 'path': path, 'anchor': record['anchor']}
                group = tuple(str(_column(cells, name) or '(missing)') for name in plan.group_by)
                raw = _column(cells, plan.field) if plan.field else '1'
                if plan.operation == 'frequency':
                    value, unit, error = Decimal(1), '', None
                    group += (str(raw or '(missing)'),)
                elif plan.operation == 'count':
                    value, unit, error = Decimal(1), '', None
                else:
                    value, unit, error = number(raw or '')
                if error:
                    coverage[error + '_values'] += 1
                    continue
                # Explicit currency/unit columns partition results even without group_by.
                units = tuple((normalized(k), str(v)) for k, v in cells.items() if normalized(k) in {'currency', 'unit', 'units'} and str(v).strip())
                groups[(group, unit, units)].append(value)
                coverage['valid_values'] += 1
                anchor = next((anchor for label,anchor in record.get('field_anchors',{}).items() if normalized(label)==normalized(plan.field)),record['anchor'])
                sources.append({'path': path, 'name': file['name'], 'anchor': anchor, 'field': plan.field,
                                'value': str(raw), 'kind': file['kind'], 'source_type': 'document'})
            coverage['processed_files'] += 1
        except (OSError, ValueError, csv.Error, UnicodeError) as exc:
            coverage['excluded_files'].append({'path': path, 'reason': str(exc)})
        except Exception as exc:
            # Optional spreadsheet parser failure must not discard other files.
            coverage['excluded_files'].append({'path': path, 'reason': f'{type(exc).__name__}: {exc}'})
    results = []
    with localcontext() as ctx:
        ctx.prec = 256
        for (group, unit, units), values in sorted(groups.items()):
            n = len(values)
            stats = {'count': n, 'sum': str(sum(values, Decimal(0))), 'mean': str(sum(values, Decimal(0)) / n),
                     'median': str(statistics.median(values)), 'min': str(min(values)), 'max': str(max(values))}
            if plan.operation == 'statistics':
                mean = sum(values, Decimal(0)) / n
                squared = sum(((value - mean) ** 2 for value in values), Decimal(0))
                stats['population_variance'] = str(squared / n)
                stats['population_stddev'] = str((squared / n).sqrt())
                stats['sample_variance'] = str(squared / (n - 1)) if n > 1 else None
                stats['sample_stddev'] = str((squared / (n - 1)).sqrt()) if n > 1 else None
            result = stats if plan.operation == 'statistics' else {plan.operation: stats.get(plan.operation, n)}
            results.append({'group': list(group), 'unit': unit, 'unit_columns': dict(units), **result})
    if plan.operation in {'min', 'max'}:
        results.sort(key=lambda result: (result['unit'], str(result['unit_columns']), Decimal(result[plan.operation]) * (-1 if plan.operation == 'max' else 1)))
    complete = not (coverage['excluded_files'] or coverage['missing_values'] or coverage['invalid_values'] or coverage['cancelled'] or coverage['conflicting_records'])
    answer = f"{plan.operation.capitalize()} of {plan.field or 'records'} across {coverage['processed_files']} files:"
    if not results:
        answer = 'No usable records matched this analysis.'
    for result in results:
        label = ', '.join(result['group']) or 'All records'
        units = ' '.join([result['unit'], *result['unit_columns'].values()]).strip()
        metrics = ', '.join(f'{k}: {v}' for k, v in result.items() if k not in {'group', 'unit', 'unit_columns'})
        answer += f'\n• {label}: {metrics}' + (f' [{units}]' if units else '')
    answer += f"\nCoverage: {coverage['processed_files']}/{coverage['selected_files']} selected files; {coverage['rows_seen']} rows; {len(coverage['duplicate_files'])} exact file copies excluded."
    if not plan.record_keys and coverage['rows_seen'] > 1:
        answer += ' Only exact file copies were deduplicated; records without a chosen ID may still repeat.'
    if not complete:
        answer += f" Incomplete: {len(coverage['excluded_files'])} files excluded, {coverage['missing_values']} missing and {coverage['invalid_values']} invalid values; {coverage['conflicting_records']} conflicting record keys."
    return {'answer': answer, 'results': results, 'sources': sources, 'coverage': coverage, 'complete': complete,
            'calculated': True, 'plan': plan.model_dump(), 'rounding': 'Decimal, 256 significant digits; repeating divisions may be rounded'}


def _qualitative(plan, files, coverage, cancelled):
    # Stream selected chunks rather than relying on a semantic top-k shortlist.
    allowed = {file['path']: file for file in files}
    clauses, params = [], []
    if allowed:
        clauses = ['path IN (SELECT value FROM json_each(?))']
        params = [json.dumps(sorted(allowed))]
    else:
        clauses = ['0']
    texts, sources, seen = defaultdict(list), [], {}
    with store.connect() as conn:
        for row in conn.execute('SELECT path,ordinal,text FROM chunks WHERE ' + ' AND '.join(clauses) + ' ORDER BY path,ordinal', params):
            if cancelled and cancelled():
                coverage['cancelled'] = True
                break
            if row['text']:
                texts[row['path']].append((row['ordinal'], row['text']))
    query = set(re.findall(r'\w{3,}', plan.query.casefold()))
    findings, terms = [], Counter()
    for path, file in allowed.items():
        chunks = texts.get(path, [])
        if not chunks:
            coverage['excluded_files'].append({'path': path, 'reason': 'No indexed written content'})
            continue
        digest = hashlib.sha256('\n'.join(text for _, text in chunks).encode()).hexdigest()
        if digest in seen:
            coverage['duplicate_files'].append({'path': path, 'duplicate_of': seen[digest]})
            continue
        seen[digest] = path
        candidates = []
        document_terms = set()
        for ordinal, text in chunks:
            sentences = re.split(r'(?<=[.!?።])\s+|\n+', text)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                words = set(re.findall(r'\w{4,}', sentence.casefold()))
                candidates.append((len(words & query), ordinal, sentence))
                document_terms.update(words)
        terms.update(document_terms)
        chosen = sorted(candidates, key=lambda x: -x[0])[:3]
        findings.append({'path': path, 'name': file['name'], 'excerpts': [{'chunk': ordinal, 'text': sentence} for _, ordinal, sentence in chosen]})
        for _, ordinal, sentence in chosen:
            sources.append({'path': path, 'name': file['name'], 'ordinal': ordinal, 'text': sentence, 'source_type': 'document'})
        coverage['processed_files'] += 1
    complete = not (coverage['excluded_files'] or coverage['cancelled'])
    answer = 'Collection evidence (attributed excerpts; no inferred conclusions):'
    for finding in findings:
        answer += '\n' + finding['name'] + ': ' + ' '.join(item['text'] for item in finding['excerpts'])
    answer += f"\nCoverage: {coverage['processed_files']}/{coverage['selected_files']} files; {len(coverage['duplicate_files'])} exact text copies excluded."
    if not complete:
        answer += f" Incomplete: {len(coverage['excluded_files'])} files have no usable indexed text, or processing was cancelled."
    return {'answer': answer, 'results': findings, 'sources': sources, 'coverage': coverage, 'complete': complete,
            'recurring_terms': terms.most_common(20), 'calculated': False, 'plan': plan.model_dump()}


def try_question(question, *, allowed_paths=None, folder=None, previous_plan=None):
    """Fast schema-aware plans; ambiguous columns produce a clarification."""
    expression = re.fullmatch(r'\s*(?:(?:calculate|compute|what is|how much is)\s+)?([0-9.\s()+*/%\-]+)\??\s*', question, re.I)
    if expression and re.search(r'[+*/%\-]', expression[1]):
        from local_rag.ai_tools import tool_calculate
        value = tool_calculate({'expression': expression[1]})
        ok = not value.startswith(('error:', 'calc error:'))
        return {'answer': value, 'results': [{'value': value}] if ok else [], 'sources': [], 'complete': ok,
                'coverage': {'selected_files': 0}, 'calculated': True}
    from local_rag.preprocess import prepare_query
    text = normalized(prepare_query(question).normalized)
    operations = [('statistics', r'\b(statistics|statistical)\b'), ('mean', r'\b(average|mean)\b'),
                  ('median', r'\bmedian\b'), ('sum', r'\b(sum|total)\b'), ('min', r'\b(minimum|lowest|smallest|worst)\b'),
                  ('max', r'\b(maximum|highest|largest|best|rank)\b'), ('frequency', r'\b(frequency|distribution)\b'),
                  ('count', r'\b(count|how many)\b.*\b(rows|records)\b')]
    operation = next((op for op, pattern in operations if re.search(pattern, text)), None)
    collection = bool(re.search(r'\b(all|these|folder|collection|across|spreadsheets|tables)\b', text))
    if operation is None and collection:
        if re.search(r'\b(summarize|summarise|summary|findings|themes)\b', text):
            operation = 'summary'
        elif re.search(r'\b(compare|comparison)\b', text):
            operation = 'compare'
    needs_model_plan = operation is None and bool(re.search(r'\b(calculate|compute|analyze|analyse|how much|spent|spend|spread|trend)\b', text))
    if operation is None and not needs_model_plan:
        return None
    if not collection and folder is None and previous_plan:
        folder = previous_plan.get('folder')
    header_match = re.search(r'\bheader(?:s)?(?: is| are)?(?: in| at)? row (\d+)\b', text)
    if header_match and (len(header_match[1]) > 7 or not 1 <= int(header_match[1]) <= 1048576):
        return {'answer': 'Choose a header row between 1 and 1048576.', 'sources': [], 'complete': False,
                'coverage': {'selected_files': 0}, 'needs_clarification': True}
    header_row = int(header_match[1]) if header_match else ((previous_plan or {}).get('header_row',1) if not collection else 1)
    sheet_match = re.search(r'''\bsheet\s+["']([^"']+)["']''', question, re.I)
    sheet = sheet_match[1] if sheet_match else ((previous_plan or {}).get('sheet') if not collection else None)
    if allowed_paths is None and not folder:
        return {'answer': 'Choose the files or folder to analyze in this chat first.', 'sources': [],
                'complete': False, 'coverage': {'selected_files': 0}, 'needs_clarification': True}
    if operation in {'summary', 'compare', 'count'}:
        return analyze(AnalysisPlan(operation=operation, folder=folder, query=question, header_row=header_row, sheet=sheet), allowed_paths=allowed_paths)
    files = select_files(allowed_paths=allowed_paths, folder=folder)
    headers = set()
    numeric_headers = set()
    for file in files:
        try:
            _, records, _ = _table(file['path'], header_row, sheet)
            if records:
                headers.update(records[0]['values'])
                for name in records[0]['values']:
                    values = [_column(record['values'], name) for record in records[:20]]
                    if values and all(number(value or '')[2] is None for value in values):
                        numeric_headers.add(name)
        except Exception:
            continue
    # Match actual schema labels, preserving ambiguity rather than guessing a metric.
    matches = [h for h in headers if re.search(r'\b' + re.escape(normalized(h)) + r's?\b', text)]
    if not matches:
        from difflib import SequenceMatcher
        words = text.split()
        matches = [h for h in headers if ' ' not in normalized(h) and len(normalized(h)) >= 4 and any(
            word[:2] == normalized(h)[:2] and SequenceMatcher(None, word.rstrip('s'), normalized(h).rstrip('s')).ratio() >= .8
            for word in words)]
    group_by = [h for h in matches if re.search(r'\b(?:by|for each|per)\s+' + re.escape(normalized(h)) + r's?\b', text)]
    fields = [h for h in matches if h not in group_by]
    if operation in {'min', 'max'} and len(numeric_headers) == 1 and not any(h in numeric_headers for h in fields):
        group_by = list(dict.fromkeys([*group_by, *fields]))
        fields = list(numeric_headers)
    if not fields and previous_plan and previous_plan.get('field') in headers:
        fields = [previous_plan['field']]
        if not group_by:
            group_by = previous_plan.get('group_by', [])
    if len(fields) != 1 or needs_model_plan:
        return {'answer': 'Which column should I analyze? Available columns: ' + (', '.join(sorted(headers)) or 'none with readable table data') + '.',
                'sources': [], 'complete': False, 'coverage': {'selected_files': len(files)}, 'needs_clarification': True,
                'available_columns': sorted(headers), 'numeric_columns': sorted(numeric_headers),
                'scope_plan': {'folder':folder,'header_row':header_row,'sheet':sheet}}
    return analyze(AnalysisPlan(operation=operation, field=fields[0], group_by=group_by, folder=folder, header_row=header_row, sheet=sheet), allowed_paths=allowed_paths)


def synthesize_evidence(report, question, *, base_url, model):
    """Optional bounded explanation of every readable file's attributed evidence.

    Never silently pack a subset of the collection. Large evidence bundles keep
    the extractive report and disclose the unverified synthesis limitation.
    """
    from local_rag.answer import build_messages, SYSTEM_PROMPT
    from local_rag.inference_access import validate_inference_url
    from local_rag.local_ai import call_local_ai, _max_tokens
    if report.get('calculated') or not report.get('results'):
        return report
    hits = [{'name': item['name'], 'text': '\n'.join(x['text'] for x in item['excerpts'])} for item in report['results']]
    instruction = question + '\nUse these attributed excerpts only. Cite every source used. Do not claim exhaustive interpretation, and perform no calculations.'
    messages = build_messages(instruction, hits)
    # Counting UTF-8 bytes is a conservative upper bound for byte-token models.
    required = sum(len(message['content'].encode()) for message in messages) + max(384, _max_tokens())
    if required > 3072 or any(len(hit['text']) > 1200 for hit in hits):
        return {**report, 'synthesis_status': 'evidence_exceeds_verified_context',
                'answer': report['answer'] + '\nThis is an evidence overview. A full semantic synthesis of this collection exceeds the verified local context budget.'}
    try:
        validate_inference_url(base_url)
    except (ValueError, PermissionError) as exc:
        return {**report, 'synthesis_status': 'unavailable', 'synthesis_error': str(exc)}
    key = hashlib.sha256(json.dumps([VERSION,SYSTEM_PROMPT,base_url,model,instruction,hits],sort_keys=True).encode()).hexdigest()
    with store.connect() as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS analysis_synthesis_cache (key TEXT PRIMARY KEY, answer TEXT)')
        row = conn.execute('SELECT answer FROM analysis_synthesis_cache WHERE key=?',(key,)).fetchone()
        if row:
            return {**report,'answer':row['answer'],'synthesis_status':'cached','llm_used':True}
    context = 1536 if required <= 1536 else (2048 if required <= 2048 else 3072)
    generated = call_local_ai(instruction,hits,base_url=base_url,model=model,context_tokens=context,timeout=45,tools=None)
    answer = generated.get('answer') or ''
    # The model explains language. It cannot authorize tools or add arithmetic.
    evidence_numbers = set(re.findall(r'\d+(?:[.,]\d+)?',' '.join(hit['text'] for hit in hits)))
    answer_body = answer
    for hit in hits:
        answer_body = answer_body.replace(hit['name'],'')
    answer_body = re.sub(r'\[(\d+)\]', lambda m: '' if 1 <= int(m[1]) <= len(hits) else m[0], answer_body)
    new_numbers = set(re.findall(r'\d+(?:[.,]\d+)?',answer_body)) - evidence_numbers
    cited = all(hit['name'].casefold() in answer.casefold() for hit in hits)
    if not generated.get('ok') or not cited or new_numbers:
        return {**report,'synthesis_status':'unverified_output_rejected',
                'synthesis_error':generated.get('error') or 'Missing source citations or unsupported numerical values'}
    answer += f"\n\nEvidence coverage: {report['coverage']['processed_files']}/{report['coverage']['selected_files']} selected files; interpretation is based on the attributed excerpts."
    with store.connect() as conn:
        conn.execute('INSERT OR REPLACE INTO analysis_synthesis_cache VALUES (?,?)',(key,answer))
        conn.commit()
    return {**report,'answer':answer,'synthesis_status':'generated','llm_used':True,'llm_latency_ms':generated.get('latency_ms')}


class AnalyticalChoice(BaseModel):
    model_config = ConfigDict(extra='forbid')
    operation: Literal['sum','mean','median','min','max','count','statistics','frequency','summary','compare']
    field: str
    group_by: list[str] = Field(default_factory=list,max_length=6)
    record_keys: list[str] = Field(default_factory=list,max_length=6)


def interpret_analysis(question, clarification, *, allowed_paths, base_url, model):
    """Qwen chooses a validated plan; the backend performs every calculation."""
    from local_rag.local_ai import call_local_ai
    columns=clarification.get('available_columns',[])
    if not columns:
        return clarification
    schema_text=json.dumps({'columns':columns,'numeric_columns':clarification.get('numeric_columns',[])},ensure_ascii=False)
    if len(schema_text.encode())>1200:
        return {**clarification,'interpretation_status':'schema_exceeds_verified_context'}
    schema = AnalyticalChoice.model_json_schema()
    schema['properties']['field'] = {'type':'string','enum':columns}
    for key in ('group_by','record_keys'):
        schema['properties'][key]['items'] = {'type':'string','enum':columns}
    task = question + '\nMethod meanings: statistics returns dispersion, variance, standard deviation and other descriptive statistics. Mean is the arithmetic average. Choose the numeric metric; group_by names the requested categories.'
    interpreted=call_local_ai(task,[{'name':'Available columns','text':schema_text}],base_url=base_url,model=model,
                              response_schema=schema,context_tokens=2048,tools=None,timeout=20,max_tool_rounds=1)
    try:
        if not interpreted.get('ok'):
            raise ValueError(interpreted.get('error') or 'Model planning unavailable')
        choice=AnalyticalChoice.model_validate_json(interpreted['answer'])
        chosen=[value for value in [choice.field,*choice.group_by,*choice.record_keys] if value]
        if any(value not in columns for value in chosen):
            raise ValueError('Model selected an unknown column')
        plan=AnalysisPlan(**choice.model_dump(),**clarification.get('scope_plan',{}),query=question)
        result=analyze(plan,allowed_paths=allowed_paths)
        return {**result,'interpretation_status':'validated_local_model_plan','interpretation_plan':plan.model_dump()}
    except (ValueError,TypeError) as exc:
        return {**clarification,'interpretation_status':'unverified_plan_rejected','interpretation_error':str(exc)}
