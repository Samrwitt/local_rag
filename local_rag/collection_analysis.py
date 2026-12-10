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
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

from pydantic import BaseModel, Field
from typing import Literal
from local_rag import store
from local_rag.path_access import authorized_local_path

VERSION = 'tables-v1'


class AnalysisPlan(BaseModel):
    operation: Literal['sum', 'mean', 'median', 'min', 'max', 'count', 'statistics', 'frequency', 'summary', 'compare'] = 'summary'
    field: str | None = None
    group_by: list[str] = Field(default_factory=list, max_length=6)
    record_keys: list[str] = Field(default_factory=list, max_length=6)
    folder: str | None = None
    query: str = ''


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


def _table(path):
    target = authorized_local_path(path)
    before = target.stat()
    signature = f'{VERSION}:{before.st_dev}:{before.st_ino}:{before.st_size}:{before.st_mtime_ns}:{before.st_ctime_ns}'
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
        from openpyxl import load_workbook
        workbook = load_workbook(target, read_only=True, data_only=True)
        formulas = load_workbook(target, read_only=True, data_only=False)
        try:
            for sheet in workbook:
                iterator = sheet.iter_rows()
                formula_iterator = formulas[sheet.title].iter_rows()
                first = next(iterator, ())
                next(formula_iterator, ())
                headers = [str(c.value).strip() if c.value is not None else '' for c in first]
                if not headers or not any(headers):
                    continue
                if len({normalized(h) for h in headers}) != len(headers) or any(not normalized(h) for h in headers):
                    raise ValueError(f'{sheet.title}: missing or duplicate headings')
                for row, formula_row in zip(iterator, formula_iterator):
                    if all(c.value is None for c in row) and not any(c.data_type == 'f' for c in formula_row):
                        continue
                    values = {h: (str(c.value) if c.value is not None else '') for h, c in zip(headers, row)}
                    records.append({'values': values, 'anchor': f'{sheet.title}!{row[0].coordinate}:{row[-1].coordinate}'})
        finally:
            workbook.close()
            formulas.close()
    else:
        raise ValueError('Numerical analysis requires CSV, TSV, XLSX or XLSM cells')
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
    match = re.fullmatch(r'(?P<prefix>[$€£]|[A-Z]{3})?\s*(?P<value>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<unit>[^\d\s]+)?', text)
    if not match:
        return None, '', 'invalid'
    try:
        value = Decimal(match['value'].replace(',', ''))
    except InvalidOperation:
        return None, '', 'invalid'
    if not value.is_finite() or len(value.as_tuple().digits) > 100:
        return None, '', 'invalid'
    return value, ' '.join(x for x in [match['prefix'], match['unit']] if x), None


def _column(values, name):
    matches = [value for key, value in values.items() if normalized(key) == normalized(name)]
    return matches[0] if len(matches) == 1 else None


def analyze(plan: AnalysisPlan, *, allowed_paths=None, cancelled=None):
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
            digest, records, cached = _table(path)
            coverage['cache_hits'] += int(cached)
            if digest in seen_files:
                coverage['duplicate_files'].append({'path': path, 'duplicate_of': seen_files[digest]})
                continue
            seen_files[digest] = path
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
                sources.append({'path': path, 'name': file['name'], 'anchor': record['anchor'], 'field': plan.field,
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
    if not complete:
        answer += f" Incomplete: {len(coverage['excluded_files'])} files excluded, {coverage['missing_values']} missing and {coverage['invalid_values']} invalid values; {coverage['conflicting_records']} conflicting record keys."
    return {'answer': answer, 'results': results, 'sources': sources, 'coverage': coverage, 'complete': complete,
            'calculated': True, 'rounding': 'Decimal, 256 significant digits; repeating divisions may be rounded'}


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
            'recurring_terms': terms.most_common(20), 'calculated': False}


def try_question(question, *, allowed_paths=None, folder=None):
    """Fast schema-aware plans; ambiguous columns produce a clarification."""
    expression = re.fullmatch(r'\s*(?:(?:calculate|compute|what is|how much is)\s+)?([0-9.\s()+*/%\-]+)\??\s*', question, re.I)
    if expression and re.search(r'[+*/%\-]', expression[1]):
        from local_rag.ai_tools import tool_calculate
        value = tool_calculate({'expression': expression[1]})
        ok = not value.startswith(('error:', 'calc error:'))
        return {'answer': value, 'results': [{'value': value}] if ok else [], 'sources': [], 'complete': ok,
                'coverage': {'selected_files': 0}, 'calculated': True}
    text = normalized(question)
    operations = [('statistics', r'\b(statistics|statistical)\b'), ('mean', r'\b(average|mean)\b'),
                  ('median', r'\bmedian\b'), ('sum', r'\b(sum|total)\b'), ('min', r'\b(minimum|lowest)\b'),
                  ('max', r'\b(maximum|highest)\b'), ('frequency', r'\b(frequency|distribution)\b'),
                  ('count', r'\b(count|how many)\b.*\b(rows|records)\b')]
    operation = next((op for op, pattern in operations if re.search(pattern, text)), None)
    collection = bool(re.search(r'\b(all|these|folder|collection|across|spreadsheets|tables)\b', text))
    if operation is None and collection:
        if re.search(r'\b(summarize|summarise|summary|findings|themes)\b', text):
            operation = 'summary'
        elif re.search(r'\b(compare|comparison)\b', text):
            operation = 'compare'
    if operation is None:
        return None
    if allowed_paths is None and not folder:
        return {'answer': 'Choose the files or folder to analyze in this chat first.', 'sources': [],
                'complete': False, 'coverage': {'selected_files': 0}, 'needs_clarification': True}
    if operation in {'summary', 'compare', 'count'}:
        return analyze(AnalysisPlan(operation=operation, folder=folder, query=question), allowed_paths=allowed_paths)
    files = select_files(allowed_paths=allowed_paths, folder=folder)
    headers = set()
    for file in files:
        if Path(file['path']).suffix.lower() not in {'.csv', '.tsv', '.xlsx', '.xlsm'}:
            continue
        try:
            _, records, _ = _table(file['path'])
            if records:
                headers.update(records[0]['values'])
        except Exception:
            continue
    # Match actual schema labels, preserving ambiguity rather than guessing a metric.
    matches = [h for h in headers if re.search(r'\b' + re.escape(normalized(h)) + r's?\b', text)]
    group_by = [h for h in matches if re.search(r'\bby\s+' + re.escape(normalized(h)) + r's?\b', text)]
    fields = [h for h in matches if h not in group_by]
    if len(fields) != 1:
        return {'answer': 'Which column should I analyze? Available columns: ' + (', '.join(sorted(headers)) or 'none with readable table data') + '.',
                'sources': [], 'complete': False, 'coverage': {'selected_files': len(files)}, 'needs_clarification': True}
    return analyze(AnalysisPlan(operation=operation, field=fields[0], group_by=group_by, folder=folder), allowed_paths=allowed_paths)
