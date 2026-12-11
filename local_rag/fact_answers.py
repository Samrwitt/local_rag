"""Concise, source-owned answers from unambiguous labelled numeric fields/rows.

No domain vocabulary or arithmetic. Preserve every numeric measure's own header;
never borrow a value from another document to fill a requested context.
"""
from __future__ import annotations

import re
from local_rag.grounding import evidence_item,source_cards,identity

_NUMBER=r'[€£$]?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|‰)?'
_FILLER=frozenset('what which is are was were the a an my your i me did do does get got have has had please tell show give much how of result results'.split())


def _sequence(text):
    return [word for word in re.findall(r'[^\W\d_]+|\d+(?:\.\d+)?',str(text).casefold()) if word not in _FILLER]


def _tokens(text):return set(_sequence(text))


def _request(question):
    question=re.sub(r'\s+\[referring to .*\]\s*$','',question,flags=re.I)
    parts=re.split(r'\b(?:in|from|on|for|at)\b',question,maxsplit=1,flags=re.I)
    fields=_sequence(parts[0])
    context=_sequence(parts[1]) if len(parts)>1 else []
    # A numbered subject can precede the fields, as in "level 4 accuracy".
    if not context and len(fields)>2 and fields[1].isdigit():
        context,fields=fields[:2],fields[2:]
    return fields,context


def _cells(line):
    if '|' in line:return [part.strip() for part in line.strip().strip('|').split('|')]
    if '\t' in line or re.search(r'\S {2,}\S',line):return re.split(r'\t+| {2,}',line.strip())
    return line.split()


def _rows(text):
    lines=list(re.finditer(r'[^\n]+',text))
    for index,line in enumerate(lines):
        raw=line.group().strip()
        pair=re.fullmatch(r'([^:\n]{1,100}):\s*('+_NUMBER+r')',raw)
        if pair and any(c.isalpha() for c in pair[1]):
            yield {'label':pair[1].strip(),'cells':[(pair[1].strip(),pair[2])],
                   'start':line.start(),'end':line.end(),'row_start':line.start()}
        if index+1<len(lines) and re.fullmatch(r'[^\W\d_]+(?:[ \t-]+[^\W\d_]+){0,4}:?',raw):
            value_line=lines[index+1]
            value=value_line.group().strip()
            if re.fullmatch(_NUMBER,value):
                label=raw.rstrip(':')
                yield {'label':label,'cells':[(label,value)],'start':line.start(),
                       'end':value_line.end(),'row_start':line.start(),'standalone':True}
        headers=_cells(raw)
        if not 2<=len(headers)<=12 or any(not h or not any(c.isalpha() for c in h) or re.fullmatch(_NUMBER,h) for h in headers):continue
        count=len(headers)-1
        pattern=re.compile(r'(.+?)\s+'+r'\s+'.join('('+_NUMBER+')' for _ in range(count))+r'\s*')
        for row in lines[index+1:index+33]:
            row_text=row.group().strip()
            if re.fullmatch(r'[\s|:+\-]+',row_text):continue
            if '|' in row_text or '\t' in row_text or re.search(r'\S {2,}\S',row_text):
                cells=_cells(row_text)
                if len(cells)==len(headers) and all(re.fullmatch(_NUMBER,value) for value in cells[1:]):
                    label,values=cells[0],cells[1:]
                else:
                    match=pattern.fullmatch(row_text)
                    if not match:break
                    label,values=match[1],list(match.groups()[1:])
            else:
                match=pattern.fullmatch(row_text)
                if not match:break
                label,values=match[1],list(match.groups()[1:])
            if not any(c.isalpha() for c in label):break
            yield {'label':label,'cells':list(zip(headers[1:],values)),
                   'start':line.start(),'end':row.end(),'row_start':row.start()}


def _sentence_label(label):
    # Keep abbreviations/units, while turning report headings into ordinary words.
    parts=re.split(r'(\s+|-)',label.strip())
    words=[part if part.isupper() or any(c.isupper() for c in part[1:]) else part.lower() for part in parts]
    text=re.sub(r'(?<=[a-z])-(?=[a-z])',' ',''.join(words))
    if text in {'observed','normalized','adjusted','measured','estimated','expected','predicted','reported'}:text+=' value'
    return text


def _fact_sentence(cells,question):
    determiner='your' if re.search(r'\b(?:my|me|I)\b',question,re.I) else 'the'
    clauses=[f'{determiner} {_sentence_label(label)} is **{value}**' for label,value in cells]
    if len(clauses)==1:body=clauses[0]
    elif len(clauses)==2:body=' and '.join(clauses)
    else:body=', '.join(clauses[:-1])+', and '+clauses[-1]
    return body[0].upper()+body[1:]+'.'


def _find_fact(question,hits,requested,context):
    """Find a single unambiguous field or a header-aligned row."""
    candidates=[];seen=set()
    context_phrase=' '+' '.join(context)+' '
    context_numbers={word for word in context if word[0].isdigit()}
    for hit in hits:
        text=hit.get('text') or ''
        document_terms=' '+' '.join(_sequence(text+' '+(hit.get('name') or '')))+' '
        if context and context_phrase not in document_terms:continue
        for row in _rows(text):
            label_terms=_tokens(row['label'])
            if row.get('standalone') and requested!=label_terms:continue
            row_numbers={word for word in label_terms if word[0].isdigit()}
            if context_numbers and row_numbers and not context_numbers<=row_numbers:continue
            column_terms=[_tokens(label) for label,_ in row['cells']]
            available=label_terms|set().union(*column_terms)
            if not requested<=available:continue
            specific=[index for index,terms in enumerate(column_terms) if (terms-label_terms-set().union(*(other for j,other in enumerate(column_terms) if j!=index)))&requested]
            if specific:
                uncovered=requested-label_terms-set().union(*(column_terms[index] for index in specific))
                specific=sorted(set(specific)|{index for index,terms in enumerate(column_terms) if terms&uncovered})
            selected=[row['cells'][index] for index in specific] if specific else row['cells']
            key=(hit.get('path'),row['label'],tuple(selected))
            if key in seen:continue
            seen.add(key)
            score=len(requested&label_terms)
            candidates.append((score,hit,row,selected))
    if not candidates:return None
    best=max(item[0] for item in candidates)
    candidates=[item for item in candidates if item[0]==best]
    if len({tuple(item[3]) for item in candidates})!=1:return None
    _,hit,row,cells=candidates[0]
    proof=evidence_item(hit,(hit.get('text') or '')[row['start']:row['end']],start=row['start'],end=row['end'])
    answer=_fact_sentence(cells,question)
    claim={'claim_id':identity(['header_aligned_fact',proof['evidence_id'],cells]),'kind':'extracted',
           'method':'labelled_numeric_field_or_row','text':answer,'row_label':row['label'],
           'field':cells[0][0] if len(cells)==1 else row['label'],
           'value':cells[0][1] if len(cells)==1 else dict(cells),
           'values':[{'label':label,'value':value} for label,value in cells],
           'evidence_ids':[proof['evidence_id']],'source_ids':[proof['source_id']]}
    return {'answer':answer,'claims':[claim],'evidence':[proof],'sources':source_cards([proof]),
            'abstained':False,'grounding':{'valid':True,'mode':'labelled_numeric_fact','inferred':False}}


def numeric_fact_answer(question,hits):
    """Resolve each explicitly requested measure within its document context."""
    from local_rag.content_inspect import _requested_source_hits

    fields,context=_request(question)
    if not fields:
        return None
    hits=_requested_source_hits(question,hits)
    if 'and' not in fields or not context:
        return _find_fact(question,hits,set(fields),context)

    measures=[part.split() for part in ' '.join(fields).split(' and ')]
    if not 2<=len(measures)<=4 or any(not part for part in measures):
        return None
    found=[]
    missing=[]
    for measure in measures:
        result=_find_fact(question,hits,set(measure),context)
        if result and len(result['claims'][0]['values'])==1:
            found.append(result)
        else:
            missing.append(' '.join(measure))
    if not found or len({result['sources'][0]['source_id'] for result in found})!=1:
        return None
    claims=list({claim['claim_id']:claim for result in found for claim in result['claims']}.values())
    evidence=list({item['evidence_id']:item for result in found for item in result['evidence']}.values())
    cells=[(entry['label'],entry['value']) for claim in claims for entry in claim['values']]
    answer=_fact_sentence(cells,question)
    if missing:
        answer+=f" I couldn’t verify the {' or '.join(missing)}."
    return {**found[0],'answer':answer,'claims':claims,'evidence':evidence,
            'sources':source_cards(evidence),'answer_incomplete':bool(missing)}


def indexed_fact_answer(question,allowed_paths,*,max_files=32,max_chars=120000):
    """Inspect a small explicit scope before top-k ranking can hide the wanted fact."""
    if allowed_paths is None or not 0<len(allowed_paths)<=max_files:return None
    import json
    from pathlib import Path
    from local_rag import store
    from local_rag.chunking import indexed_body
    from local_rag.content_inspect import _passport_number_answer
    from local_rag.credential_answers import is_major_question, major_answer
    with store.connect() as conn:
        files=conn.execute("SELECT f.path,f.name,f.kind,f.source_uid,f.mtime_ns,f.warning,SUM(LENGTH(c.text)) AS text_chars FROM files f LEFT JOIN chunks c ON c.path=f.path WHERE f.path IN (SELECT value FROM json_each(?)) AND COALESCE(f.status,'active')!='missing' GROUP BY f.path ORDER BY f.path",(json.dumps(sorted(allowed_paths)),)).fetchall()
        if sum(file['text_chars'] or 0 for file in files)>max_chars:return None
        hits=[]
        for file in files:
            try:
                path=Path(file['path'])
                if path.resolve()!=path or not path.is_file():continue
                if file['mtime_ns'] is not None and path.stat().st_mtime_ns!=file['mtime_ns']:continue
            except (OSError,RuntimeError):continue
            chunks=conn.execute('SELECT ordinal,text FROM chunks WHERE path=? ORDER BY ordinal',(file['path'],)).fetchall()
            parts=[];segments=[];offset=0
            for chunk in chunks:
                text=indexed_body(chunk['text'] or '',file['name'],file['kind'],file['warning'] or '')
                if not text.strip():continue
                parts.append(text)
                segments.append({'ordinal':chunk['ordinal'],'start':offset,'end':offset+len(text)});offset+=len(text)+1
            hits.append({**dict(file),'text':'\n'.join(parts),'ordinal':None,'text_segments':segments,'text_origin':'joined_indexed_chunks'})
    if is_major_question(question):
        return major_answer(question,hits)
    return _passport_number_answer(question,hits) or numeric_fact_answer(question,hits)
