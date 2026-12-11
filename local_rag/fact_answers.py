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
    return _tokens(parts[0]),_sequence(parts[1]) if len(parts)>1 else []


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


def numeric_fact_answer(question,hits):
    """Return one answer only when field, context and measure alignment are clear."""
    from local_rag.content_inspect import _requested_source_hits
    requested,context=_request(question)
    if not requested:return None
    candidates=[];seen=set()
    for hit in _requested_source_hits(question,hits):
        text=hit.get('text') or ''
        document_terms=' '+' '.join(_sequence(text+' '+(hit.get('name') or '')))+' '
        if context and (' '+' '.join(context)+' ') not in document_terms:continue
        for row in _rows(text):
            label_terms=_tokens(row['label'])
            context_numbers={word for word in context if word[0].isdigit()}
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
    if len(cells)==1:
        answer=f'{cells[0][0]}: **{cells[0][1]}**.'
    else:
        answer=row['label']+': '+', '.join(f'**{value}** ({label})' for label,value in cells)+'.'
    claim={'claim_id':identity(['header_aligned_fact',proof['evidence_id'],cells]),'kind':'extracted',
           'method':'labelled_numeric_field_or_row','text':answer,'row_label':row['label'],
           'field':cells[0][0] if len(cells)==1 else row['label'],
           'value':cells[0][1] if len(cells)==1 else dict(cells),
           'values':[{'label':label,'value':value} for label,value in cells],
           'evidence_ids':[proof['evidence_id']],'source_ids':[proof['source_id']]}
    return {'answer':answer,'claims':[claim],'evidence':[proof],'sources':source_cards([proof]),
            'abstained':False,'grounding':{'valid':True,'mode':'labelled_numeric_fact','inferred':False}}
