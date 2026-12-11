"""Domain-independent labeled comparison and bounded extractive summaries.

These methods preserve source wording. They do not infer causes, resolve conflicts,
convert units, or certify semantic completeness of a compressed summary.
"""
from __future__ import annotations
from collections import Counter
import math
import re
from local_rag.grounding import evidence_item,passages,render_selection,identity
from local_rag.preprocess import prepare_query


def normalized(text):
    return re.sub(r'[^\w]+',' ',text.casefold()).strip()


def compare_labeled_evidence(question,hits):
    """Match requested attributes against actual labels, not a domain dictionary."""
    text=normalized(prepare_query(question).normalized)
    labeled=[]
    for hit in hits:
        for match in re.finditer(r'^\s*(?:Slide \d+:[ \t]*)?([^:\n]{2,80}):[ \t]*([^\r\n]+)',hit.get('text') or '',re.M):
            label,value=match[1].strip(),match[2].strip()
            if not any(char.isalpha() for char in label) or not value:continue
            quote=match[0].strip();start=match.start()+len(match[0])-len(match[0].lstrip())
            labeled.append((label,value,evidence_item(hit,quote,start=start,end=start+len(quote))))
    canonical={}
    for label,_,_ in labeled:canonical.setdefault(normalized(label),label)
    keys={key for key in canonical if re.search(r'\b'+re.escape(key)+r's?\b',text)}
    keys={key for key in keys if not any(key!=other and key in other for other in keys)}
    fields={canonical[key] for key in keys}
    if not fields:return None
    selected=[(label,value,item) for label,value,item in labeled if normalized(label) in keys]
    evidence=[item for _,_,item in selected]
    result=render_selection({'answerable':bool(evidence),'evidence_ids':list(dict.fromkeys(item['evidence_id'] for item in evidence))},evidence)
    all_sources={evidence_item(hit,'')['source_id'] for hit in hits if hit.get('path')}
    missing=[]
    for source in all_sources:
        for field in fields:
            values=[value for label,value,item in selected if normalized(label)==normalized(field) and item['source_id']==source]
            if not values:missing.append({'source_id':source,'field':field,'reason':'not stated'})
            elif len(set(values))>1:missing.append({'source_id':source,'field':field,'reason':'multiple differing values; specify record or section'})
    result['comparison_fields']=sorted(fields)
    result['missing_attributes']=missing
    result['grounding']['mode']='deterministic_labeled_comparison'
    result['grounding']['all_supplied_passages_examined']=True
    result['answer']='Comparison of the stated attributes:\n'+result['answer']
    if missing:
        result['answer_incomplete']=True
        result['answer']+='\nSome requested attributes are missing or ambiguous; no value was inferred for them.'
    return result


_STOP={'the','and','this','that','with','from','were','have','has','for','are','was','not','but','into','their','these','will','all','its','can','our','you'}


def summarize_evidence(question,hits,*,word_budget=300):
    """Score every supplied passage; select distinct, attributed source sentences."""
    evidence=passages(hits)
    if not evidence:return None
    tokens={item['evidence_id']:[word for word in re.findall(r'\w{3,}',item['quote'].casefold()) if word not in _STOP] for item in evidence}
    frequency=Counter(word for words in tokens.values() for word in set(words))
    query={word for word in re.findall(r'\w{3,}',prepare_query(question).normalized) if word not in _STOP}
    by_source={}
    for item in evidence:by_source.setdefault(item['source_id'],[]).append(item)
    def score(item):
        words=tokens[item['evidence_id']]
        if not words:return 0
        return (sum(math.log1p(frequency[word]) for word in set(words))+3*len(query & set(words)))/math.sqrt(len(words))
    selected=[];remaining=word_budget
    # Preserve document coverage before using the remaining sentence budget.
    for items in by_source.values():
        best=max(items,key=score);length=len(best['quote'].split())
        if length<=remaining:selected.append(best);remaining-=length
    candidates=sorted(evidence,key=score,reverse=True)
    seen={item['evidence_id'] for item in selected}
    for item in candidates:
        length=len(item['quote'].split())
        if item['evidence_id'] not in seen and length<=remaining:
            selected.append(item);seen.add(item['evidence_id']);remaining-=length
    # Retain original order inside each source, not ranking order.
    chosen={item['evidence_id'] for item in selected}
    ids=[item['evidence_id'] for item in evidence if item['evidence_id'] in chosen]
    result=render_selection({'answerable':bool(ids),'evidence_ids':ids},evidence)
    covered={item['source_id'] for item in selected}
    result['summary_method']='extractive_sentence_selection'
    result['grounding'].update(mode='extractive_summary',all_supplied_passages_examined=True,semantic_completeness_verified=False)
    result['evidence_coverage']={'available_passages':len(evidence),'scored_passages':len(evidence),'selected_passages':len(ids),
                                'available_files':len(by_source),'represented_files':len(covered),'word_budget':word_budget}
    result['answer']='Source-grounded summary (original wording):\n'+result['answer']
    if len(covered)<len(by_source):
        result['answer_incomplete']=True
        result['answer']+='\nThe summary budget could not include every selected document.'
    return result
