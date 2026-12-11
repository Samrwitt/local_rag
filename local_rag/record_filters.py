"""Validated predicates with three-valued handling of missing/unreadable data."""
import operator
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class RecordFilter(BaseModel):
    model_config=ConfigDict(extra='forbid')
    field:str=Field(min_length=1,max_length=256)
    op:Literal['eq','ne','contains','gt','ge','lt','le','num_eq','before','after','year']='eq'
    value:str=Field(max_length=256)


def _cell(cells, field):
    matches=[value for key,value in cells.items() if key.strip().casefold()==field.strip().casefold()]
    return matches[0] if len(matches)==1 else None


def matches_filters(cells, filters, mode, parse_number):
    decisions=[]
    for rule in filters:
        raw=_cell(cells,rule.field)
        if raw is None or str(raw).strip()=='':
            decisions.append(None);continue
        raw=str(raw).strip()
        if rule.op in {'eq','ne','contains'}:
            test={'eq':lambda:raw==rule.value,'ne':lambda:raw!=rule.value,
                  'contains':lambda:rule.value.casefold() in raw.casefold()}[rule.op]()
        elif rule.op=='year':
            try:
                year=int(raw) if raw.isdigit() and len(raw)==4 else datetime.fromisoformat(raw.replace('Z','+00:00')).year
                test=year==int(rule.value)
            except (ValueError,TypeError):test=None
        elif rule.op in {'before','after'}:
            try:
                left=datetime.fromisoformat(raw.replace('Z','+00:00'))
                right=datetime.fromisoformat(rule.value.replace('Z','+00:00'))
                if len(rule.value)==10:left,right=left.date(),right.date()
                test=left<right if rule.op=='before' else left>right
            except (ValueError,TypeError):test=None
        else:
            left,unit,error=parse_number(raw);right,other_unit,other_error=parse_number(rule.value)
            if error or other_error or (other_unit and unit!=other_unit):test=None
            else:test={'gt':operator.gt,'ge':operator.ge,'lt':operator.lt,'le':operator.le,'num_eq':operator.eq}[rule.op](left,right)
        decisions.append(test)
    if not decisions:return True
    if mode=='all':return False if False in decisions else (None if None in decisions else True)
    return True if True in decisions else (None if None in decisions else False)
