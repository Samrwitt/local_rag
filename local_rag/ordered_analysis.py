"""Deterministic ordered records and inconsistency candidates, with full provenance."""
from __future__ import annotations
from collections import defaultdict
from datetime import date,datetime,timezone
from decimal import Decimal,localcontext
import json
import re
from local_rag.grounding import evidence_item,identity
from local_rag.record_filters import matches_filters


def position(raw,parse_number):
    raw=str(raw or '').strip()
    if not raw:raise ValueError('missing')
    try:
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}',raw):
            value=date.fromisoformat(raw)
            return Decimal(value.toordinal()),'day','calendar_date'
        if re.match(r'^\d{4}-\d{2}-\d{2}[T ]',raw):
            value=datetime.fromisoformat(raw.replace('Z','+00:00'))
            basis='local_datetime' if value.tzinfo is None else 'utc_datetime'
            if value.tzinfo is not None:value=value.astimezone(timezone.utc)
            with localcontext() as context:
                context.prec=256
                seconds=Decimal(value.hour*3600+value.minute*60+value.second)+Decimal(value.microsecond)/1000000
                return Decimal(value.toordinal())+seconds/86400,'day',basis
    except ValueError:
        raise ValueError('invalid')
    value,unit,error=parse_number(raw)
    if error:raise ValueError('invalid')
    return value,unit,'numeric_column'


def analyze_ordered(plan,*,allowed_paths=None,cancelled=None):
    from local_rag.collection_analysis import select_files,_table,_column,number,normalized
    if plan.operation in {'trend','timeline'} and not plan.date_field:raise ValueError('Choose an ordering/date column')
    if plan.operation!='timeline' and not plan.field:raise ValueError('Choose a value column')
    if plan.operation=='inconsistency' and not plan.record_keys:raise ValueError('Choose record keys defining the same entity')
    files=select_files(allowed_paths=allowed_paths,folder=plan.folder)
    coverage={'selected_files':len(files),'processed_files':0,'duplicate_files':[],'excluded_files':[],
              'rows_seen':0,'valid_values':0,'missing_values':0,'invalid_values':0,'invalid_dates':0,
              'duplicate_records':0,'conflicting_records':0,'unknown_filter_rows':0,'filtered_rows':0,
              'cache_hits':0,'cancelled':False,'insufficient_groups':0,'incomparable_axes':0}
    groups=defaultdict(list);sources=[];seen_files={};seen_records={}
    for file in files:
        path=file['path']
        if cancelled and cancelled():coverage['cancelled']=True;break
        try:
            if file.get('status') in {'missing','error','discovered'}:raise ValueError('File is not currently readable/indexed')
            digest,records,cached=_table(path,plan.header_row,plan.sheet);coverage['cache_hits']+=int(cached)
            if digest in seen_files:
                coverage['duplicate_files'].append({'path':path,'duplicate_of':seen_files[digest]});continue
            seen_files[digest]=path
            required=[value for value in [plan.field,plan.date_field,*plan.group_by,*plan.record_keys,*(rule.field for rule in plan.filters)] if value]
            if records and any(_column(records[0]['values'],field) is None for field in required):raise ValueError('A requested column is missing')
            for record in records:
                if cancelled and cancelled():coverage['cancelled']=True;break
                coverage['rows_seen']+=1;cells=record['values']
                keep=matches_filters(cells,plan.filters,plan.filter_mode,number)
                if keep is None:coverage['unknown_filter_rows']+=1;continue
                if not keep:coverage['filtered_rows']+=1;continue
                keys=tuple(str(_column(cells,key) or '') for key in plan.record_keys)
                if any(not value.strip() for value in keys):coverage['missing_values']+=1;continue
                if plan.record_keys:
                    key=(keys,identity(cells)) if plan.operation=='inconsistency' else keys
                    if key in seen_records:
                        coverage['duplicate_records']+=1
                        if seen_records[key]!=cells:coverage['conflicting_records']+=1
                        continue
                    seen_records[key]=cells
                raw=_column(cells,plan.field) if plan.field else json.dumps(cells,ensure_ascii=False,sort_keys=True)
                if raw is None or not str(raw).strip():coverage['missing_values']+=1;continue
                group=tuple(str(_column(cells,field) or '(missing)') for field in plan.group_by)
                units=tuple((normalized(key),str(value)) for key,value in cells.items() if normalized(key) in {'currency','unit','units'} and str(value).strip())
                value,unit,error=number(str(raw)) if plan.operation=='trend' else (None,'',None)
                if error:coverage[error+'_values']+=1;continue
                axis=Decimal(0);axis_unit='';basis=''
                if plan.operation in {'trend','timeline'}:
                    try:axis,axis_unit,basis=position(_column(cells,plan.date_field),number)
                    except ValueError as exc:
                        if str(exc)=='missing':coverage['missing_values']+=1
                        else:coverage['invalid_dates']+=1
                        continue
                anchor=record.get('field_anchors',{}).get(plan.field,record['anchor'])
                source={'path':path,'source_uid':file.get('source_uid'),'name':file['name'],'anchor':anchor,'kind':file['kind'],'field':plan.field,
                        'value':str(raw),'record_digest':identity(cells),'source_type':'document'}
                proof=evidence_item(source,str(raw));source.update(proof)
                source['record_values']={field:_column(cells,field) for field in dict.fromkeys(required)}
                sources.append(source);coverage['valid_values']+=1
                group_key=(keys+group if plan.operation=='inconsistency' else group,unit,units,axis_unit,basis)
                groups[group_key].append({'position':axis,'raw_position':str(_column(cells,plan.date_field)) if plan.date_field else None,
                                          'value':value,'raw_value':str(raw),'evidence_id':proof['evidence_id']})
            coverage['processed_files']+=1
        except Exception as exc:
            coverage['excluded_files'].append({'path':path,'reason':f'{type(exc).__name__}: {exc}'})
    results=[]
    with localcontext() as context:
        context.prec=256
        for (group,unit,units,axis_unit,basis),rows in sorted(groups.items()):
            refs=[row['evidence_id'] for row in rows]
            result={'group':list(group),'unit':unit,'unit_columns':dict(units),'evidence_ids':refs,'method':plan.operation,'count':len(rows)}
            if plan.operation=='timeline':
                result.update(axis_unit=axis_unit or plan.date_field,axis_basis=basis,
                              events=[{'position':row['raw_position'],'value':row['raw_value'],'evidence_ids':[row['evidence_id']]} for row in sorted(rows,key=lambda row:row['position'])])
            elif plan.operation=='trend':
                origin=min(row['position'] for row in rows);n=Decimal(len(rows))
                mean_x=sum((row['position']-origin for row in rows),Decimal(0))/n
                mean_y=sum((row['value'] for row in rows),Decimal(0))/n
                denominator=sum(((row['position']-origin-mean_x)**2 for row in rows),Decimal(0))
                if len(rows)<2 or denominator==0:
                    coverage['insufficient_groups']+=1;result.update(slope=None,direction=None,reason='At least two distinct positions are required')
                else:
                    slope=sum(((row['position']-origin-mean_x)*(row['value']-mean_y) for row in rows),Decimal(0))/denominator
                    result.update(slope=str(slope),direction='positive' if slope>0 else ('negative' if slope<0 else 'flat'),
                                  intercept_at_origin=str(mean_y-slope*mean_x),axis_origin=str(origin),axis_unit=axis_unit or plan.date_field,axis_basis=basis)
            else:
                distinct=defaultdict(list)
                for row in rows:
                    numeric,numeric_unit,error=number(row['raw_value'])
                    canonical=('number',str(numeric.normalize()),numeric_unit) if error is None else ('text',row['raw_value'])
                    distinct[canonical].append(row)
                if len(distinct)<2:continue
                result['differing_values']=[{'value':rows[0]['raw_value'],'evidence_ids':[row['evidence_id'] for row in rows]} for rows in distinct.values()]
                result['candidate_only']=True
            results.append(result)
    if plan.operation=='inconsistency' and not results:
        results=[{'inconsistency_count':0,'checked_keys':len(groups),'evidence_ids':[item['evidence_id'] for item in sources],'method':plan.operation}]
    if plan.operation in {'trend','timeline'}:
        coverage['incomparable_axes']=max(0,len({(key[3],key[4]) for key in groups})-1)
    complete=not any(coverage[field] for field in ('excluded_files','missing_values','invalid_values','invalid_dates','conflicting_records','unknown_filter_rows','cancelled','insufficient_groups','incomparable_axes'))
    answer=f"{plan.operation.capitalize()} of {plan.field or 'records'}:"
    for result in results:
        label=', '.join(result.get('group',[])) or 'All records'
        if plan.operation=='trend':answer+=f"\n• {label}: slope {result.get('slope')} per {result.get('axis_unit',plan.date_field)} ({result.get('direction') or result.get('reason')}); {result['count']} records."
        elif plan.operation=='timeline':
            answer+='\n'+label+':\n'+'\n'.join(f"• {event['position']}: {event['value']}" for event in result['events'])
        elif 'inconsistency_count' in result:answer+='\nNo differing recorded values found for the selected key and field.'
        else:answer+='\n• '+label+': '+', '.join(value['value'] for value in result['differing_values'])
    if plan.operation=='trend':answer+='\nThis is a least-squares fit to observed records; it does not establish cause or statistical significance.'
    if plan.operation=='inconsistency':answer+='\nDiffering records are candidates for review; dates, versions or legitimate changes may explain them.'
    answer+=f"\nCoverage: {coverage['processed_files']}/{coverage['selected_files']} files; {coverage['rows_seen']} rows; {coverage['filtered_rows']} filtered out."
    if coverage['incomparable_axes']:answer+=' Different ordering formats/units were kept separate.'
    if not complete:answer+=' Some data was missing, invalid, excluded, conflicting or incomplete.'
    return {'answer':answer,'results':results,'sources':sources,'coverage':coverage,'complete':complete,'calculated':True,'plan':plan.model_dump(),'rounding':'Decimal, 256 significant digits; repeating divisions may be rounded'}
