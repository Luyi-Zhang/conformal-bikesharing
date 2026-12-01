"""Deterministic, lossless audit of the London hourly bike-sharing CSV."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

COLUMNS = ('timestamp','cnt','t1','t2','hum','wind_speed','weather_code','is_holiday','is_weekend','season')
NUMERIC = COLUMNS[1:]
CODES = {'weather_code': {1,2,3,4,7,10,26,94}, 'season': {0,1,2,3}, 'is_holiday': {0,1}, 'is_weekend': {0,1}}
START_CAL = datetime(2016,3,17)
START_TEST = datetime(2016,8,10)
TZ = 'unknown (naive source timestamps; no physical-hour inference)'
LOG_FIELDS = ['rule_id','source_row_id','raw_timestamp','parsed_timestamp','field','issue_type','original_value','new_value','action','reason','evidence','rule_version','partition','resolution_status']
FLAG_FIELDS = ['source_row_id','timestamp','field','value','flag','basis','status','partition']
GAP_FIELDS = ['before','after','expected_interval_hours','apparent_missing_hours','possibly_dst','status','evidence']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_csv(path, fields, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def partition(dt):
    if dt is None: return 'unassigned'
    return 'development' if dt<START_CAL else ('calibration' if dt<START_TEST else 'test')

def audit(source, root, strict_schema=True):
    source=Path(source);root=Path(root); output=root/'results/eda';output.mkdir(parents=True,exist_ok=True)
    original_hash=sha(source)
    with source.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        if strict_schema and tuple(columns or ())!=COLUMNS: raise ValueError(f'Schema mismatch: {columns}')
        raw=list(reader)
    items=[]; log=[]; flags=[]; missing=[]; excluded=[]; invalid=Counter(); cells=Counter()
    for index, r in enumerate(raw,2):
        item={'source_row_id': index, 'raw_timestamp': r.get('timestamp','')}
        txt=(r.get('timestamp') or '').strip()
        try: dt=datetime.strptime(txt,'%Y-%m-%d %H:%M:%S')
        except ValueError: dt=None
        item['dt']=dt; item['partition']=partition(dt)
        if dt is None:
            excluded.append(item)
            log.append(dict(rule_id='T01',source_row_id=index,raw_timestamp=txt,parsed_timestamp='',field='timestamp',issue_type='unparseable_timestamp',original_value=txt,new_value='',action='excluded_from_time_index',reason='Cannot assign a reliable temporal order',evidence='Exact %Y-%m-%d %H:%M:%S parse failed',rule_version='1',partition='unassigned',resolution_status='unresolved'))
        elif dt.minute or dt.second:
            flags.append(dict(source_row_id=index,timestamp=txt,field='timestamp',value=txt,flag='not_hour_aligned',basis='Source timestamp has nonzero minute or second',status='unresolved',partition=partition(dt)))
        for col in NUMERIC:
            val=r.get(col,''); cells[col]+=1
            if val is None or not val.strip():
                parsed=None; invalid[(col,'blank')]+=1
            else:
                try: parsed=float(val)
                except ValueError: parsed=None;invalid[(col,'parse_failure')]+=1
                else:
                    if not math.isfinite(parsed): parsed=None;invalid[(col,'non_finite')]+=1
            item[col]=parsed
            bad=None
            if parsed is not None:
                if col=='cnt' and (parsed<0 or not parsed.is_integer()): bad='invalid_count'
                elif col=='hum' and not 0<=parsed<=100: bad='humidity_outside_percent_range'
                elif col=='wind_speed' and parsed<0: bad='negative_wind_speed'
                elif col in CODES and (not parsed.is_integer() or int(parsed) not in CODES[col]): bad='unknown_category'
            if bad:
                invalid[(col,bad)]+=1
                flags.append(dict(source_row_id=index,timestamp=txt,field=col,value=val,flag=bad,basis='Publisher metadata or physical domain constraint',status='unresolved_retained',partition=partition(dt)))
            if parsed is None:
                missing.append(dict(source_row_id=index,timestamp=txt,field=col,raw_value=val,missing_type='blank' if not (val or '').strip() else 'conversion_failure',partition=partition(dt)))
                log.append(dict(rule_id='V01',source_row_id=index,raw_timestamp=txt,parsed_timestamp=dt.isoformat(' ') if dt else '',field=col,issue_type=missing[-1]['missing_type'],original_value=val,new_value='',action='retained_as_missing',reason='No independent evidence supports imputation',evidence='Raw token and numeric parser',rule_version='1',partition=partition(dt),resolution_status='unresolved'))
        items.append(item)
    ordered=sorted((x for x in items if x['dt'] is not None),key=lambda x:(x['dt'],x['source_row_id']))
    timestamps=Counter(x['dt'] for x in ordered); raw_timestamps=Counter(x['raw_timestamp'] for x in items)
    row_signatures=Counter(tuple(raw[i].get(c) for c in COLUMNS) for i in range(len(raw)))
    duplicates=[]
    for x in items:
        kinds=[]
        if row_signatures[tuple(raw[x['source_row_id']-2].get(c) for c in COLUMNS)]>1: kinds.append('identical_row')
        if raw_timestamps[x['raw_timestamp']]>1: kinds.append('raw_timestamp_duplicate')
        if x['dt'] is not None and timestamps[x['dt']]>1: kinds.append('parsed_timestamp_duplicate')
        if kinds: duplicates.append(dict(source_row_id=x['source_row_id'],timestamp=x['raw_timestamp'],kinds=';'.join(kinds),status='unresolved_retained',possibly_dst='unknown; source timezone unverified'))
    gaps=[]
    for a,b in zip(ordered,ordered[1:]):
        delta=(b['dt']-a['dt']).total_seconds()/3600
        if delta!=1:
            gaps.append(dict(before=a['dt'].isoformat(' '),after=b['dt'].isoformat(' '),expected_interval_hours=1,apparent_missing_hours=max(0,int(delta)-1) if delta.is_integer() else '',possibly_dst='possible' if a['dt'].month in (3,10) or b['dt'].month in (3,10) else 'unknown',status='candidate_naive_gap_unresolved',evidence='Naive timestamp difference; timezone and original collection continuity unverified'))
    for x in ordered:
        dt=x['dt']; x['timestamp']=dt.isoformat(' ')
        x['hour']=dt.hour;x['day_of_week']=dt.weekday();x['month']=dt.month;x['year']=dt.year;x['date']=dt.date().isoformat()
        if x['is_weekend'] is not None and x['is_weekend'] in (0,1) and int(x['is_weekend'])!=int(dt.weekday()>=5):
            flags.append(dict(source_row_id=x['source_row_id'],timestamp=x['timestamp'],field='is_weekend',value=x['is_weekend'],flag='calendar_mismatch',basis='Naive recorded date; timezone unverified',status='unresolved_retained',partition=x['partition']))
    # Diagnostic thresholds are learned strictly from development and never filter labels.
    development_counts=sorted(x['cnt'] for x in ordered if x['partition']=='development' and x['cnt'] is not None and x['cnt']>=0 and x['cnt'].is_integer())
    def percentile(values,p):
        if not values:return None
        z=(len(values)-1)*p;i=int(z);return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(z-i)
    q1=percentile(development_counts,.25);q3=percentile(development_counts,.75)
    upper=q3+1.5*(q3-q1) if q1 is not None else None
    for x in ordered:
        if x['partition']!='development' or x['cnt'] is None:continue
        if x['cnt']==0 or (upper is not None and x['cnt']>upper):
            basis='A valid zero; DST-adjacent recorded hour warrants source verification' if x['cnt']==0 else f'Development-only upper Tukey fence {upper:g}; diagnostic, not deletion'
            flags.append(dict(source_row_id=x['source_row_id'],timestamp=x['timestamp'],field='cnt',value=x['cnt'],flag='zero_demand_review' if x['cnt']==0 else 'high_demand_diagnostic',basis=basis,status='retained_unverified',partition=x['partition']))
    (output/'diagnostic_rules.json').write_text(json.dumps(dict(scope='development',q1=q1,q3=q3,upper_tukey_fence=upper,action='flag only; never used for removal or as a model feature'),indent=2)+'\n')
    fields=list(COLUMNS)+['hour','day_of_week','month','year','date']
    processed=root/'data/processed/london_cleaned.csv'
    write_csv(processed,fields,ordered)
    write_csv(output/'missingness.csv',['source_row_id','timestamp','field','raw_value','missing_type','partition'],missing)
    write_csv(output/'timestamp_gaps.csv',GAP_FIELDS,gaps)
    write_csv(output/'duplicate_records.csv',['source_row_id','timestamp','kinds','status','possibly_dst'],duplicates)
    write_csv(output/'flagged_observations.csv',FLAG_FIELDS,flags)
    write_csv(output/'cleaning_log.csv',LOG_FIELDS,log)
    write_csv(output/'isolated_rows.csv',['source_row_id','raw_timestamp','partition'],excluded)
    write_csv(output/'source_row_map.csv',['source_row_id','timestamp','partition'],[dict(source_row_id=x['source_row_id'],timestamp=x['timestamp'],partition=x['partition']) for x in ordered])
    counts=Counter(x['partition'] for x in ordered); labels=Counter(x['partition'] for x in ordered if x['cnt'] is not None and x['cnt']>=0 and x['cnt'].is_integer())
    bounds=[('development',ordered[0]['dt'] if ordered else None,START_CAL),('calibration',START_CAL,START_TEST),('test',START_TEST,ordered[-1]['dt']+timedelta(hours=1) if ordered else None)]
    manifest=dict(source_sha256=original_hash,source_bytes=source.stat().st_size,time_basis=TZ,split_basis='60/20/20 elapsed time, rounded down to full calendar days before outcome EDA',provisional=True,intervals=[dict(name=n,start=a.isoformat(' ') if a else None,end_exclusive=b.isoformat(' ') if b else None,records=counts[n],usable_labels=labels[n]) for n,a,b in bounds],overlap=False,prior_test_exposure='Unknown; earlier project EDA may have inspected full data. Do not claim a pristine blind test.',constraints={'development':'EDA and model selection','calibration':'formal calibration only; no tuning','test':'structural checks and final one-time evaluation only'})
    (output/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    quality=dict(input_rows=len(raw),output_rows=len(ordered),isolated_rows=len(excluded),corrected_rows=0,excluded_rows=len(excluded),retained_flag_events=len(flags),missing_cell_events=len(missing),duplicate_rows=len(duplicates),naive_gap_events=len(gaps),apparent_missing_hours=sum(int(g['apparent_missing_hours']) for g in gaps if g['apparent_missing_hours']!=''),invalid_counts={f'{k[0]}:{k[1]}':v for k,v in sorted(invalid.items())},raw_sha256=original_hash,processed_sha256=sha(processed),time_basis=TZ,source_order_descents=sum(a['dt']>b['dt'] for a,b in zip(items,items[1:]) if a['dt'] and b['dt']))
    (output/'data_quality_summary.json').write_text(json.dumps(quality,indent=2)+'\n')
    validation=dict(schema_matches=tuple(columns or ())==COLUMNS,row_reconciliation=len(raw)==len(ordered)+len(excluded),source_unchanged=sha(source)==original_hash,processed_sorted=all(a['dt']<=b['dt'] for a,b in zip(ordered,ordered[1:])),timestamp_unique_naive=all(v==1 for v in timestamps.values()),labels_unchanged=all(x['cnt']==float(raw[x['source_row_id']-2]['cnt']) for x in ordered if x['cnt'] is not None),split_ordered=all(a['end_exclusive']<=b['start'] for a,b in zip(manifest['intervals'],manifest['intervals'][1:])),csv_roundtrip=False)
    with processed.open(newline='') as f: rr=list(csv.DictReader(f))
    validation['csv_roundtrip']=len(rr)==len(ordered) and all(rr[i]['timestamp']==x['timestamp'] and (rr[i]['cnt']=='' if x['cnt'] is None else float(rr[i]['cnt'])==x['cnt']) for i,x in enumerate(ordered))
    (output/'validation_report.json').write_text(json.dumps(validation,indent=2)+'\n')
    return ordered,quality,manifest,validation
