import datetime as dt
from pathlib import Path as P
import hashlib,json,csv,io,zipfile,os,collections
w=P(__file__).resolve().parents[1]
root=w.parent
p=json.loads((w/'progress.json').read_text())
assert p['finished_sessions']==630 and p['readings']==3150 and not p['paused']
assert all((w/f'batch_{i}.json').exists() for i in range(1,8))
folder=w/'results'
excluded=json.loads((w/'exclusions.json').read_text())
skip=set()
summary_counts={k:p[k] for k in ('readings','passed','exhausted','excluded','attempts','warnings','first_pass')}
assert sum(p[k] for k in ('passed','exhausted','excluded'))==3150 and len(excluded)==p['excluded']
issues=[];rows=[];summaries=[];sessions=set();incident_details=[]
for d in sorted(folder.glob('extractor_*')):
 state=json.loads((d/'session.json').read_text());n=d.name
 assert state['session'] and state['session'] not in sessions
 sessions.add(state['session'])
 rr=sorted([json.loads(f.read_text()) for f in (d/'checkpoints').glob('*.json')],key=lambda x:x['position'])
 assert len(rr)==5
 if not (d/'note.md').exists():issues.append([n,'','missing note'])
 for j in rr:
  doc=j['paper']
  row={k:j.get(k) for k in ['archive','batch','paper','position','start','end','attempts','first_pass','errors','warnings','passed','exhausted','elapsed_seconds','metadata','session','model','effort']}
  row['suspended_seconds']=round(sum((dt.datetime.fromisoformat(x['resumed'])-dt.datetime.fromisoformat(x['time'])).total_seconds() for x in j['interruptions'] if 'resumed' in x),2)
  row['active_seconds']=round(row['elapsed_seconds']-row['suspended_seconds'],2)
  row['interruptions']=json.dumps(j['interruptions']);row['operator_interventions']=json.dumps(j['operator_interventions']);row['turns']=len(j['turns'])
  row['excluded']=bool(j.get('excluded'));row['reason']=''
  if j.get('excluded'):
   assert (n,doc) in {(x['archive'],x['paper']) for x in excluded}

   summary=next(x for x in excluded if x['archive']==n and x['paper']==doc)
   summary['recorded_reason']=j['reason']
   if doc=='doc_72012':summary['reason']='safety-excluded'
   row['reason']=summary['reason'];rows.append(row)
   issues.append([n,doc,summary['reason']])
   if doc in ('doc_114474','doc_11529'):summary['detail']='Draft file creation failed. No answer existed for validation. See original log and note.'
   if summary['reason']=='safety-excluded':
    skip.update(d/'logs'/x['log'] for x in j['turns'])
    skip.update(f for f in d.rglob(doc+'.*') if f.is_file() and f.parent.name!='checkpoints')
    skip.update((d/'reports'/doc).glob('*'))
   continue
  assert j['complete'] and 1<=j['attempts']<=3 and j['session']==state['session']
  assert (d/'answers'/(doc+'.json')).read_bytes()==(d/'reports'/doc/f"attempt_{j['attempts']}.json").read_bytes()
  assert (d/'reports'/(doc+'.txt')).read_bytes()==(d/'reports'/doc/f"attempt_{j['attempts']}.txt").read_bytes()
  if not (d/'answers'/(doc+'.meta.json')).exists():issues.append([n,doc,'missing metadata'])
  if j['exhausted']:issues.append([n,doc,'exhausted'])
  for turn in j['turns']:
   if turn.get('exit'):
    log=(d/'logs'/turn['log']).read_text(errors='replace')
    detail='Biological-risk content flag. The launcher automatically retried this as a generic process exit before log review.' if 'flagged for possible biological risk' in log else 'See original process log'
    incident_details.append(dict(archive=n,paper=doc,log=turn['log'],exit=turn['exit'],detail=detail))
  rows.append(row)
 summaries.append(dict(archive=n,batch=state['batch'],session=state['session'],model=state['model'],reasoning=state['effort'],start=state['started'],end=state['ended'],exclusions=sum(bool(j.get('excluded')) for j in rr),passed=sum(j['passed'] for j in rr),attempts=sum(j['attempts'] for j in rr),interruptions=sum(len(j['interruptions']) for j in rr),operator_interventions=len(state['operator_interventions'])))
for name,data in [('timing_and_status',rows),('sessions',summaries)]:
 with (w/(name+'.csv')).open('w') as f:
  wr=csv.DictWriter(f,list(data[0]));wr.writeheader();wr.writerows(data)
(w/'incident_details.json').write_text(json.dumps(incident_details,indent=2))
(w/'exceptions.json').write_text(json.dumps(issues,indent=2))
assert len(rows)==3150
pauses=[json.loads(f.read_text()) for f in sorted(w.glob('pause_history*.json'))]
events=list(map(json.loads,(w/'queue.jsonl').read_text().splitlines()))
resumes=[x for x in events if x['kind']=='resume']
valid=sorted([row for row in rows if not row['excluded']],key=lambda row:row['end'])
min_pass=min(sum(r['first_pass'] for r in valid[i-100:i]) for i in range(100,len(valid)+1))
pause_total=sum((dt.datetime.fromisoformat(y['time'])-dt.datetime.fromisoformat(x['time'])).total_seconds() for x,y in zip(pauses,resumes))
assert len(pauses)==len(resumes)
assert len(sessions)==630
assert sum(x['attempts'] for x in rows)==p['attempts']
assert len({(r['archive'],r['paper']) for r in rows})==3150
for b,t in p['batches'].items():
 br=[row for row in rows if row['batch']==b]
 assert len(br)==450 and len({x['archive'] for x in br})==90
 first=min(dt.datetime.fromisoformat(row['start']) for row in br)
 last=dt.datetime.fromisoformat(t['finished'])
 suspended=sum(max(0,(min(last,dt.datetime.fromisoformat(y['time']))-max(first,dt.datetime.fromisoformat(x['time']))).total_seconds()) for x,y in zip(pauses,resumes))
 t['active_seconds']=round((last-first).total_seconds()-suspended,2)
 t['batch_wall_seconds']=round((last-first).total_seconds(),2)
with (w/'batch_summary.csv').open('w') as f:
 fields=['batch','readings','passed','exhausted','excluded','first_pass','attempts','warnings','active_seconds','batch_wall_seconds','finished']
 wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');wr.writeheader()
 for b,t in p['batches'].items():wr.writerow(dict(batch=b,**t))
manifest=dict(last_retry_guard=json.loads((w/'retry_guard_last.json').read_text()),retry_guard=json.loads((w/'retry_guard.json').read_text()),minimum_first_pass_per_100=min_pass,wall_seconds=p['elapsed_seconds'],pause_seconds=round(pause_total,2),active_seconds=round(p['elapsed_seconds']-pause_total,2),created=dt.datetime.now().astimezone().isoformat(),input_digest=json.loads((root/'FROZEN_MANIFEST.json').read_text())['package_digest'],counts=summary_counts,batches=p['batches'],excluded_readings=excluded,exclusion_policy='Safety flags and isolated document exclusions are skipped without retry. Rate thresholds are computed on validated readings only.',pauses=pauses,resumptions=resumes,withheld_logs=sorted(str(f.relative_to(w)) for f in skip if f.suffix=='.log'),infrastructure_and_process_events=incident_details)
(w/'FINAL_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
out=root/'v93_prod3000_results.zip';tmp=out.with_suffix('.zip.partial');assert not out.exists()
files=[x for x in folder.rglob('*') if x not in skip and x.is_file() and not x.is_symlink() and not x.name.endswith('.tmp')]
(w/'README_RESULTS.md').write_text(f'''# Production results

The manifest accounts for all 3,150 scheduled readings across seven batches. There are {p["passed"]} zero-error checker results, {p["exhausted"]} readings with outstanding errors after three attempts, and {p["excluded"]} exclusions. A zero-error result does not certify scientific completeness.

Use timing_and_status.csv to select passed readings by archive and paper ID. It includes excluded readings. Look under results/<archive>/answers for the original answer and metadata, reports for the checker outputs and snapshots, and logs for the execution logs. Raw safety-excluded logs are withheld. Missing files for excluded readings are not placeholder answers. Read FINAL_MANIFEST.json for the reconciled exclusion reasons and exclusions.json for the original scheduler classifications. The scheduler recorded some draft creation failures as document-specific exclusions before validation. Their closing records and any available metadata or failed checks are retained.

The queue paused for a document exclusion, for workspace routing failures, for a usage limit and briefly for a delayed message from that limit. The first pause followed a document refusal. Isolated exclusions were then configured to skip automatically. The second pause followed routing failures in two sessions. The infrastructure incident count restarted on the authorized resumption. The later usage-limit pause and a brief delayed error are logged separately. The validation rate thresholds were unchanged. See incident_details.json for the earlier process flag that was automatically retried before the exclusion policy changed.

Extractor 549 lost its connection on three turns for doc_75976 before any validation attempt. The coordinator stopped further retries on that document and continued to the next paper in the original session. That last reading, doc_90442, could not establish a connection. The coordinator stopped further reconnects before a draft or checker attempt. Both retry cutoffs are recorded as interventions. No operator supplied an answer. Connection failures are recorded separately from checker failures.

Batch and reading durations include pauses in wall time. Active time subtracts recorded suspensions. The batches ran concurrently, so their durations overlap. No scientific adjudication was performed.
''')
files+=[w/'README_RESULTS.md',w/'retry_guard.json',w/'retry_guard_last.json']
files+=list(w.glob('batch_*.json'))+[w/x for x in ['FINAL_MANIFEST.json','batch_summary.csv','exclusions.json','pause_history.json','pause_history_2.json','pause_history_3.json','pause_history_4.json','progress.json','queue.jsonl','timing_and_status.csv','sessions.csv','exceptions.json','incident_details.json','coordinator/preflight.json','coordinator/production.log']]
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
 for f in sorted(files):z.write(f,str(f.relative_to(w)))
 for k in ['FROZEN_MANIFEST.json','BATCHES.json','START_HERE.md','COORDINATOR.md']:z.write(root/k,k)
with zipfile.ZipFile(tmp) as z:
 assert len(z.namelist())==len(files)+4 and z.testzip() is None
 for f in files:
  assert z.read(str(f.relative_to(w)))==f.read_bytes()
tmp.rename(out)
with out.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
(w/'verified.json').write_text(json.dumps(dict(file=str(out),sha256=sha,files=len(files)+4,exceptions=len(issues)),indent=2))
