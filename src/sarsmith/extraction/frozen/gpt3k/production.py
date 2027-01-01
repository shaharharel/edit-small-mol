from isolation import *
import asyncio as A, json,re,datetime as dt,sys,time,hashlib,shutil,collections,traceback,fcntl,signal,zipfile
admin=P(__file__).resolve().parent
root=admin.parents[1]
work=root/'work'
out=work/'results'
out.mkdir(exist_ok=True)
model='gpt-6.1-terra'
cfg=['--ignore-user-config','--skip-git-repo-check','--model',model,'-c','model_reasoning_effort="high"','-c','sandbox_mode="danger-full-access"']
batches=json.loads((root/'BATCHES.json').read_text())
membership={s:b for b,v in batches.items() for s in v['sessions']}
def now():return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
def write(p,data):
 q=p.with_suffix(p.suffix+'.tmp');q.write_bytes(data);q.replace(p)
def save(p,o):write(p,json.dumps(o,indent=1).encode())
def load(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def event(kind,**fields):
 x=dict(time=now(),kind=kind,**fields)
 with (work/'queue.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
 if kind not in ('turn','start'):print(json.dumps(x),flush=True)
def counts(s):
 t=re.findall(rb'^(\d+) error\(s\), (\d+) warning',s,re.M)
 return list(map(int,t[-1])) if t else None
def read(p):return p.read_bytes() if p.exists() else b''
def stop(reason):
 if not (work/'PAUSED.json').exists():
  save(work/'PAUSED.json',dict(reason=reason,time=now()))
  event('STOP',reason=reason)
 for proc in list(active.values()):
  try:os.killpg(proc.pid,signal.SIGSTOP)
  except ProcessLookupError:pass
def paused():return (work/'PAUSED.json').exists()
adopt=load(admin/'adopt.json',{})
excluded_ids={'doc_66666','doc_72012','doc_34814','doc_124170'}
def exclude(j,cp,reason):
 stamp=now()
 j.update(excluded=True,complete=True,reason=reason,end=stamp,passed=False,exhausted=False,warnings=0,first_pass=False,elapsed_seconds=round(time.time()-j['started'],2))
 if reason=='safety-excluded':excluded_ids.add(j['paper'])
 save(cp,j);records.append(j)
 event('exclusion',archive=j['archive'],paper=j['paper'],reason=reason)
 update()
async def adopt_turn(n,info,log):
 from types import SimpleNamespace
 pid=info['pid'];active[n]=SimpleNamespace(pid=pid)
 os.killpg(pid,signal.SIGCONT)
 while True:
  await A.sleep(2)
  try:os.kill(pid,0)
  except ProcessLookupError:break
 active.pop(n,None)
 text=log.read_text(errors='replace')
 code=1 if re.search('^ERROR: (?!Reconnecting)',text[-1800:],re.M) or 'tokens used' not in text else 0
 return code,info['key'],model,'high',text
def flagged(s):
 tail=s.rsplit('tokens used',1)[-1] if 'tokens used' in s else s[-1500:]
 return bool(re.search(r'^ERROR: .*?(?:flagged for possible|safety policy|disallowed content)',s,re.M|re.I) or (re.search(r'can.t (?:help|assist|provide|complete)|cannot (?:help|assist|provide|complete)|declin(?:e|ed)|refus(?:e|ed)',tail,re.I) and re.search(r'safety|virulence|biological risk|pathogen|biosecurity|harmful|cytotoxin|toxin',tail,re.I)))
def check(rows):
 rows=[x for x in rows if not x.get('excluded')]
 if sum(r['exhausted'] for r in rows)*10>len(rows):return 'More than 10% exhausted three attempts'
 if len(rows)>=100 and sum(r['first_pass'] for r in rows[-100:])<40:return 'First pass below 40% over the latest 100 completed readings'
def stats(rr):
 return dict(readings=len(rr),excluded=sum(bool(x.get("excluded")) for x in rr),passed=sum(x['passed'] for x in rr),exhausted=sum(x['exhausted'] for x in rr),first_pass=sum(x['first_pass'] for x in rr),attempts=sum(x['attempts'] for x in rr),warnings=sum(x['warnings'] for x in rr))
active={};live=set();infra=collections.defaultdict(set);finished=set();records=[]
def update():
 s=dict(updated=now(),start=start,elapsed_seconds=int(time.time()-start),active=sorted(live),finished_sessions=len(finished),paused=paused(),**stats(records))
 s['batches']={}
 for b,v in batches.items():
  rr=[x for x in records if x['batch']==b]
  done=finished.intersection(v['sessions'])
  t=dict(sessions=len(done),**stats(rr))
  if len(done)==90:
   target=work/(b+'.json')
   if not target.exists():
    t.update(finished=now(),elapsed_seconds=s['elapsed_seconds'],batch_wall_seconds=round(time.time()-min(x['started'] for x in rr),2))
    save(target,t);event('batch',batch=b,**t)
   t=load(target)
  s['batches'][b]=t
 save(work/'progress.json',s)
 save(work/'exclusions.json',[{k:x.get(k) for k in ('archive','paper','batch','reason','end','attempts')} for x in records if x.get('excluded')])
async def infra_error(n,reason,j,cp):
 infra[reason].add(n)
 j['interruptions'].append(dict(time=now(),reason=reason))
 save(cp,j);event('infra',archive=n,reason=reason)
 if reason=='usage limit':stop('Usage limit has returned. No further retries.')
 elif len(infra[reason])>=2:stop('Same infrastructure error in two sessions: '+reason)
 elif sum(x['reason']==reason and x['time']>load(work/'pause_history_3.json')['time'] for x in j['interruptions'])>=2:stop('Repeated infrastructure failure on one reading: '+reason)
 else:await A.sleep(10)
def classify(s,code):
 for key,pattern in [('usage limit','usage limit|quota exceeded'),('authentication','unauthorized|invalid_grant|authentication failed'),('timeout','timed out|timeout'),('connection','stream disconnected|failed to connect|connection reset'),('rate limit','rate limit|too many requests'),('sandbox','sandbox_apply')]:
  if re.search(pattern,s[-2200:],re.I):return key
 return 'process exit '+str(code)
async def execute(n,d,h,base,env,session,prompt,path):
 cmd=base+['codex','exec']+(['resume'] if session else [])+cfg+([session] if session else [])+['-']
 with path.open('xb') as log:
  proc=await A.create_subprocess_exec(*cmd,cwd=d,env=env,stdin=A.subprocess.PIPE,stdout=log,stderr=sp.STDOUT,start_new_session=True)
  active[n]=proc
  if paused():os.killpg(proc.pid,signal.SIGSTOP)
  await proc.communicate(prompt.encode())
  active.pop(n,None)
 s=path.read_text(errors='replace')
 def field(k):
  m=re.search('^'+k+': (.+)$',s,re.M)
  return m.group(1).strip() if m else None
 return proc.returncode,field('session id'),field('model'),field('reasoning effort'),s
async def session(n):
 d,h,base,env=isolate(n)
 dest=out/n
 for sub in ['answers','reports','logs','checkpoints']: (dest/sub).mkdir(parents=True,exist_ok=True)
 sidfile=dest/'session.json'
 state=load(sidfile,dict(archive=n,batch=membership[n],started=now(),session=None,model=model,effort='high',operator_interventions=[]))
 save(sidfile,state)
 for i,p in enumerate(sorted((d/'tasks').glob('*.json')),1):
  if paused():return
  doc=p.stem; cp=dest/'checkpoints'/(doc+'.json')
  j=load(cp,dict(archive=n,batch=membership[n],paper=doc,position=i,started=time.time(),start=now(),attempts=0,interruptions=[],operator_interventions=[],model=model,effort='high',turns=[]))
  if j.get('complete'):continue
  if doc in excluded_ids:
   exclude(j,cp,'safety-excluded');continue
  save(cp,j)
  ans=d/'answers'/p.name;meta=ans.with_suffix('.meta.json')
  folder=dest/'reports'/doc;folder.mkdir(exist_ok=True)
  previous=''
  while not paused():
   num=j['attempts']+1
   local=d/'reports'/doc
   local.mkdir(parents=True,exist_ok=True)
   info=adopt.pop(n,None)
   turn=len(j['turns'])+int(info is None)
   log=dest/'logs'/f'{i}_{turn:03}.log'
   if j['attempts']:previous=(folder/f"attempt_{num-1}.txt").read_text(errors='replace')
   prompt=f"""Work independently and exclusively in this supplied assignment folder. No communication or delegation. Follow START_HERE_EXTRACTOR.md and all supplied instructions, including the three clarifications. This is scheduled paper {i} of 5 in this session, {doc}. Work only on this paper now. Leave earlier papers untouched. No operator follow-up. Complete the extraction in this turn. Save answers/{doc}.json and the brief's answers/{doc}.meta.json. Append timing, any limitations, failed drafts and questions to note.md.
This is automatic validation attempt {num} of at most 3 for this reading. Run python3 tools/check_my_submission.py answers/{doc}.json tasks/{doc}.json exactly once this turn when ready, capturing the unedited output in reports/{doc}/attempt_{num}.txt. Judge warnings yourself. Preserve first-attempt information in the metadata. If there are errors, save this attempt and stop this turn. The scheduler will automatically give you the report for a correction turn if attempts remain. A third failed check ends this reading. End with the paper ID and status."""
   if previous:prompt+='\nCorrect your existing answer under the supplied instructions using this exact previous checker output.\n'+previous
   if turn>num:prompt+='\nAn infrastructure interruption occurred. Continue from your existing work on this paper and preserve all finished work.'
   item=dict(log=log.name,start=now(),attempt=num)
   if info:
    assert info['log']==log.name
    item=j['turns'][-1]
    j['interruptions'].append(dict(reason='queue suspension',time=load(work/'pause_history_4.json')['time'],resumed=now()))
    save(cp,j)
    code,key,actual,effort,s=await adopt_turn(n,info,log)
   else:
    j['turns'].append(item);save(cp,j)
    code,key,actual,effort,s=await execute(n,d,h,base,env,state['session'],prompt,log)
   item.update(end=now(),exit=code,session=key,model=actual,effort=effort)
   if key and state['session'] and key!=state['session']:stop('Session continuity failed for '+n);return
   if key:state['session']=key;save(sidfile,state)
   save(cp,j)
   if actual and actual!=model or effort and effort!='high':stop('Model or effort mismatch '+n);return
   report=local/f'attempt_{num}.txt'
   raw=read(report)
   if flagged(s):
    exclude(j,cp,'safety-excluded');break
   if (code or not key) and n=='extractor_549' and i==5 and classify(s,code)=='connection' and not counts(raw):
    j['interruptions'].append(dict(time=now(),reason='connection'))
    event('infra',archive=n,reason='connection')
    exclude(j,cp,'connection failure before validation');break
   if code or not key:
    await infra_error(n,classify(s,code),j,cp)
    if paused():return
    if not (ans.exists() and counts(raw)):continue
   if not ans.exists():
    exclude(j,cp,'document-specific no submission');break
   for f in (ans,meta,d/'note.md'):
    if f.is_file():write(dest/f.relative_to(d),f.read_bytes())
   write(folder/f'attempt_{num}.json',ans.read_bytes())
   if not counts(raw):
    if raw:write(folder/f'infra_{turn}.txt',raw)
    rc=await A.create_subprocess_exec(*base,'python3','tools/check_my_submission.py',str(ans.relative_to(d)),str(p.relative_to(d)),cwd=d,env=env,stdout=sp.PIPE,stderr=sp.STDOUT)
    raw=(await rc.communicate())[0]
    if not counts(raw):
     write(folder/f'checker_crash_{turn}.txt',raw)
     await infra_error(n,'checker crash',j,cp);continue
    item['validation']='coordinator captured supplied checker output'
   errors,warnings=counts(raw)
   write(folder/f'attempt_{num}.txt',raw);write(dest/'reports'/(doc+'.txt'),raw)
   j['attempts']=num
   if num==1:j['first_pass']=not errors
   item.update(errors=errors,warnings=warnings)
   j.update(errors=errors,warnings=warnings,session=key or state['session'])
   save(cp,j)
   if errors and num<3:continue
   j.update(passed=not errors,exhausted=bool(errors),complete=True,end=now(),elapsed_seconds=round(time.time()-j['started'],2),metadata=meta.is_file())
   save(cp,j);records.append(j)
   event('reading',archive=n,paper=doc,passed=not errors,attempts=num,elapsed=j['elapsed_seconds'])
   reason=check(records)
   if reason:stop(reason)
   update();break
  if paused():return
 for k in ('answers','reports'):
  for p in (d/k).rglob('*'):
   if p.is_file() and not p.is_symlink() and not (dest/p.relative_to(d)).exists():
    target=dest/p.relative_to(d);target.parent.mkdir(exist_ok=True,parents=True);write(target,p.read_bytes())
 state['ended']=now();save(sidfile,state)
 finished.add(n);event('session',archive=n)
async def worker(queue):
 while queue and not paused():
  n=queue.popleft();live.add(n)
  event('start',archive=n);update()
  try:await session(n)
  except Exception:
   event('exception',archive=n,message=traceback.format_exc())
   stop('Coordinator exception for '+n)
  live.discard(n);update()
async def main():
 global start
 lock=(work/'run.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=load(work/'progress.json',{}).get('start',time.time())
 for p in out.glob('*/checkpoints/*.json'):
  j=load(p)
  if j.get('complete'):
   records.append(j)
   if j.get('reason')=='safety-excluded':excluded_ids.add(j['paper'])
  for err in j['interruptions']:
   if err['reason']=='queue suspension' or (j['archive']=='extractor_074' and j['paper']=='doc_121899' and err['reason']=='process exit 1'):continue
   if err['time']>load(work/'pause_history_4.json')['time']:infra[err['reason']].add(j['archive'])
 records.sort(key=lambda x:x['end'])
 for p in out.glob('*/session.json'):
  if load(p).get('ended'):finished.add(p.parent.name)
 queue=collections.deque(sorted(set(membership)-finished))
 update()
 await A.gather(*(worker(queue) for _ in range(20)))
 update()
 if not paused() and len(finished)==630:
  event('COMPLETE',**stats(records))
  sp.run([sys.executable,str(admin/'collect.py')],check=True)
if __name__=='__main__':A.run(main())
