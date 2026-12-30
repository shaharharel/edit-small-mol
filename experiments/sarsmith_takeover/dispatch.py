"""Single local dispatcher. Never retries uncertain launches or removes remote files."""
import fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

D = Path(__file__).resolve().parent
os.chdir(D.parents[1])
sys.path.insert(0, str(Path('src').resolve()))
from sarsmith_model.cli import shared_episodes, load_records
from sarsmith_model.trainer import epoch_stream, TrainConfig, example_id
from sarsmith_model.sampling import GroupedSampler, TEMPLATE_VERSION
from sarsmith_model.trainer import reasoning_text_key
ROOT = Path.home()/'Documents/SARsmith/campaign0959'
ROOT.mkdir(exist_ok=True,parents=True)
lock = (ROOT/'owner').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
seed0 = 20261222
seed1 = 20261223
ref = 'codex_cap1_0959'
second = 'codex_cap2_0959'
def run(args, timeout=100):
    return subprocess.run(args, capture_output=True, check=True, timeout=timeout, text=True).stdout

def ssh(host, command):
    if host == 'v':
        return run(['gcloud','compute','ssh','ai-gpu','--zone=us-central1-c','--tunnel-through-iap','--command',command])
    if host == 'biu':
        return run(['ssh','-oBatchMode=yes','-oConnectTimeout=10','harelsh2@slurm-login.lnx.biu.ac.il',command])
    return run(['gcloud','compute','ssh','ai-gpu-a100'+('-b' if host=='b' else ''),
                '--zone=us-central1-'+host,'--tunnel-through-iap','--command',
                'cd /mnt/covfout/sarsmith && '+command])

@lru_cache(None)
def expected(sampler, seed):
    records=shared_episodes(load_records('data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl'),['P-H'],0,seed)
    cfg=TrainConfig(task='P-H',sampler=sampler,seed=seed)
    order=[]
    seen={}
    if sampler == 'grouped':
        return None
    for epoch in range(5):
        stream=epoch_stream(records,cfg,epoch)
        assert len(stream)=={'reasoning_cap1':2977,'reasoning_cap2':3981}[sampler]
        keys=[reasoning_text_key(records[i],'hypothesis') for i,_ in stream]
        assert len(set(keys[:2977]))==2977
        assert len(set(zip(keys,[records[i].parent_smiles for i,_ in stream])))==len(stream)
        for j,(i,task) in enumerate(stream):
            seen.setdefault(keys[j],[]).append(records[i].parent_smiles)
            order.append(example_id(records[i],task,i))
    parents={}
    for r in records:
        parents.setdefault(reasoning_text_key(r,'hypothesis'),set()).add(r.parent_smiles)
    for k,seq in seen.items():
        n=len(parents[k])
        for start in range(0,len(seq),n):
            chunk=seq[start:start+n]
            assert len(set(chunk))==len(chunk)
    return order

@lru_cache(None)
def product_order(task,sampler):
    if sampler=='grouped':return None
    path='data/covf_v93_panels_historical_safe/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl'
    recs=shared_episodes(load_records(path),[task],0,seed0)
    cfg=TrainConfig(task=task,sampler=sampler,seed=seed0)
    order=[]
    for epoch in range(5):
        stream=epoch_stream(recs,cfg,epoch)
        assert len(stream)=={'reasoning_cap1':7065,'reasoning_cap2':7469}[sampler]
        order.extend(example_id(recs[i],t,i) for i,t in stream)
    return order

def gpu(h):
    data=json.loads(ssh(h,"$HOME/miniconda3/envs/quris/bin/python -B - <<'END'\n"+(D/'read_gpu.py').read_text()+"\nEND"))
    for name,r in data['runs'].items():
        if 'error' in r:
            continue
        ids=r.pop('ids')
        seq=None if 'deployed_order' in r else expected(r['sampler'],seed1 if 'seed2' in name else seed0)
        r['verified']=r.get('deployed_order',True) and not r['skips'] and r['contiguous'] and (seq is None or (bool(ids) and seq[:len(ids)]==ids))
        r['examples']=len(ids)
        r['host']=h
    return data

def biu():
    jobs=dict(x.split() for x in (D/'jobs').read_text().splitlines())
    wd=(D/'snapshot').read_text().strip()
    cmd='sacct -X -n -P -j '+','.join(jobs.values())+' -o JobID,State,Elapsed; df -Pk '+wd+' | tail -1; cd '+wd+'; '
    cmd+='for d in */; do if test -s "${d}train_log.jsonl"; then wc -l "${d}train_log.jsonl"; fi; done'
    raw=ssh('biu',cmd)
    states={x.split('|')[0]:x.split('|')[1] for x in raw.splitlines() if '|' in x}
    counts={x.split()[1].split('/')[0]:int(x.split()[0]) for x in raw.splitlines() if x.endswith('train_log.jsonl')}
    result={}
    for arm,j in jobs.items():
        r=dict(job=j,state=states.get(j,'UNKNOWN'), n=counts.get(arm,0))
        if r['state']=='COMPLETED':
            if arm=='teacher':
                base=(D/'score_snapshot').read_text().strip()
                for mode in ['correct','shuffled','empty']:
                    p=ROOT/(mode+'.json')
                    if not p.exists():p.write_text(ssh('biu','cat '+base+'/'+mode+'.json'))
                    r[mode]=json.loads(p.read_text())['field_values']['product']
            else:
                p=ROOT/(arm+'_stop.json')
                if not p.exists():
                    raw_stop=ssh('biu','cat '+wd+'/'+arm+'/early_stopping.json')
                    json.loads(raw_stop)
                    p.write_text(raw_stop)
                e=json.loads(p.read_text())
                best=min((x for x in e['history'] if x['is_trained']),key=lambda x:x['value'])
                r.update(agg=best['value'],best=int(e['restore_target'][-6:]),fields=best['detail']['field_values'],stop=e['stopped_reason'])
        result[arm]=r
    return result

def dispatch(h,name,sampler,seed,fast):
    ticket=ROOT/('dispatch_'+name)
    if ticket.exists():return
    cmd=['bash','src/queue2143/follow.sh',sampler,name,str(seed)]
    if name.startswith('codex_product_'):
        task=name.split('_')[2]
        cmd[1]='src/queue2143/transfer.sh'
        cmd.append(task)
        if fast:
            spe={'reasoning_cap1':442,'reasoning_cap2':467,'grouped':117 if task=='M1' else 120}[sampler]
            cmd.extend(['--lr-decay-steps',str(spe-round(.03*5*spe)),'--lr-floor-frac','0.10'])
            fast=False
    if sampler=='p1':cmd.append(name.split('_')[2])
    if fast:
        spe={'reasoning_cap1':187,'reasoning_cap2':249,'grouped':343}[sampler]
        cmd.extend(['--lr-decay-steps',str(spe-round(.03*5*spe)),'--lr-floor-frac','0.10'])
    with ticket.open('x') as f:print(h,*cmd,file=f)
    print('launch',name,ssh(h,'test ! -e '+name+' && (nohup '+' '.join(cmd)+' >'+name+'.log 2>&1 </dev/null & echo $!)'))

def advance(g,biu_states):
    allruns={name:r for value in g.values() for name,r in value['runs'].items()}
    runs={k:v for k,v in allruns.items() if not k.startswith(('codex_p1_','codex_product_'))}
    if not all(k in runs for k in [ref,second]):return
    def ready(r):return r.get('done') and r.get('verified')
    idle=[h for h,data in g.items() if not data['gpu'] and data['runs'] and all(ready(r) for r in data['runs'].values()) and max(data.get('capacity',[0]))>=14]
    if not idle:return
    for k in [ref,second]:
        r=runs[k]
        if not ready(r):continue
        if r['content'] < 2.2762 and r['agg'] < 1.150120:
            label=k+'_fast'
            if label not in runs:
                dispatch(idle.pop(0),label,r['sampler'],seed0,True)
                if not idle:return
    # The matched M3-M checkpoint is on A only.
    if 'a' in idle and biu_states.get('teacher',{}).get('state')=='PENDING':
        ticket=ROOT/'dispatch_teacher_1243'
        if not ticket.exists() and biu_states['teacher']['job']=='41898209':
            query="squeue -h -u harelsh2 -j 41898209 -o '%T %j %r'"
            if ssh('biu',query).strip().startswith('PENDING sar_teacher ') and ssh('biu','scontrol hold 41898209 && '+query).strip()=='PENDING sar_teacher JobHeldUser':
                with ticket.open('x') as f:print('a 41898209',file=f)
                print('teacher',ssh('a','test ! -e codex_teacher_1243 && (nohup bash src/codex1243/experiments/sarsmith_takeover/teacher_gcp.sh >codex_teacher_1243.log 2>&1 </dev/null & echo $!)'))
                idle.remove('a')
                if not idle:return
    # A first-seed combination must be complete before ranking candidates.
    if any((ROOT/('dispatch_'+k+'_fast')).exists() and k+'_fast' not in runs for k in [ref,second]):
        return
    originals=[r for k,r in runs.items() if 'seed2' not in k]
    if all(ready(r) for r in originals):
        pool=[(2.2602,1.140185,'grouped',True)]
        for k,r in runs.items():
            if 'seed2' not in k:
                pool.append((r['content'],r['agg'],r['sampler'],k.endswith('_fast')))
        _,_,sampler,fast=min(pool)
        for name,samp,decay in [('codex_win_0959_seed2',sampler,fast),('codex_ref_0959_seed2','grouped',False)]:
            if name not in runs and idle:
                dispatch(idle.pop(0),name,samp,seed1,decay)
        win=runs.get('codex_win_0959_seed2',{})
        control=runs.get('codex_ref_0959_seed2',{})
        if ready(win) and ready(control) and win['content']<control['content'] and win['agg']<control['agg']:
            for task in ['M1','M3-M']:
                name='codex_product_'+task+'_0959'
                if name not in allruns and idle:
                    dispatch(idle.pop(0),name,sampler,seed0,fast)
    # Move one pending submission to an otherwise idle GCP slot only after
    # Slurm verifies a user hold. No second writer on a running or uncertain job.
    if not idle or not all(ready(runs[k]) for k in (ref,second)):return
    for arm in ['joint','do10','h025','h050','r010','r025','r050']:
        name='codex_p1_'+arm+'_0959'
        job=biu_states.get(arm,{})
        if name in allruns or job.get('state')!='PENDING' or (ROOT/('dispatch_'+name)).exists():continue
        j=job['job']
        if not j.isdigit():raise ValueError(j)
        state=ssh('biu',f"squeue -h -u harelsh2 -j {j} -o '%T %j %r'").strip()
        if not state.startswith('PENDING sar_'+arm+' '):continue
        status=ssh('biu',f"scontrol hold {j} && squeue -h -u harelsh2 -j {j} -o '%T %j %r'").strip()
        if status!='PENDING sar_'+arm+' JobHeldUser':continue
        dispatch(idle.pop(0),name,'p1',seed0,False)
        if not idle:return

def update():
    report={}
    with ThreadPoolExecutor(4) as pool:
        futures={h:pool.submit(gpu,h) for h in 'ab'}
        futures['biu']=pool.submit(biu)
        futures['v']=pool.submit(lambda:json.loads(ssh('v',"python3 -B - <<'END'\n"+(D/'probe_v.py').read_text()+"\nEND")))
        for h,f in futures.items():
            try: report[h]=f.result()
            except Exception as exc:
                traceback.print_exc()
                detail=getattr(exc,'stderr','') or str(exc)
                report[h]={'error':'GCP sign-in required' if 'Reauthentication failed' in detail else 'Connection or read failed'}
    if (ROOT/'dispatch_teacher_1243').exists() and 'teacher' in report['biu']:
        values=report['a'].pop('teacher',{})
        job=report['biu']['teacher']
        job['state']='GCP A complete' if len(values)==3 else 'GCP A check' if not report['a'].get('gpu') else 'GCP A scoring'
        for key,value in values.items():
            job[key]=value['field_values']['product']
            path=ROOT/(key+'.json')
            if not path.exists():path.write_text(json.dumps(value))
    ts=datetime.now().isoformat(timespec='seconds')
    with (ROOT/'events.jsonl').open('a') as f:print(json.dumps(dict(time=ts,**report)),file=f)
    rows=[['Experiment','Host or job','Updates','Best step','Monitor','Content','Status']]
    rows.extend([line.split('\t')+['Stopped'] for line in (D/'baseline.tsv').read_text().splitlines()])
    for h in 'ab':
        data=report[h]
        stale=''
        if 'error' in data:
            stale='Offline view · '+data['error']
            for line in reversed((ROOT/'events.jsonl').read_text().splitlines()):
                prev=json.loads(line)
                if 'runs' in prev.get(h,{}):
                    data=prev[h]
                    stale+=' · last verified '+prev['time']
                    break
            rows.append(['Telemetry',h,None,None,None,None,stale])
        for k,r in data.get('runs',{}).items():
            status=r.get('stop') or (stale or ('Training' if data['gpu'] else 'Inspect'))
            if not r.get('verified'):status='Check IDs or logs'
            content=r.get('content')
            if 'product' in r.get('fields',{}):content='%.6f Y' % content
            if 'strategy' in r.get('fields',{}):
                content='%.5f H / %.5f S' % (content,r['fields']['strategy'])
            rows.append([k,h,r.get('n'),r.get('best'),r.get('agg'),content,status])
    for k,r in report['biu'].items():
        if k=='error':continue
        if any('codex_p1_'+k+'_0959' in report[h].get('runs',{}) for h in 'ab'):continue
        fields=r.get('fields',{})
        content=' / '.join(f'{v:.6f} {key[0].upper()}' for key,v in fields.items() if key!='_structure')
        if k=='teacher':content=' / '.join(str(r.get(x,'-')) for x in ('correct','shuffled','empty'))
        rows.append([k,r['job'],r['n'],r.get('best'),r.get('agg'),content,r['state']])
    rows.insert(1,['---']*7)
    table='# SARsmith campaign\n\nUpdated '+ts+' Israel time. Content is evaluated at the aggregate minimum.\n\n'
    table+='\n'.join('| '+' | '.join(str(x) if x is not None else '—' for x in row)+' |' for row in rows)+'\n'
    tmp=D/'current.tmp'
    tmp.write_text(table)
    tmp.replace(D/'RESULTS.md')
    print(ts,report,flush=True)
    from final_queue import tick
    tick(report,ssh)

while True:
    try:update()
    except Exception:traceback.print_exc()
    if '--once' in sys.argv:break
    time.sleep(150)
