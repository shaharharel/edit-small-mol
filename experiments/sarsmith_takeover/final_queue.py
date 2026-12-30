"""Called under dispatch.py's single owner lock. A missing probe never releases a claim."""
import json,hashlib,time,traceback
from pathlib import Path
from compare import paired
D=Path(__file__).resolve().parent
ROOT=Path.home()/'Documents/SARsmith/final'
LANES={'a':['M3-R','M5-S','M5-H'],'b':['M3-M','M1']}
DEPS={'rank8':[], 'select':['rank8'],'M3-R':['select'],'M3-M':['select'],'M5-S':['M3-R'],
      'M1':['M3-M'],'M5-H':['M5-S'],'M5-M':['M3-M'],
      'validate:M3':['M3-R','M3-M'],'validate:M5':['M5-H','M5-S','M5-M'],'validate:M1':['M1']}
for arm in json.loads(Path('configs/sarsmith12k_v1.json').read_text())['arms']:
    name=arm['model']
    DEPS.setdefault('validate:'+name,[])
    DEPS['generate:'+name]=['validate:'+name,'protocol']
    DEPS['score:'+name]=['generate:'+name,'selection_locked']
DEPS['protocol']=[]
DEPS['selection_locked']=['validate:'+m for m in ('M1','M3','M5')]
DEPS['tables']=[k for k in DEPS if k.startswith('score:')]

def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)

def choose(control,trial):
    def best(d):
        return min((r for r in d['history'] if r['is_trained']),key=lambda r:r['detail']['field_values']['hypothesis'])
    a,b=map(best,(control,trial))
    n,d,ci,worse=paired(a,b)
    margin=.005*a['detail']['field_values']['hypothesis']
    # Require non-inferiority on H with no material aggregate deterioration.
    take=ci[1]<=margin and b['value']<=1.005*a['value']
    return dict(rank=8 if take else 32,papers=n,delta=d,ci=ci,margin=margin,
                hypothesis=[x['detail']['field_values']['hypothesis'] for x in (a,b)],
                aggregate_at_content_min=[a['value'],b['value']],
                aggregate_min=[min(t['value'] for t in data['history'] if t['is_trained']) for data in (control,trial)],
                snapshots_at_content_min=[a['ckpt'],b['ckpt']],epochs=[a['epoch'],b['epoch']])

def tick(report,ssh):
    path=ROOT/'queue.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    state.update(dependencies=DEPS,lanes=LANES,checked=time.time())
    a=report.get('a',{})
    run=a.get('runs',{}).get('codex_rank8_0959',{})
    if 'decision' not in state and 'gpu' in a:
        if run.get('done') and run.get('verified'):
            trial=json.loads(ssh('a','cat codex_rank8_0959/early_stopping.json'))
            save(ROOT/'r8.json',trial)
            try:state['decision']=choose(json.loads((ROOT/'r32.json').read_text()),trial)
            except (ValueError,KeyError,AssertionError):state['decision']=dict(rank=32,reason='inconclusive')
        elif not a['gpu'] and run and not ssh('a',"pgrep -af '^.*[p]ython .*cli train .*codex_rank8_0959' | grep -v 'bash -c' || true").strip():
            state['empty_probes']=state.get('empty_probes',0)+1
            if state['empty_probes']>=2:state['decision']=dict(rank=32,reason='rank8 exited without verified result')
        else:state['empty_probes']=0
    save(path,state)
    for host,tasks in LANES.items():
        if 'gpu' not in report[host]:continue
        try:
            status=json.loads(ssh(host,"$HOME/miniconda3/envs/quris/bin/python -B - <<'END'\n"+(D/'probe_final.py').read_text()+"\nEND"))
            state[host]=status
            mol=status['tasks'].get('M3-M',{})
            if mol.get('contracts'):
                state['M5-M']=bind_molecular(mol,mol['contracts'])
            if host=='a' and status['tasks'].get('M5-H',{}).get('selected'):
                stage_selected(state)
                contract=state.get('M5-M',{}).get('contract',{})
                check=status.get('validation',{}).get('M5',{})
                if (ROOT/'a-selected.ok').exists() and contract and check.get('ready') and not check.get('claimed') and not report[host]['gpu'] and status['free']>=4:
                    weights=json.loads((ROOT/'a-selected.ok').read_text())
                    assert weights['M3-M']==contract['weights']
                    assert weights['P-H']==status['tasks']['M5-H']['sha256'] and weights['M5-S']==status['tasks']['M5-S']['sha256']
                    ssh(host,(D/'validate_a.sh').read_text())
            b_ready=host=='b' and all(status['tasks'].get(t,{}).get('selected') for t in tasks)
            if host=='b' and ('decision' not in state or b_ready) and not report[host]['gpu'] and status['free']>=4:
                ready=stage_selected(state)
                allowed=['Qwen3-8B','MolOptAgent-7B','M0-Y','M0-HSY']+[m for m in ('M3','M1') if set(DEPS['validate:'+m])<=ready]
                if any(v['claimed'] and v['exit'] is None for v in status.get('validation',{}).values()):continue
                for tag,v in status.get('validation',{}).items():
                    if tag not in allowed or not v['ready'] or v['claimed']:continue
                    script='validate_chem' if tag.startswith('M') and tag!='MolOptAgent-7B' else 'validate_lm'
                    ssh(host,f"""set -e; cd final1229; mkdir check-{tag}
(nohup bash -c 'exec 9>../codex_gpu.lock; (flock -w 1800 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && PYTHONPATH=src $HOME/miniconda3/envs/quris/bin/python -Bu experiments/sarsmith_takeover/{script}.py {tag}); echo $? >check-{tag}/exit' </dev/null >check-{tag}/log 2>&1 & echo $! >check-{tag}/pid)""")
                    break
            for task in tasks:
                current=status['tasks'].get(task,{})
                if current.get('selected'):continue
                if current or report[host]['gpu'] or 'decision' not in state or not status['staged'] or status['free']<8:break
                rank=state['decision']['rank']
                cmd=f"""set -e; test -f final1229/STAGED; mkdir final1229/{task}.claim
(nohup bash -c 'bash final1229/experiments/sarsmith_takeover/production.sh {task} {rank}; echo $? >final1229/{task}.claim/exit' </dev/null >final1229/{task}.claim/log 2>&1 & echo $! > final1229/{task}.claim/pid)"""
                ssh(host,cmd)
                break
            state.pop(host+'_error',None)
        except Exception as e:
            state[host+'_error']=str(e)[:140]
            traceback.print_exc()
        save(path,state)


def bind_molecular(selected, contracts):
    """Both consumers must resolve to the same selected weights and complete interface."""
    if not selected.get('selected') or not selected.get('sha256'):
        raise ValueError('M3-M checkpoint has not been selected')
    keys={'task','training','inputs','outputs','prompt','tokenizer','backbone','inference','weights','adapter'}
    a,b=contracts['M3-M'],contracts['M5-M']
    if set(a)!=keys or a!=b or not all(a.values()) or a['weights']!=selected['sha256']:
        raise ValueError('Molecular interfaces differ or incomplete')
    if a['task']!='M3-M' or a['adapter']!='M3-M' or a['inputs']!=['parent_smiles','objective','hypothesis','strategy'] or a['outputs']!=['product']:
        raise ValueError('Invalid generator task')
    if a['training']!=hashlib.sha256((ROOT/'production/Complete_train.jsonl').read_bytes()).hexdigest():
        raise ValueError('Training population changed')
    return dict(source='M3-M',selected=selected['selected'],contract=a)

def stage_selected(state):
    import subprocess,sys
    cache=ROOT/'transfer'
    cache.mkdir(exist_ok=True,mode=0o700)
    ready=set()
    for host,lane in LANES.items():
        for task in lane:
            r=state.get(host,{}).get('tasks',{}).get(task,{})
            if not r.get('selected'):continue
            key='P-H' if task=='M5-H' else task
            sha=r['sha256']
            if (cache/(sha+'.ok')).exists():
                ready.add(task)
                continue
            marker=cache/(sha+'.log')
            if marker.exists() and time.time()-marker.stat().st_mtime<1300:continue
            with marker.open('a') as f:
                print(time.time(),key,file=f,flush=True)
                subprocess.Popen([sys.executable,'-B',str(D/'handoff.py'),host,key,r['selected'],sha],stdout=f,stderr=f,start_new_session=True)
    if 'M3-M' in ready and state.get('M5-M',{}).get('selected')==state['b']['tasks']['M3-M']['selected']:
        ready.add('M5-M')
    return ready
