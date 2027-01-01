"""B3-family conditional release. Validation diagnostics never include test records."""
import json,time,subprocess,traceback,fcntl,shutil,math,sys
from pathlib import Path
import pandas as pd
from wave_watch import BASE as w,biu,gcp
from v20_dispatch import DEST,HOST,V
from gate_queue import sha
from wave_release import R
local=w/'expansion17'
dst=local/'d2-r1'
remote=V+'/../expansion17/d2-r1'

def evidence(rows):
    dev=list(map(json.loads,(local/'D2.metrics.jsonl').read_text().splitlines()))
    b=list(map(json.loads,(local/'B3-dev.metrics.jsonl').read_text().splitlines()))
    sel=lambda ev,k:[r for r in ev if r['event']==k]
    u=sel(dev,'update')
    assert len(u)==112 and [r['exposure'] for r in u]==[r['exposure'] for r in sel(b,'update')]
    assert all(math.isfinite(t['grad_norm']) and t['grad_norm']>0 for t in u)
    assert sum(r['aligned'] for r in u)>0
    assert [x['step'] for x in sel(dev,'restored')]==[12,37,62,87,112]
    assert sel(dev,'diagnostic')[-1]['validation']['query_y']<sel(dev,'initial')[0]['validation']['query_y']
    assert all(min(r[k] for k in ['head.','change.','lora_'])>0 for r in sel(dev,'product_only_grad'))
    assert len(sel(dev,'product_only_grad'))==3
    gen=sel(dev,'generated')
    assert len(gen)==3 and all(x['injections']==2 for x in gen) and max(x['length'] for x in gen)==743
    from rdkit import Chem
    assert all(any(at['status']=='ok' and Chem.MolFromSmiles(at['product_smiles_raw']) for at in r['attempts']) for r in gen)
    tests=sel(rows,'causal')
    assert len(tests)==2 and all(t['future_delta']<=1e-6 and t['same_argmax'] and t['tv']<=.01 for t in tests)
    nll=pd.DataFrame(sel(rows,'nll'))
    ref=pd.read_parquet(w.parent/'dataset/validation.parquet')
    ref=ref[ref.core].set_index('pair_uid')
    assert len(nll)==1124 and set(nll.uid)==set(ref.index)
    assert all(ref.at[r.uid,'query']==r.query and ref.at[r.uid,'paper_id']==r.paper and ref.at[r.donor,'paper_id']!=r.paper for r in nll.itertuples())
    assert all(math.isfinite(v) for k in ('normal','zero','shuffled') for v in nll[k])
    means=nll.groupby('query')[['normal','zero','shuffled']].mean()
    assert len(means)==308 and nll.paper.nunique()==112
    sensitivities={}
    for mode in ('zero','shuffled'):
        changes=[r for r in sel(rows,'generation') if r['mode']==mode]
        assert len(changes)==6 and all(r['injected'] for r in changes)
        assert (means.normal-means[mode]).abs().max()>1e-6
        sensitivities[mode]=sum(r['changed'] for r in changes)
    assert sum(sensitivities.values())>0
    return dict(causal=tests,query_nll=means.mean().to_dict(),changed=sensitivities,checkpoint=sel(dev,'restored')[-1]['sha'])

def paths(name):
    if name not in ('C1','C2','D2','D3','D4'):raise ValueError(name)
    folder=name.lower()+'-r1'
    return local/folder,V+'/../expansion17/'+folder

def stage(name='D2'):
    dst,_=paths(name)
    doc=json.loads((w/'f18858bbb9/release_candidate.json').read_text())
    assert not doc['test_authorized'] and doc['population']==sha(w.parent/'dataset/SHA256SUMS')
    files=list(map(Path,doc['implementation']))+[R/'strict_wave.py',R/'d2_train.sbatch',Path('src/sarsmith_model/change_condition.py')]
    if name in ('C1','C2'):
        files.append(Path('src/sarsmith_model/paired_stream.py'))
    if name in ('D3','D4'):
        files += [Path('src/sarsmith_model/jepa_contrast19.py'),Path('src/sarsmith_model/film.py')]
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for f in set(files):
        assert subprocess.check_output(['git','show',rev+':'+str(f)])==f.read_bytes()
        (dst/f).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(f,dst/f)
    if name!='D2':
        sb=dst/R/'d2_train.sbatch'
        sb.write_text(sb.read_text().replace('d2-r1',name.lower()+'-r1').replace('id=D2','id='+name))
    matrix=dst/R/'matrix.json'
    m=json.loads(matrix.read_text())
    m.update(approved=True,generators={name:{'base':'A5' if name.startswith('C') else 'B3'}},test_authorized=False)
    m['early_stop']['relative']=0
    m['early_stop']['selection']='common validation query Y content NLL, strict'
    m['generation']={'authorized':False,'requires_final_qualification':True}
    matrix.write_text(json.dumps(m,indent=2))
    doc.update(revision=rev,approved=False,generators=m['generators'],matrix=sha(matrix),implementation={str(f):sha(dst/f) for f in files})
    if name.startswith('C'):
        (dst/'input').mkdir(exist_ok=True)
        path=dst/'input/reciprocal.jsonl'
        shutil.copyfile(local/'pairs/reciprocal.jsonl',path)
        doc.update(negative_hash=sha(path),supervision='synthetic distinguishing clauses')
    (dst/'candidate.json').write_text(json.dumps(doc,indent=2))

def submit(ev,name='D2'):
    dst,remote=paths(name)
    doc=json.loads((dst/'candidate.json').read_text())
    assert all(sha(dst/f)==h for f,h in doc['implementation'].items())
    assert set(doc["generators"])=={name}
    doc.update(approved=True,qa=ev)
    (dst/'input').mkdir(exist_ok=True)
    (dst/'input/approved.json').write_text(json.dumps(doc,sort_keys=True))
    hashes=dict(doc['implementation'])
    if name.startswith('C'):
        assert doc['negative_hash']==sha(dst/'input/reciprocal.jsonl')
        hashes['input/reciprocal.jsonl']=doc['negative_hash']
    hashes['input/approved.json']=sha(dst/'input/approved.json')
    (dst/'release.sha256').write_text(''.join(f'{h}  {f}\n' for f,h in hashes.items()))
    with (DEST/'slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not biu(f'if test -d {remote}/claim;then echo claimed;fi').strip()
        subprocess.run(['rsync','-art',str(dst)+'/',HOST+':'+remote+'/'],check=True,timeout=240)
        job=biu(f"""set -eu;cd {remote}
test ! -e production/{name}/complete.json
for item in dataset descriptor;do if ! test -e input/$item; then ln -s ../../../input/$item input/$item;fi;done
sha256sum -c --quiet release.sha256
echo '{doc["population"]}  input/dataset/SHA256SUMS'|sha256sum -c --quiet -
test "$(df -BG --output=avail .|tail -1|tr -dc 0-9)" -gt 32
q=$(squeue -rhu harelsh2 -o '%i %j %R')
if test "$(echo "$q"|grep -vc JobHeldUser)" -ge 8;then echo waiting;exit;fi
if echo "$q"|grep -i 'sar-{name}';then exit 1;fi
mkdir claim
sbatch --parsable -J sar-{name} -o "$PWD/%x-%j.log" experiments/sarsmith_round2/d2_train.sbatch >claim/id
cat claim/id""").strip()
        if job=='waiting':return False
        assert job.isdigit()
        (local/(name.lower()+'.job')).write_text(job)
        print(name,'submitted',job,flush=True)
        return True

if __name__=='__main__':
    if '--stage' in sys.argv:stage();sys.exit()
    with (local/'release.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (local/'d2.job').exists():
            try:
                status=gcp('b','cd ~/wave_1231; if test -s d2-check.exit;then cat d2-check.exit;else echo waiting;fi').strip()
                if status=='0':
                    raw=gcp('b',"cd ~/wave_1231;grep '^{' d2-check.log")
                    (local/'d2.check.jsonl').write_text(raw)
                    if submit(evidence(list(map(json.loads,raw.splitlines())))):break
                elif status!='waiting':print('QA exit',status,flush=True)
            except Exception:traceback.print_exc()
            time.sleep(120)
