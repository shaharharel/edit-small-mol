"""Adjudicate original terminal checkpoints and publish selected weights once."""
import json, time, subprocess, traceback, fcntl
import pandas as pd
from wave_watch import BASE,biu
from gate_queue import G,sha,scp
from v20_dispatch import ROOT,HOST,V,DEST
from strict_wave import audit
from preserve_wave import snapshot
D=BASE/'strict-v1'
def copy_remote(src,dst):
    subprocess.run(['rsync','-at',src,dst],timeout=1800,check=True)

def original(a):
    # An old-policy stop can only occur at or before a strict-policy stop.
    # Adjudicate the first possible divergence without interrupting a GPU.
    z='a' if a=='A4' else 'b'
    host='ai-gpu-a100'+('' if z=='a' else '-b')
    path=('/mnt/aigpu/be' if z=='a' else '/mnt/covfout/sarsmith')+'/wave_1231/production/'+a
    src=D/'gcp'/'production'/a
    src.mkdir(parents=True,exist_ok=True)
    for f in ('complete.json','events.jsonl'):
        if not (src/f).exists():scp(z,[host+':'+path+'/'+f,src/f])
    meta=json.loads((src/'complete.json').read_text())
    decision=audit(src/'events.jsonl')
    assert decision['last']==meta['step'] and decision['loss']==meta['best']
    (D/(a+'-decision.json')).write_text(json.dumps(decision))
    if decision['stop']:
        (G/a/'final').write_text(meta['checkpoint'])
        return
    # Preserve full source on Mac, keep GCP untouched. Continue in a new BIU directory.
    for f in ('best.pt','latest.pt'):
        if not (src/f).exists():scp(z,[host+':'+path+'/'+f,src/f])
    root=D/'gcp'
    (root/'input/dataset').mkdir(parents=True,exist_ok=True)
    for f in ['approved.json','dataset/SHA256SUMS']:
        copy_remote(HOST+':'+ROOT+'/input/'+f,str(root/'input'/f))
    branch=root/'strict-v1'/'production'/a
    if not branch.exists():snapshot(root,a)
    if not biu(f'test ! -s {ROOT}/production/{a}/lineage.json || echo ready').strip():
        copy_remote(str(branch)+'/',HOST+':'+ROOT+'/production/'+a+'.incoming/')
        biu(f'cd {ROOT}/production && test ! -e {a} && mv -T {a}.incoming {a}')
    (D/(a+'-branch')).touch()

def schedule(a):
    return biu(f'''set -eu
cd {ROOT}
if test -s resume-{a}/id;then cat resume-{a}/id;exit 0;fi
test $(df -BG --output=avail .|tail -1|tr -dc 0-9) -ge 32
test "$(squeue -rhu harelsh2 -o '%i %R'|grep -vc JobHeldUser)" -lt 8 || exit 0
mkdir resume-{a}
sbatch --parsable --open-mode=append -J strict-{a} -o "$PWD/%x-%j.log" strict_A.sbatch {a} >resume-{a}/id
cat resume-{a}/id''').strip()

def publish(a):
    d=G/a
    if (d/'final').exists():return
    stage=D/'selected'/a
    stage.mkdir(exist_ok=True,parents=True)
    path=HOST+':'+ROOT+'/production/'+a+'/'
    for f in ['complete.json','events.jsonl','lineage.json','best.pt']:
        copy_remote(path+f,str(stage/f))
    meta=json.loads((stage/'complete.json').read_text())
    lineage=json.loads((stage/'lineage.json').read_text())
    r=audit(stage/'events.jsonl')
    assert r['stop'] and r['last']==meta['step'] and r['loss']==meta['best']<=lineage['incumbent']
    assert sha(stage/'best.pt')==meta['checkpoint']
    if meta['best']==lineage['incumbent']:assert meta['checkpoint']==lineage['hashes']['best.pt']
    prior=D/'prior'/a
    prior.mkdir(parents=True,exist_ok=True)
    for f in ('complete.json','best.pt','staged'):
        if (d/f).exists() and not (prior/f).exists():(d/f).rename(prior/f)
        if (stage/f).exists():copy_remote(str(stage/f),str(d/f))
    (d/'continued').touch()
    (d/'final').write_text(meta['checkpoint'])
    print('selected',a,meta['checkpoint'],flush=True)

def diagnostic(a):
    dest=D/'diagnostic'/a
    if (dest/'report.json').exists():return
    remote=ROOT+'/diagnostic/'+a
    result=biu(f"""set -e
cd {ROOT}/diagnostic
if test -s {a}/report.json;then echo complete
elif test ! -e {a} && test -s ../production/{a}/complete.json && test "$(squeue -rhu harelsh2 -o '%i %R'|grep -vc JobHeldUser)" -lt 8 && test $(df -BG --output=avail .|tail -1|tr -dc 0-9) -ge 32;then
 mkdir {a}
 sbatch --parsable -J diag-{a} -o "$PWD/%x-%j.log" strict_diagnostic.sbatch {a} >{a}/id
fi""")
    if result.strip()=='complete':
        dest.mkdir(parents=True,exist_ok=True)
        for f in ('alignment.npz','train_alignment.npz','report.json'):
            copy_remote(HOST+':'+remote+'/'+f,str(dest/f))

def tick():
    from strict_report import refresh
    refresh()
    status=pd.read_csv(BASE/'status.csv').set_index('arm')
    finished=biu(f'cd {ROOT};for a in A4 A5 B1 B2 B3 B4;do if test -s production/$a/complete.json;then echo $a;fi;done').split()
    for a in ['A4','A5','B1','B2','B3','B4']:
        try:
            d=G/a;d.mkdir(exist_ok=True)
            if not (d/'final').exists():
                if a in finished:publish(a)
                elif a.startswith('A') and status.loc[a,'state']=='complete':
                    # Local continuations use a separate branch. Never select a legacy stop.
                    decision=audit(BASE/(a+'.metrics.jsonl'))
                    if decision['stop'] and decision['last']>5524:
                        (d/'final').write_text(json.dumps(decision))
            if a.startswith('B') and (d/'final').exists() and (d/'verified').exists():
                diagnostic(a)
            if (d/'final').exists() and (d/'biu-job').exists() and not (d/'verified').exists():
                job=(d/'biu-job').read_text().strip()
                assert job.isdigit()
                biu(f'''set -e
if test "$(squeue -hu harelsh2 -o '%i %j %r'|grep '^{job} ' || true)" = "{job} gate-{a} JobHeldUser" && test "$(squeue -rhu harelsh2 -o '%i %R'|grep -vc JobHeldUser)" -lt 8;then
 test -s {ROOT}/production/{a}/complete.json
 scontrol release {job}
fi''')
        except Exception:traceback.print_exc()

if __name__=='__main__':
    D.mkdir(exist_ok=True)
    lock=(D/'control.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            with (DEST/"slots.lock").open("a") as slots:
                fcntl.flock(slots,fcntl.LOCK_EX)
                tick()
        except Exception:traceback.print_exc()
        time.sleep(100)
