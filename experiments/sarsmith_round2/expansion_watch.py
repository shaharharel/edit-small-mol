"""Single-owner pilot retrieval, token replay and independently gated frozen jobs."""
import json,fcntl,subprocess,traceback,time,sys,os
from pathlib import Path
from wave_watch import gcp,biu,BASE
from gate_queue import scp,sha
from v20_dispatch import DEST,HOST,V
from frozen_wave import MATCH,FrozenArm,Arm,audit,verify_saved,panel,queries,decode,limits_for
from sarsmith_model.backbone import load_tokenizer

LOCAL=BASE/'expansion17'
REMOTE=V+'/../expansion17'
B='/home/shaharh_quris_ai/wave_1231/frozen-17'

def check(a,p):
    receipt=json.loads((p/'frozen_receipt.json').read_text())
    x=receipt['identity']
    assert x['arm']==a and x['matched']==MATCH[a] and x['adapter'] is None and 'A100' in receipt['gpu']
    for k,file in [('decoder','round2_decode.py'),('driver','frozen_wave.py'),('shared_driver','validation20.py')]:
        assert sha(LOCAL/'frozen'/file)==x[k]
    assert sha(BASE.parent/'dataset/validation.parquet')==x['validation']
    tok=load_tokenizer(str(next(Path.home().glob('.cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots/b3b1d21*'))))
    docs=[]
    for row in panel(queries(BASE.parent,'qualification'))[:8]:
        q=row['query_id']
        f=p/(q+'.json')
        assert sha(f)==receipt['hashes'][q]
        doc=json.loads(f.read_bytes())
        decode.LIMITS.update(limits_for(row['X']))
        verify_saved(doc,FrozenArm(a,MATCH[a]),row,x['checkpoint'],tok,20)
        docs.append(doc)
    evidence=audit(docs,Arm(MATCH[a]))
    assert evidence==receipt['checks'] and evidence['passed'] and len(receipt['hashes'])==8
    return receipt

def dispatch(a):
    p=LOCAL/a
    p.mkdir(exist_ok=True)
    gate=DEST/'gates'/a
    gate.mkdir(parents=True,exist_ok=True)
    if not (gate/'verified').exists():
        scp('b',['ai-gpu-a100-b:'+B+'/length-v5/'+a+'/*.json',p])
        record=check(a,p)
        subprocess.run(['rsync','-at',str(p)+'/',HOST+':'+REMOTE+'/pilot-'+a+'/'],check=True,timeout=180)
        biu(f"""set -eu; cd {REMOTE}
if ! test -e length-v5/{a}; then mv -T pilot-{a} length-v5/{a};fi
echo '{sha(p/"frozen_receipt.json")}  length-v5/{a}/frozen_receipt.json'|sha256sum -c -""")
        (gate/'tmp').write_text(json.dumps(record))
        os.replace(gate/'tmp',gate/'verified')
    with (DEST/'slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print(a,biu(f"""set -eu;cd {REMOTE}
test ! -s length-v5/{a}/qualification.json || {{ echo finished;exit; }}
q=$(squeue -rhu harelsh2 -o '%i %j %R')
if echo "$q"|grep -F 'v20-{a} ';then exit;fi
test "$(echo "$q"|grep -vc JobHeldUser)" -lt 8 || {{ echo capacity;exit; }}
test $(df -BG --output=avail .|tail -1|tr -dc 0-9) -ge 12
sha256sum -c SHA256SUMS >/dev/null
if test -e claim-{a};then
 j=$(cat claim-{a}/id)
 state=$(sacct -nX -j "$j" -o State -P |head -1)
 case "$state" in PREEMPTED|NODE_FAIL|TIMEOUT|BOOT_FAIL) ;; *) echo "review $j $state";exit;; esac
 test $(find claim-{a} -name 'retry-*'|wc -l) -lt 2
 mkdir claim-{a}/retry-$j
else mkdir claim-{a};fi
sbatch --parsable -J v20-{a} --open-mode=append -o {REMOTE}/%x-%j.log frozen_full.sbatch {REMOTE}/frozen_wave.py {a} >claim-{a}/next
mv claim-{a}/next claim-{a}/id
cat claim-{a}/id""").strip(),flush=True)

if __name__=='__main__':
    owner=(LOCAL/'monitor.lock').open('a')
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    count=0
    while True:
        try:
            info=gcp('b',f'cd {B}; for a in F1 F4 F5; do echo "$a $(cat $a.exit 2>/dev/null || echo waiting)";done;tail -1 after.log')
            print(time.ctime(),info,flush=True)
            for a in MATCH:
                if a+' 0' in info.splitlines():
                    try:dispatch(a)
                    except Exception:traceback.print_exc()
        except Exception:traceback.print_exc()
        try:
            state=gcp('a','cd /mnt/aigpu/be/wave_1231/dev17;tail -2 dev.log|cut -c1-240;df -h .|tail -1')
            print(time.ctime(),state,flush=True)
        except Exception:traceback.print_exc()
        if count%5==0:subprocess.run([sys.executable,str(Path(__file__).with_name('figures17.py'))])
        count+=1
        time.sleep(100)
