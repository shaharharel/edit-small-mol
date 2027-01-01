"""Transfer only pending jobs after a staged worker verifies GPU and files."""
import fcntl,json,os,subprocess,tempfile,tarfile,time,traceback
from flex_stage import path,ssh,D,root
from gate_queue import G,sha,validate
from v20_dispatch import BASE,ROOT,HOST,DEST,prediction_dir,V
from wave_watch import gcp,biu
from strict_wave import audit
from strict_control import copy_remote

QUEUE={'a':['A6'],'b':['A3']}
JOBS={'A6':('41971504','pep-A6'),'A3':('41971505','pep-A3')}

def status(h,a):
    d=path(h,a)
    return gcp(h,f'''set -e;cd {d};test -f ready
if test -s pid && kill -0 $(cat pid) 2>/dev/null && grep -q '{d}' /proc/$(cat pid)/cmdline;then echo active
elif test -s exit && test "$(cat exit)" != 75;then cat exit
elif ! test -f "$(cat {root}/f18858bbb9/output_path)/complete.json" || ! flock -n {root}/../codex_gpu.lock true || test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)";then echo busy
else sha256sum -c --quiet files.sha256;echo ready;fi''').strip()

def transfer_panel(h,a):
    src=prediction_dir(a)
    proof=json.loads((src/'a100.json').read_text())
    assert validate(proof,a,json.loads((G/a/'complete.json').read_text()))
    files=[q+'.json' for q in proof['hashes']]+['a100.json','panel.json']
    assert all(sha(src/(q+'.json'))==v for q,v in proof['hashes'].items())
    cmd=f"set -e;cd {path(h,a)};test ! -e owner;mkdir -p length-v5/{a};cd length-v5/{a};tar xf -;sha256sum -c --quiet <<'HASHES'\n"+''.join(sha(src/f)+'  '+f+'\n' for f in files)+'HASHES'
    with tempfile.TemporaryFile() as tmp:
        with tarfile.open(fileobj=tmp,mode='w') as tar:
            for f in files:tar.add(src/f,arcname=f)
        tmp.seek(0)
        subprocess.run(ssh(h,cmd),stdin=tmp,check=True,timeout=300)

def reserve(h,a):
    j,n=JOBS[a]
    owner=G/a/'gcp-owner'
    if owner.exists():return owner.read_text()==h
    full=n=='v20-'+a
    if full:transfer_panel(h,a)
    guard=(f'''test "$(find {ROOT}/length-v5/{a} -name '????????????????????????????????.json'|wc -l)" -eq 8''' if full else f'test ! -e {ROOT}/length-v5/{a}/worker.lock')
    with (DEST/'slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not biu(f"""set -e
if test "$(squeue -hj{j} -o '%u %j %T')" = 'harelsh2 {n} PENDING' && {guard};then
 test "$(sacct -X -nP -j{j} -o Start |head -1)" = Unknown
 scontrol hold {j}
 test "$(squeue -hj{j} -o '%j %T %r')" = '{n} PENDING JobHeldUser'
 echo owned
fi""").strip().endswith('owned'):return False
        owner.write_text(h)
        print('reserved',h,a,j,flush=True)
    return True

def launch(h,a):
    d=path(h,a)
    gcp(h,f"""cd {d} || exit 1; echo {h} >owner; nohup bash -c 'bash flex_gcp.sh {d} {a}; echo $? >exit' >>run.log 2>&1 </dev/null & echo $!""")

def pull(h,remote,files,dest):
    if not files:return
    dest.mkdir(parents=True,exist_ok=True)
    assert all(f.replace('.','').replace('-','').isalnum() and not f.startswith('.') for f in files)
    with tempfile.TemporaryFile() as f:
        subprocess.run(ssh(h,'cd '+remote+' && tar cf - '+' '.join(files)),stdout=f,check=True,timeout=1800)
        f.seek(0)
        with tarfile.open(fileobj=f) as tar:
            for m in tar:
                assert m.isfile() and m.name in files
                tmp=dest/(m.name+'.partial')
                with tmp.open('wb') as out:__import__('shutil').copyfileobj(tar.extractfile(m),out)
                tmp.replace(dest/m.name)

def sync(h,a,done):
    d=path(h,a)
    remote=d+'/length-v5/'+a
    dest=prediction_dir(a)
    names=gcp(h,f'if test -d {remote}; then cd {remote};find . -maxdepth 1 -name "*.json" -printf "%f\\n";fi').splitlines()
    pull(h,remote,[f for f in names if not (dest/f).exists()],dest)
    if (dest/'a100.json').exists():
        proof=json.loads((dest/'a100.json').read_text())
        assert validate(proof,a,json.loads((G/a/'complete.json').read_text()))
        assert all(sha(dest/(q+'.json'))==v for q,v in proof['hashes'].items())
        (G/a/'verified').write_text(sha(dest/'a100.json'))
    if not done:return
    assert len(list(dest.glob('????????????????????????????????.json')))==308
    copy_remote(str(dest)+'/',HOST+':'+ROOT+'/length-v5/'+a+'/')
    (D/(a+'.gcp-complete')).touch()

def tick(h):
    for a in QUEUE[h]:
        if (D/(a+'.gcp-failed')).exists() or (D/(a+'.gcp-complete')).exists() or not (D/(h+'-'+a+'.staged')).exists():continue
        owner=G/a/'gcp-owner'
        if not owner.exists() and (G/a/'verified').exists():
            full=biu(f'if test -s {V}/claim-{a}/id;then cat {V}/claim-{a}/id;fi').strip()
            if not full.isdigit():continue
            JOBS[a]=(full,'v20-'+a)
        if not owner.exists() and biu(f"squeue -hu harelsh2 -o '%i %T' | grep '^{JOBS[a][0]} ' || true").strip()!=JOBS[a][0]+" PENDING":continue
        state=status(h,a)
        print(time.ctime(),h,a,state,flush=True)
        if state=='busy':return
        if state=='ready':
            if not reserve(h,a):continue
            launch(h,a)
        elif state in ('active','0','42'):
            sync(h,a,state=='0')
            if state=='42':
                print('qualification failure',a,flush=True)
                (D/(a+'.gcp-failed')).touch()
                continue
        else:raise RuntimeError((h,a,state))
        return

if __name__=='__main__':
    lock=(D/'flex.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        for h in QUEUE:
            try:tick(h)
            except Exception:traceback.print_exc()
        time.sleep(75)
