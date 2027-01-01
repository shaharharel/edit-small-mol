"""Transfer an already-started pending BIU validation job without repeating queries."""
import json,subprocess,tarfile,tempfile,fcntl,re
from flex_control import status,launch,biu,G,DEST,ROOT,V,sha,ssh,path,prediction_dir,validate

def move(h,a):
    assert status(h,a)=='ready'
    d=path(h,a)
    src=prediction_dir(a)
    owner=G/a/'gcp-owner'
    assert not owner.exists()
    job=biu(f'cat {V}/claim-{a}/id').strip()
    assert job.isdigit()
    proof=json.loads((src/'a100.json').read_text())
    assert validate(proof,a,json.loads((G/a/'complete.json').read_text()))
    files=sorted(p.name for p in src.glob('*.json') if re.fullmatch('[a-f0-9]{32}.json',p.name))
    assert 8<len(files)<308
    for f in files:
        r=json.loads((src/f).read_text())
        assert r['model']==a and r['query_id']==f[:-5] and r['checkpoint']==proof['launch']['checkpoint'] and len(r['attempts'])==20
    manifest=''.join(sha(src/f)+'  '+f+'\n' for f in files)
    files+=['a100.json','panel.json']
    with tempfile.TemporaryFile() as tmp:
        with tarfile.open(fileobj=tmp,mode='w') as tar:
            for f in files:tar.add(src/f,arcname=f)
        tmp.seek(0)
        subprocess.run(ssh(h,f"""set -e;cd {d};test ! -e owner;mkdir -p length-v5/{a};cd length-v5/{a};tar xf -;sha256sum -c --quiet <<'HASHES'
{manifest}HASHES
test $(ls ????????????????????????????????.json|wc -l) -eq {len(files)-2}"""),stdin=tmp,check=True,timeout=300)
    with (DEST/'slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not owner.exists()
        result=biu(f"""set -eu;cd {ROOT}/length-v5/{a}
test "$(squeue -hj{job} -o '%u %j %T')" = 'harelsh2 v20-{a} PENDING'
test "$(cat {V}/claim-{a}/id)" = {job}
exec 9>worker.lock;flock -n 9
test "$(sha256sum ????????????????????????????????.json | sha256sum |cut -d' ' -f1)" = "$(cat <<'HASHES' |sha256sum|cut -d' ' -f1
{manifest}HASHES
)"
scontrol hold {job}
test "$(squeue -hj{job} -o '%j %T %r')" = 'v20-{a} PENDING JobHeldUser'
echo owned""")
        assert result.strip()=='owned'
        owner.write_text(h)
        print('claimed',a,job,len(files)-2,flush=True)
    launch(h,a)
if __name__=='__main__':move('a','A6')
