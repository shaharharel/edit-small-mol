"""Single authorized handoff of the still-pending M1 shard to the idle A100-B."""
from a100_fallback import *
from biu_production import ssh
import re
m='M1';h='b';i=18;claim=registry/'M1-18';job='41966702'
assert (claim/'id').read_text().strip()==job and not (claim/'owner').exists()
rel=root/'release/M1.json';r=json.loads(rel.read_text())
assert r['qualified'] and r['sealed'] and sha(root/'protocol.json')==r['protocol_sha256']
lo,hi=r['shards'][i];ids={json.loads(z)['query_id'] for z in (root/'test_XG.jsonl').read_text().splitlines()[lo:hi]}
assert len(ids)==24
wd=(registry/'M1.staged').read_text().strip()
assert re.fullmatch('/private/chechik-lab/harelsh2/biu-experiments/sar12_M1_[a-z0-9]+',wd)
def unstarted():
 done={Path(k).stem for k in ssh(f'cd {wd}/sealed/M1 && ls *.json').split()}
 assert done and not ids&done and not (claim/'sealed.tar').exists()
unstarted()
digest=json.load(open(root/'selection_locked.json'))['weights']['M1']
remote(h,f"""set -eu;test ! -e M1-18;test "$(cat qa-HSY-diagnostic768/exit)" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test $(df -Pk .|awk 'END{{print $4}}') -gt 4194304
echo '{digest}  selected/M1/adapter_model.safetensors'|sha256sum -c -""")
assert ssh(f'squeue -h -j {job} -u $USER -o "%j %T"')=='s12_M1_18 PENDING'
assert ssh(f'scontrol hold {job} && squeue -h -u $USER -j {job} -o "%j %T %r %Q"')=='s12_M1_18 PENDING JobHeldUser 0'
unstarted()
assert ssh(f'squeue -h -u $USER -j {job} -o "%j %T %r %Q"')=='s12_M1_18 PENDING JobHeldUser 0'
(claim/'transfer-lock').mkdir()
(claim/'id').rename(claim/'prior-biu-id')
(claim/'owner').write_text('a100-b')
with tarfile.open(claim/'input.tar','w') as t:
 for src,key in [(root/'test_XG.jsonl','test_XG.jsonl'),(rel,'release/'+rel.name),(D/'ordered.py','ordered.py'),(D/'validate_chem.py','validate_chem.py'),(D/'validate_lm.py','validate_lm.py'),(D/'lm_budget.py','lm_budget.py')]:t.add(src,arcname=key)
model='/mnt/covfout/sarsmith'+('_e1' if h=='a' else '')+'/ckpt/OpenDFM__ChemDFM-v2.0-14B'
script='validate_chem.py'
if m in ('Qwen3-8B','MolOptAgent-7B'):
 model='/dev/shm/sar1229/'+m
 script='lm_budget.py' if r.get('max_new_tokens') in (384,768,1536) else 'validate_lm.py'
cmd=f"""set -eu; umask 077; mkdir {claim.name}; cd {claim.name}; tar xf -; ln -s ../selected selected
export SAR_RELEASE={sha(rel)} SAR_SHARD={i} PYTHONPATH=../{'autonomous/' if h=='a' else ''}src SAR_MODEL={model} SAR_TOKEN_LIMIT={r.get('max_new_tokens',0)}
(nohup bash -c 'exec 9>../../codex_gpu.lock; ( flock -n 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && $HOME/miniconda3/envs/quris/bin/python -Bu {script} {m} ); echo $? >exit' </dev/null >private.log 2>&1 & echo $! >pid)"""
with (claim/'input.tar').open('rb') as f:remote(h,cmd,stdin=f)
print(h,m,i,flush=True)
