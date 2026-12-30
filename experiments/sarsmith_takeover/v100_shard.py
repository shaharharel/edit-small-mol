"""Exclusive V100 assignment. Only the execution-host assertion differs from the Slurm worker."""
from pathlib import Path
from biu_production import root,registry,sha
import os,subprocess,json,sys,tarfile
d=Path(__file__).parent
release=root/'release/DrugAssist.json'
r=json.loads(release.read_text())
p=root/'protocol.json'
cfg=json.loads(p.read_text())
assert r['protocol_sha256']==sha(p) and r['identity']==sha(root/'qualification/DrugAssist.evidence')
assert all(sha(Path(k))==v for k,v in cfg['code_hashes'].items())
assert cfg['protocol']=='frozen' and r['qualified'] and r['sealed']
index=int(sys.argv[1])
lo,hi=r['shards'][index]
claim=registry/('DrugAssist-'+str(index))
if claim.exists():
 assert index in (8,9,10) and (claim/'prior-biu-id').read_text().strip()=={8:'41957122',9:'41957152',10:'41957195'}[index] and not (claim/'id').exists()
 (claim/'transfer-lock').mkdir()
else:claim.mkdir()
(claim/'owner').write_text('ai-gpu us-central1-c')
src=(d/'ordered.py').read_text().splitlines()
assert sum(x.startswith('    assert any(x in gpu') for x in src)==1
code='\n'.join("    assert 'V100' in gpu and name=='DrugAssist' and Path('/run/sarsmith_once_1229').exists() and os.uname().nodename.split('.')[0]=='ai-gpu'" if x.startswith('    assert any(x in gpu') else x for x in src)+'\n'
(claim/'ordered.py').write_text(code)
(claim/'manifest.json').write_text(json.dumps(dict(host='ai-gpu',runtime_sha256=sha(claim/'ordered.py'),release_sha256=sha(release),first=lo,end=hi)))
with tarfile.open(claim/'stage.tar','w') as t:
 for file,target in [(claim/'ordered.py','ordered.py'),(d/'validate_lm.py','validate_lm.py'),(release,'release/DrugAssist.json'),(root/'test_XG.jsonl','test_XG.jsonl')]:
  t.add(file,arcname=target)
cmd=f"""set -eu; umask 077; cd ~/sar1229; test -f /run/sarsmith_once_1229; test "$(hostname -s)" = ai-gpu
test $(df -Pk .|awk 'END{{print $4}}') -gt 3145728
mkdir shard{index};cd shard{index};tar xf -
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(nohup bash -c 'exec 9>../gpu.lock; flock -n 9 || exit 75; export PYTHONPATH=../src SAR_MODEL=$HOME/_lm_checkpoints_baselines/blazerye__DrugAssist-7B SAR_SHARD={index} SAR_RELEASE={sha(release)}; $HOME/miniconda3/envs/quris/bin/python -Bu validate_lm.py DrugAssist; echo $? >exit' </dev/null >private.log 2>&1 & echo $! >pid)
cat pid"""
with (claim/'stage.tar').open('rb') as f:
 subprocess.run(['gcloud','compute','ssh','ai-gpu','--zone=us-central1-c','--tunnel-through-iap','--command',cmd],stdin=f,check=True)
