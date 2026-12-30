"""Resume a verified, interrupted same-machine shard only after a reboot."""
import json,shlex,time,subprocess,datetime
from biu_production import registry,root,sha
from a100_fallback import remote

def claims(h):
 return [o.parent for o in registry.glob('*/owner') if o.read_text().strip()=='a100-'+h and not any((o.parent/x).exists() for x in ('sealed.tar','delivered'))]

def ensure_vm(h,c):
 zone='us-central1-'+h;vm='ai-gpu-a100'+('-b' if h=='b' else '')
 def gc(*args):
  return subprocess.check_output(['gcloud','compute',*args],text=True,timeout=100).strip()
 state=gc('instances','describe',vm,'--zone',zone,'--format=value(status)')
 if state=='RUNNING':return True
 if state!='TERMINATED':raise RuntimeError(vm+' '+state)
 op=json.loads(gc('operations','list','--filter=targetLink~'+vm+'$','--sort-by=~insertTime','--limit=1','--format=json'))[0]
 if op['operationType']!='compute.instances.preempted' or op['status']!='DONE' or not op['targetLink'].endswith('/'+vm) or datetime.datetime.fromisoformat(op['insertTime']).timestamp() < (c/'owner').stat().st_mtime:raise RuntimeError('No matching preemption '+vm)
 if len(list(c.glob('boot-*.json')))>=3:raise RuntimeError('VM restart limit '+vm)
 f=c/('boot-'+str(int(time.time()))+'.json')
 f.write_text(json.dumps({'operation':op['name'],'time':time.time()}))
 gc('instances','start',vm,'--zone',zone)
 print('Restarted',vm,c.name,flush=True)
 return False

def reconcile(h,c):
 m,i=c.name.rsplit('-',1)
 assert m in ('M1','M3','M5','M0-Y','M0-HSY') and i.isdigit()
 release=root/'release'/(m+'.json');r=json.loads(release.read_text())
 assert r['sealed'] and r['qualified'] and r['protocol_sha256']==sha(root/'protocol.json')
 assert (c/'owner').read_text().strip()=='a100-'+h and not (c/'id').exists()
 lo,hi=r['shards'][int(i)]
 model='/mnt/covfout/sarsmith'+('_e1' if h=='a' else '')+'/ckpt/OpenDFM__ChemDFM-v2.0-14B'
 cmd=f"""set -eu
cd {c.name}
test -f pid
boot=$(awk '/^btime /{{print $2}}' /proc/stat)
n=$(find sealed/{m} -type f -name '*.json' 2>/dev/null|wc -l)
echo count=$n
if test -s exit; then echo exit=$(cat exit);exit;fi
if test $(stat -c %Y pid) -ge "$boot"; then kill -0 $(cat pid);echo alive;exit;fi
exec 8>recovery.lock
flock -n 8
test $(stat -c %Y pid) -lt "$boot"
test ! -e pid.before-$boot
test $(df -Pk .|awk 'END{{print $4}}') -gt 2097152
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
if pgrep -f '^bash /home/[^/]+/v93_driver5.sh' >/dev/null;then echo startup-busy;exit 3;fi
echo '{sha(release)}  release/{m}.json'|sha256sum -c -
echo '{sha(root/'test_XG.jsonl')}  test_XG.jsonl'|sha256sum -c -
$HOME/miniconda3/envs/quris/bin/python -B - <<'CHECK'
import json,pathlib
ids=[json.loads(l)['query_id'] for l in open('test_XG.jsonl')][{lo}:{hi}]
for f in pathlib.Path('sealed/{m}').glob('*.json'):
 a=json.load(f.open())['attempts']
 assert f.stem in ids and [r['attempt_index'] for r in a]==list(range(20)) and all(r['query_id']==f.stem for r in a)
CHECK
export SAR_RELEASE={sha(release)} SAR_SHARD={i} PYTHONPATH=../{'autonomous/' if h=='a' else ''}src SAR_MODEL={model}
cp pid pid.before-$boot
(nohup bash -c 'exec 9>../../codex_gpu.lock; (flock -w 60 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && $HOME/miniconda3/envs/quris/bin/python -Bu validate_chem.py {m}); echo $? >exit' 8>&- </dev/null >resume-$boot.log 2>&1 & echo $! >pid)
echo resumed=$(cat pid)"""
 out=remote(h,cmd,capture_output=True,text=True).stdout.strip()
 print(h,c.name,out,flush=True)
 if 'resumed=' in out:(c/('reboot-'+str(int(time.time())))).write_text(out)
 return out
