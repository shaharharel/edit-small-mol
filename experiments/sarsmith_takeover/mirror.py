"""Make the same, independently pinned molecular generator available on both GPUs."""
import subprocess,json,time,traceback,shlex
from biu_production import root,sha
def stage():
 q=json.loads((root/'queue.json').read_text());hashes={}
 for task in ('M3-M','M5-S','M3-R','M1','M5-H'):
  arm='P-H' if task=='M5-H' else task
  source='a' if task in q['lanes']['a'] else 'b'
  r=q[source]['tasks'].get(task,{})
  if not r.get('selected'):continue
  digest=r['sha256'];hashes[arm]=digest
  marker=root/'transfer'/(digest+'.on-a')
  if marker.exists():continue
  folder=shlex.quote(str(__import__('pathlib').Path(r['selected']).parent))
  transfer='cp '+folder+'/adapter_model.safetensors '+folder+'/adapter_config.json "$tmp/"' if source=='a' else 'tar xf - -C "$tmp"'
  cmd=f"""set -eu; cd /mnt/covfout/sarsmith/final1229; umask 077; mkdir -p selected;cd selected
if ! test -d {arm}; then
 test $(df -Pk .|awk 'END{{print $4}}') -gt 4194304
 tmp=$(mktemp -d ./stage.XXXXXXXX)
 {transfer}
 echo "{digest}  $tmp/adapter_model.safetensors"|sha256sum -c -
 test -s "$tmp/adapter_config.json"
 mv -T "$tmp" {arm}
fi
echo "{digest}  {arm}/adapter_model.safetensors"|sha256sum -c -"""
  with (root/'transfer'/(digest+'.tar') if source=='b' else __import__('pathlib').Path('/dev/null')).open('rb') as f:
   subprocess.run(['gcloud','compute','ssh','ai-gpu-a100','--zone=us-central1-a','--tunnel-through-iap','--command',cmd],stdin=f,check=True,timeout=1200)
  marker.write_text(arm)
 if len(hashes)==5:
  (root/'a-selected.ok').write_text(json.dumps(hashes))
  return True
while True:
 try:
  if stage():break
 except Exception:traceback.print_exc()
 time.sleep(90)
