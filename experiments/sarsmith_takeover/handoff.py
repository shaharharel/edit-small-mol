"""Transfer only selected adapters. Verify the archive on both hosts, publish atomically."""
import re,subprocess,sys,json,os,shlex,hashlib
from pathlib import Path
def remote(host,cmd):
 return ['gcloud','compute','ssh','ai-gpu-a100'+('-b' if host=='b' else ''),'--zone=us-central1-'+host,'--tunnel-through-iap','--command','cd /mnt/covfout/sarsmith/final1229 && '+cmd]
def run(src,key,path,sha):
 assert src in ('a','b') and key in ('M3-R','M5-S','P-H','M3-M','M1')
 assert re.fullmatch('[0-9a-f]{64}',sha) and Path(path).name=='adapter_model.safetensors'
 td=Path.home()/'Documents/SARsmith/final/transfer'
 td.mkdir(exist_ok=True,mode=0o700)
 dest=td/(sha+'.tar')
 if not dest.exists():
  with dest.with_suffix('.part').open('wb') as f:
   subprocess.run(remote(src,'cd '+shlex.quote(str(Path(path).parent))+' && tar cf - adapter_model.safetensors adapter_config.json'),stdout=f,check=True,timeout=600)
  dest.with_suffix('.part').replace(dest)
 with dest.open('rb') as f:
  subprocess.run(remote('b',f"""set -e; umask 077; mkdir -p selected; cd selected
if test -e {key}; then cd {key}; echo "{sha}  adapter_model.safetensors" | sha256sum -c -; exit; fi
test $(df -Pk .|awk 'END{{print $4}}') -gt 3145728
t=$(mktemp -d ./incoming.XXXXXXXX); cd "$t"; tar xf -; echo "{sha}  adapter_model.safetensors" | sha256sum -c -
test -s adapter_config.json; cd ..; mv -T "$t" {key}"""),stdin=f,check=True,timeout=600)
 import tarfile
 selected=td.parent/'selected'/key
 selected.mkdir(parents=True,exist_ok=True)
 with tarfile.open(dest) as archive:
  for fname in ['adapter_model.safetensors','adapter_config.json']:
   member=archive.getmember(fname)
   assert member.isfile()
   data=archive.extractfile(member).read()
   if fname.endswith('safetensors'):assert hashlib.sha256(data).hexdigest()==sha
   target=selected/fname
   if target.exists():assert target.read_bytes()==data
   else:target.write_bytes(data)
 (td/(sha+'.ok')).write_text(key)
if __name__=='__main__':run(*sys.argv[1:])
