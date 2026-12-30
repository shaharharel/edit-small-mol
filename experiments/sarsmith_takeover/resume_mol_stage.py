"""Resume pinned BIU weights on A100-A without accepting partial downloads."""
import concurrent.futures,subprocess,shlex,time
from sarsmith_eval.baselines.lm.adapters import MOLOPT_SINGLE_TURN
ck=MOLOPT_SINGLE_TURN.checkpoint
src='/private/chechik-lab/harelsh2/models/little1d__MolOptAgent-7B-9873d26'
dst='/dev/shm/mol-native-1230'
def g(cmd):
 return ['gcloud','compute','ssh','ai-gpu-a100','--zone=us-central1-a','--tunnel-through-iap','--command',f'cd {dst} && '+cmd]
def biu(cmd):
 return ['ssh','-oBatchMode=yes','-oConnectTimeout=10','-oServerAliveInterval=15','harelsh2@slurm-login.lnx.biu.ac.il',f'cd {src} && '+cmd]
def stream(start,end):
 with subprocess.Popen(start,stdout=subprocess.PIPE) as p:
  code=subprocess.call(end,stdin=p.stdout);p.stdout.close()
  if p.wait() or code:raise RuntimeError('transfer interrupted')
def stage(w):
 f=w.path
 for n in range(4):
  try:
   size=int(subprocess.check_output(g(f'if test -s {f};then echo {w.size_bytes};else stat -c %s {f}.resume 2>/dev/null || echo 0;fi'),timeout=60))
   assert 0<=size<=w.size_bytes
   if size<w.size_bytes:
    stream(biu(f'tail -c +{size+1} {f}'),g(f'flock -n {f}.lock bash -c "touch {f}.resume && test \\$(stat -c %s {f}.resume) = {size} && cat >>{f}.resume"'))
   subprocess.run(g(f'file={f}.resume; if test -s {f};then file={f};fi; echo "{w.sha256}  $file"|sha256sum -c - && if test "$file" != "{f}";then mv "$file" {f};fi'),check=True)
   return
  except (RuntimeError,subprocess.SubprocessError):
   if n==3:raise
   time.sleep(20*(n+1))
if __name__=='__main__':
 subprocess.run(g("test $(df -Pm .|awk 'END{print $4}') -gt 15500"),check=True)
 with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(stage,ck.weight_files))
 stream(biu('tar cf - '+shlex.join(ck.aux_files)),g('tar xf -'))
 subprocess.run(g('touch verified'),check=True)
