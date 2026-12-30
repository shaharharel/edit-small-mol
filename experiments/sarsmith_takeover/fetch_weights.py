import sys,os,hashlib,shutil,time,requests,concurrent.futures
from pathlib import Path
from sarsmith_eval.baselines.lm import adapters as a
name=sys.argv[1]
ck={'MolOptAgent-7B':a.MOLOPT_SINGLE_TURN,'DrugAssist':a.DRUGASSIST}[name].checkpoint
base=Path(os.environ.get('SAR_CACHE','/dev/shm/sar1229'))/name
base.mkdir(parents=True,exist_ok=True)
def fetch(filename):
 w=next((w for w in ck.weight_files if w.path==filename),None)
 dest=base/filename
 part=base/(filename+'.resume')
 if not dest.exists():
  for _ in range(500):
   start=part.stat().st_size if part.exists() else 0
   if w and start==w.size_bytes:break
   end=min(w.size_bytes,start+32*1024**2)-1 if w else None
   if shutil.disk_usage(base).free<2**30:raise IOError('storage')
   try:
    with requests.get('https://huggingface.co/'+ck.repo_id+'/resolve/'+ck.revision+'/'+filename,headers={'Range':f'bytes={start}-{end}'} if w else {},stream=True,timeout=(20,90)) as r:
     r.raise_for_status()
     if w and (r.status_code!=206 or r.headers['Content-Range']!=f'bytes {start}-{end}/{w.size_bytes}'):raise ValueError('range mismatch')
     with part.open('ab' if w else 'wb') as f:
      for chunk in r.iter_content(2**20):f.write(chunk)
    if not w:break
   except Exception as exc:
    print(filename,start,type(exc).__name__,flush=True);time.sleep(4)
  else:raise RuntimeError(filename)
  part.rename(dest)
 if w:
  h=hashlib.sha256()
  with dest.open('rb') as f:
   for chunk in iter(lambda:f.read(2**22),b''):h.update(chunk)
  assert h.hexdigest()==w.sha256
 print('verified',filename,flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 list(pool.map(fetch,list(ck.aux_files)+[w.path for w in ck.weight_files]))
