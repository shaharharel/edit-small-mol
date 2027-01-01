from isolation import *
import hashlib,zipfile,json,io
root=P(__file__).resolve().parents[2]
files=json.loads((root/'FROZEN_MANIFEST.json').read_text())['files']
for i in range(630):
 n=f'extractor_{i:03}'
 d,h,cmd,env=isolate(n)
 data=(root/'dist'/(n+'.zip')).read_bytes()
 assert hashlib.sha256(data).hexdigest()==files[n+'.zip']['sha256']
 with zipfile.ZipFile(io.BytesIO(data)) as z:
  if not d.exists():z.extractall(d)
  assert all((d/k).read_bytes()==z.read(k) for k in z.namelist() if not k.endswith('/'))
 h.mkdir(exist_ok=True,mode=0o700)
 (h/'tmp').mkdir(exist_ok=True)
 if not (h/'auth.json').exists():(h/'auth.json').symlink_to(P.home()/'.codex/auth.json')
 assert not any((d/'answers').iterdir()) and not (h/'sessions').exists()
for i in range(630):
 n=f'extractor_{i:03}';d,h,cmd,env=isolate(n)
 other=f'extractor_{(i+1)%630:03}'
 blocked=[str(root/'COORDINATOR.md'),str(r/other/'ASSIGNMENT.md'),str(r/('home'+other)/'auth.json'),'/private/tmp/papers.ruVyQSKE/admin/audit.csv',str(root.parent/'v93_final100_results.zip')]
 test=sp.run(cmd+['/bin/sh','-c','test -r START_HERE_EXTRACTOR.md && test -r "$CODEX_HOME/auth.json" || exit 2; for p do if test -r "$p"; then exit 3; fi; done; exit 0','test',*blocked],cwd=d,env=env)
 assert test.returncode==0,(n,test.returncode)
print('630 assignments and sandbox checks passed')
