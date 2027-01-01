"""Copy and independently verify the read-only original B archives off cluster."""
from pathlib import Path
import json,subprocess
from v20_dispatch import HOST, ROOT, BASE
from preserve_wave import sha

def mirror(a):
    d=BASE/'strict-v1'
    meta=json.loads((d/(a+'.json')).read_text())
    assert meta['archive']==ROOT+'/archive/'+a
    dest=d/'archive'/a
    if not dest.exists():
        tmp=dest.with_suffix('.incoming')
        tmp.mkdir(parents=True,exist_ok=True)
        subprocess.run(['rsync','-rt','--partial',HOST+':'+meta['archive']+'/',str(tmp)+'/'],check=True)
        for f,h in meta['hashes'].items():assert sha(tmp/f)==h
        assert json.loads((tmp/'approved.json').read_text())==json.loads((tmp/'complete.json').read_text())['identity']['release']
        for p in tmp.iterdir():p.chmod(0o444)
        tmp.rename(dest)
        dest.chmod(0o555)
    for f,h in meta['hashes'].items():assert sha(dest/f)==h
    print(a,'verified',flush=True)
if __name__=='__main__':
    for a in ['B1','B2','B3','B4']:mirror(a)
