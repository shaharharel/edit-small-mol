"""Seal the completed source tree and branch only after an independent copy audit."""
import json, hashlib, os, shutil, sys
from pathlib import Path

def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(4<<20),b''): h.update(buf)
        return h.hexdigest()

def snapshot(root,name):
    src=root/'production'/name
    dst=root/'strict-v1'/ 'production'/name
    archive=root/'strict-v1'/'archive'/name
    meta=json.loads((src/'complete.json').read_text())
    events=[json.loads(x) for x in (src/'events.jsonl').open()]
    last=next(x for x in reversed(events) if x['event']=='checkpoint')
    best=min((x for x in events if x['event']=='evaluation' and x['step']),key=lambda e:e['common']['query_y'])
    assert best['common']['query_y']==meta['best']
    if name.startswith('B'):
        assert last['step']==3500 and best['step']==dict(B1=3300,B2=3400,B3=3300,B4=3500)[name]
    assert shutil.disk_usage(root).free > 32*2**30
    files={p.name:sha(p) for p in src.iterdir() if p.is_file()}
    assert files['latest.pt']==last['sha256'] and files['best.pt']==meta['checkpoint']
    assert files['best.pt']==next(x['sha256'] for x in reversed(events) if x['event']=='best')
    assert meta['identity']['release']==json.loads((root/'input/approved.json').read_text())
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        tmp=archive.with_suffix('.copy')
        shutil.copytree(src,tmp)
        shutil.copy2(root/'input/approved.json',tmp/'approved.json')
        shutil.copy2(root/'input/dataset/SHA256SUMS',tmp/'dataset.sha256')
        tmp.rename(archive)
    for k,v in files.items():
        assert sha(archive/k)==v
    lineage=dict(source=str(src),archive=str(archive),step=last['step'],incumbent=meta['best'],best_step=best['step'],hashes=files,policy='strict-v1')
    for tree in [src,archive]:
        for p in tree.iterdir():
            if p.is_file(): p.chmod(0o444)
        tree.chmod(0o555)
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix('.prepare')
    tmp.mkdir()
    for k in ('latest.pt','best.pt','events.jsonl'):
        shutil.copyfile(archive/k,tmp/k)
        assert sha(tmp/k)==files[k]
    (tmp/'lineage.json').write_text(json.dumps(lineage,indent=2))
    tmp.rename(dst)
    print(name,json.dumps(lineage),flush=True)
if __name__=='__main__':
    for name in sys.argv[2:]:snapshot(Path(sys.argv[1]),name)
