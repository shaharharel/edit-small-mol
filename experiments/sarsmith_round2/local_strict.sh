#!/bin/bash
set -euo pipefail
base=/mnt/covfout/sarsmith
cd "$base/wave_1231/f18858bbb9"
case $(hostname -s) in
ai-gpu-a100) a=A4;path=/mnt/aigpu/be/wave_1231;src=$path/production/$a;;
ai-gpu-a100-b) a=A5;path=$HOME/wave_1231;src=$base/wave_1231/production/$a;;
*) exit 77;;
esac
dest=$path/strict-v1/production/$a
while ! test -s "$src/complete.json";do sleep 20;done
exec 9>"$base/codex_gpu.lock"
flock -w 7200 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
py=$HOME/miniconda3/envs/quris/bin/python
"$py" -Bu - "$src" "$dest" <<'PY'
import sys,json,hashlib,shutil
from pathlib import Path
from strict_wave import audit
src,out=map(Path,sys.argv[1:])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
if not out.exists():
    meta=json.loads((src/'complete.json').read_text())
    decision=audit(src/'events.jsonl')
    assert decision['last']==meta['step']==5524 and decision['loss']==meta['best'] and not decision['stop']
    assert meta['identity']['release']==json.loads(Path('../input/approved.json').read_text())
    last=next(e for e in reversed(list(map(json.loads,(src/'events.jsonl').read_text().splitlines()))) if e['event']=='checkpoint')
    files={p.name:sha(p) for p in src.iterdir() if p.is_file()}
    assert files['latest.pt']==last['sha256'] and files['best.pt']==meta['checkpoint']
    tmp=out.with_suffix('.prepare')
    tmp.mkdir(parents=True,exist_ok=True)
    for k in ('best.pt','latest.pt','events.jsonl','extended-5524.json'):
        if src.stat().st_dev==tmp.stat().st_dev and k.endswith('.pt'):
            if not (tmp/k).exists():(tmp/k).hardlink_to(src/k)
        else:shutil.copyfile(src/k,tmp/k)
        assert sha(tmp/k)==files[k]
    assert shutil.disk_usage(tmp).free>10*2**30
    for k in files:(src/k).chmod(0o444)
    src.chmod(0o555)
    (tmp/'lineage.json').write_text(json.dumps(dict(source=str(src),archive=str(src),hashes=files,step=5524,best_step=decision['best'],incumbent=meta['best'],policy='strict-v1')))
    tmp.rename(out)
    print('VERIFIED',decision,flush=True)
PY
test ! -e "$dest/complete.json"
echo "$dest" >output_path.next; mv output_path.next output_path
echo $$ >worker.pid
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
exec "$py" -Bu strict_wave.py --model "${model[0]}" --root ../input --name "$a" --out "$dest"
