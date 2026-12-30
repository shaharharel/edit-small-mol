"""Bounded restarts for owned terminal shards. Never change candidate identities."""
import time,shlex,json
from pathlib import Path
from biu_production import root,sha
def resume(claim,run,h,raw):
 m,i=claim.name.rsplit('-',1)
 if raw[1] in ('active','missing') or not (claim/'owner').read_text().strip()=='a100-'+h:return
 if m not in ['M0-Y','M0-HSY','M1','M3','M5']:return
 history=list(claim.glob('resume-*.json'))
 if len(history)>=2 or history and time.time()-max(x.stat().st_mtime for x in history)<300:return
 rel=root/'release'/(m+'.json')
 if json.loads(rel.read_text())['protocol_sha256']!=sha(root/'protocol.json'):return
 model='/mnt/covfout/sarsmith'+('_e1' if h=='a' else '')+'/ckpt/OpenDFM__ChemDFM-v2.0-14B'
 tag=str(len(history)+1)
 cmd=f"""set -eu; cd {claim.name}; test -f exit; test ! -e exit.retry{tag}
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test $(df -Pk .|awk 'END{{print $4}}') -gt 2097152
echo '{sha(rel)}  release/{m}.json'|sha256sum -c -
if test -d sealed/{m}; then test $(find sealed/{m} -name '*.json' -size 0|wc -l) -eq 0; fi
export SAR_RELEASE={sha(rel)} SAR_SHARD={int(i)} PYTHONPATH=../{'autonomous/' if h=='a' else ''}src SAR_MODEL={model}
mv exit exit.retry{tag}
(nohup bash -c 'exec 9>../../codex_gpu.lock; (flock -w 60 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && $HOME/miniconda3/envs/quris/bin/python -Bu validate_chem.py {m}); echo $? >exit' </dev/null >retry{tag}.log 2>&1 & echo $! >pid)"""
 run(h,cmd)
 (claim/('resume-'+tag+'.json')).write_text(json.dumps({'at':time.time(),'before':raw}))
 return True
