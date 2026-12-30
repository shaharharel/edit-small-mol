"""Retry only terminal infrastructure failures with a verified partial query set."""
import json, time, hashlib
from pathlib import Path

def retryable(root, claim, release, work, ssh, current, progress):
    jid=(claim/'id').read_text().strip()
    if jid in current or not jid.isdigit() or time.time()-progress.get('checked',0)>420:
        return False
    job=progress.get('jobs',{}).get(jid,{})
    if job.get('state')=='FAILED':
        if not claim.name.startswith('DrugAssist-') or not (claim/('tokenizer-fixed.'+jid)).is_file():return False
    if job.get('claim')!=claim.name or job.get('state') not in ('NODE_FAIL','PREEMPTED','TIMEOUT','FAILED'):
        return False
    if (claim/'retrying').exists() or len(list(claim.glob('prior.*')))>=3:
        return False
    spec=json.loads(release.read_text())
    m=spec['model']
    i=int(claim.name.rsplit('-',1)[1])
    assert claim.name==f'{m}-{i}' and work.startswith('/private/chechik-lab/harelsh2/biu-experiments/sar12_')
    assert all(c.isalnum() or c in '/_-.' for c in work)
    lo,hi=spec['shards'][i]
    expected={json.loads(line)['query_id']+'.json' for line in (root/'test_XG.jsonl').read_text().splitlines()[lo:hi]}
    assert len(expected)==hi-lo
    lines=ssh(f'cd {work} && sha256sum release/{m}.json && if test -d sealed/{m}; then find sealed/{m} -maxdepth 1 -type f -name "*.json" -printf "%f %s\\n"; fi').splitlines()
    assert lines[0].split()[0]==hashlib.sha256(release.read_bytes()).hexdigest()
    found={name:int(size) for line in lines[1:] for name,size in [line.split()] if name in expected}
    if len(found)==len(expected) or not all(found.values()):return False
    history=[json.loads(f.read_text()) for f in claim.glob('prior.*')]
    if job['state']=='TIMEOUT' and len(found)<=max([r['count'] for r in history]+[0]):return False
    with (claim/'retrying').open('x') as f:
        json.dump(dict(id=jid,state=job['state'],count=len(found),time=time.time()),f)
    return True
