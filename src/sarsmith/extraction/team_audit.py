"""Summarize native dispatch metadata locally. Never export transcript content."""
import json,re,sys
from pathlib import Path
from collections import Counter,defaultdict
from .config import frozen

def audit(root):
    expected=Counter(r['session'] for p in frozen('history.json.gz')['publications'].values()
                     for r in p['readings'] if r['batch']=='B02')
    launches={}
    workers=defaultdict(set)
    for path in root.glob('*.jsonl'):
        with path.open('rb') as f:
            first=f.read(16384)
            if b'session-62f9cd2c' not in first and not path.name.startswith('62f9cd2c-'):
                continue
            f.seek(0)
            assignment=None
            models=set()
            for line in f:
                if b'"type":"assistant"' not in line and b'teammate-message' not in line:continue
                r=json.loads(line)
                msg=r.get('message',{})
                body=msg.get('content',[])
                if path.name.startswith('62f9cd2c-'):
                    if not isinstance(body,list):continue
                    for block in body:
                        if block.get('name')!='Agent':continue
                        i=block['input']
                        for sid in set(re.findall(r'claude_\d+',i.get('prompt','')))&expected.keys():
                            launches[block['id']]=(sid,r['timestamp'][:10],i.get('model','inherit'))
                elif r.get('teamName')=='session-62f9cd2c':
                    if isinstance(body,str) and '<teammate-message teammate_id="team-lead">' in body and not assignment:
                        ids=set(re.findall(r'claude_\d+',body))&expected.keys()
                        if len(ids)==1:assignment=ids.pop()
                    if msg.get('role')=='assistant' and msg.get('model') and msg['model']!='<synthetic>':
                        models.add(msg['model'])
            if assignment and models:workers[assignment].update(models)
    return dict(assigned=len(expected),dispatches=len(launches),dates=Counter(x[1] for x in launches.values()),
                requested=Counter(x[2] for x in launches.values()),distinct_dispatch=len(set(x[0] for x in launches.values())),
                worker_sessions=len(workers),assigned_readings_with_worker=sum(expected[s] for s in workers),
                worker_models=Counter(m for models in workers.values() for m in models))
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
