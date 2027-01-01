"""Read-only local audit. Emit aggregate evidence and pseudonymous IDs only."""
from pathlib import Path
import json,sys,hashlib,re
from .config import HERE,sha,BUNDLE,require

def audit(root,logs,stage):
    original=(HERE/'frozen/WORKER_PROMPT_MATURED_longest.txt').read_bytes()
    files={p.name:p for p in BUNDLE.iterdir() if p.name in ('RULES.md','DISPATCH_BRIEF.md','CLARIFICATIONS.md','check_my_submission.py')}
    files['START_HERE_EXTRACTOR.md']=HERE/'START_HERE_EXTRACTOR.md'
    for ws in sorted(stage.glob('b03_00[0-4]')):
        brief=(ws/'EXTRACTOR_BRIEF.md').read_bytes()
        expected=re.sub(b'(?m)^WORKSPACE: .+$',b'WORKSPACE: '+str(ws).encode(),original)
        seed=root/'workspaces'/ws.name
        originals=[p for p in seed.rglob('*') if p.is_file() and 'answers' not in p.relative_to(seed).parts]
        copies=[ws/p.relative_to(seed) for p in originals]
        row=dict(workspace=ws.name,brief_exact=brief==expected,files=len(copies),
                 inputs_match=all(q.exists() and sha(p)==sha(q) for p,q in zip(originals,copies)),
                 pinned=sum(any(q.name==n and sha(q)==sha(p) for q in copies) for n,p in files.items()))
        models=set()
        wrappers=set()
        receipt=False
        for f in logs.glob('*.jsonl'):
            with f.open('rb') as fp:
                if ('"agentName":"claude_'+ws.name+'"').encode() not in fp.read(16384):continue
                fp.seek(0)
                for line in fp:
                    r=json.loads(line)
                    if r.get('teamName')!='session-731ae326':continue
                    msg=r.get('message',{})
                    c=msg.get('content')
                    if msg.get('role')=='assistant' and msg.get('model'):models.add(msg['model'])
                    if msg.get('role')!='user':continue
                    if isinstance(c,str) and 'EXTRACTOR_BRIEF' in c:
                        wrappers.add(hashlib.sha256(c.replace(str(ws),'{workspace}').encode()).hexdigest())
                    if isinstance(c,list):
                        receipt |= any(x.get('type')=='tool_result' and brief.decode().strip() in str(x.get('content')) for x in c)
        yield dict(row,models=sorted(models),full_text_received=receipt,wrapper=sorted(wrappers))
if __name__=='__main__':
    rows=list(audit(*map(Path,sys.argv[1:])))
    print(json.dumps(rows,indent=2))
    require(len(rows)==5 and all(x['brief_exact'] and x['inputs_match'] and x['pinned']==5 and x['full_text_received'] for x in rows),'pilot mismatch')
