"""Reconstruct original native worker receipts by matching team-lead messages."""
from .config import *
import re,collections
def revisions(root):
    papers=collections.defaultdict(list)
    for doc,p in frozen('history.json.gz')['publications'].items():
        for r in p['readings']:
            if r['batch']=='B02':papers[r['session']].append(doc)
    calls={}
    counts=collections.Counter()
    prompts={}
    for line in next(root.glob('62f9cd2c-*.jsonl')).open():
        if '"name":"Agent"' not in line:continue
        r=json.loads(line)
        for b in r.get('message',{}).get('content',[]):
            if type(b)!=dict or b.get('name')!='Agent':continue
            i=b['input']
            if i.get('description','').startswith('Extract '):counts[r['type']]+=1
            prompt=i.get('prompt','')
            ids=sorted(set(re.findall('claude_[0-9]+',prompt)) & papers.keys())
            if not ids or '/workspaces/claude_' not in prompt:continue
            h=hashlib.sha256(prompt.encode()).hexdigest()
            prompts[h]=prompt
            if r['type']=='assistant':calls[b['id']]=dict(workspaces=ids,sha256=h,time=r.get('timestamp'),requested=i.get('model','inherit'))
    receipts=collections.defaultdict(set)
    for f in root.glob('*.jsonl'):
        with f.open('rb') as fp:
            if b'session-62f9cd2c' not in fp.read(16384):continue
            fp.seek(0)
            for line in fp:
                if b'teammate-message' not in line:continue
                r=json.loads(line)
                c=r.get('message',{}).get('content')
                if r.get('teamName')!='session-62f9cd2c' or not isinstance(c,str) or not c.startswith('<teammate-message teammate_id="team-lead">'):continue
                t=c.split('\n',1)[-1].rsplit('</teammate-message>',1)[0]
                for x in (t,t.removesuffix('\n'),t.strip()):
                    h=hashlib.sha256(x.encode()).hexdigest()
                    if h in prompts:
                        receipts[h].add(f.stem)
                        break
    archive={}
    coverage=collections.Counter()
    for row in calls.values():
        h=row['sha256']
        text=prompts[h]
        profile=re.sub(r'/Users/[^\s`]+/workspaces/claude_\d+','{workspace}',text)
        key=hashlib.sha256(profile.encode()).hexdigest()
        archive[key]=profile
        row.update(template=key,receipt=bool(receipts[h]),audits='THREE AUDITS' in text,docs={s:papers[s] for s in row['workspaces']})
    for sid in papers:
        rows=[r for r in calls.values() if sid in r['workspaces']]
        coverage['sessions']+=1
        coverage['receipt']+=any(r['receipt'] for r in rows)
        coverage['three_audits']+=any(r['receipt'] and r['audits'] for r in rows)
    print(counts,coverage,len(calls),len(archive))
    print('paths',sum('/Users/' in p for p in archive.values()))
    return list(calls.values()),archive
if __name__=='__main__':
    calls,archive=revisions(Path(sys.argv[1]))
    for name,data in [('dispatch',calls),('templates',archive)]:
        (Path(sys.argv[2])/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(data,sort_keys=True,ensure_ascii=False).encode(),mtime=0))
