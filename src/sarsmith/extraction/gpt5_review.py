"""Offline comparison of the first archived GPT workspace and its CLI replay."""
from .config import Path, read, sha, require
from .config import NAME, HERE, verify, write
from .preparation import hashes
import zipfile
import argparse
import re
import pandas as pd


def stage_fixture(b, source):
    require(b.name=='B98' and not b.exists(), 'use a fresh isolated B98 fixture path')
    archive=source/'dist/extractor_000.zip'
    digest=sha(archive)
    require(digest==read(source/'FROZEN_MANIFEST.json')['files'][archive.name]['sha256'], 'unexpected ZIP')
    sid='b98_000'
    ws=b/'readers'/sid
    b.mkdir(mode=0o700,parents=True)
    ws.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            require((ws/name).resolve().is_relative_to(ws.resolve()), 'unsafe ZIP member')
        z.extractall(ws)
    docs=sorted(p.stem for p in (ws/'tasks').glob('*.json'))
    require(len(docs)==5 and not any((ws/'answers').iterdir()), 'unexpected fixture')
    require(all(read(source/'work/results/extractor_000/checkpoints'/f'{d}.json')['passed']
                for d in docs), 'missing historical pass')
    m=dict(reader='gpt',model='gpt-6.1-terra',sessions={sid:docs},papers=docs,duplicates=[],
           execution='gpt3k',operations=sha(HERE/'operations.json'),native=True,workers=1,
           attempts=3,lease_seconds=3600,batch=b.name,protocol=NAME,pin=verify())
    write(b/'manifest.json',m)
    write(b/'key.json',dict(archive=archive.name,sha256=digest))
    write(b/'inputs'/f'{sid}.json',hashes(ws))
    write(b/'ready.json',dict(key=sha(b/'key.json'),manifest=sha(b/'manifest.json'),inputs=hashes(b/'inputs')))


def profile(folder, doc):
    cp = read(folder/'checkpoints'/f'{doc}.json')
    require(cp['passed'] and cp['complete'] and cp['paper']==doc, 'incomplete reading')
    answer = read(folder/'answers'/f'{doc}.json')
    require(answer['paper']==doc, 'paper mismatch')
    episodes = answer['episodes']
    pairs = [p for e in episodes for p in e['pair_changes']]
    fields = ['endpoint','value_before','value_after','units']
    keys = set()
    outcomes = set()
    plans = {}
    for e in episodes:
        for p in e['pair_changes']:
            key = (str(p['before']),str(p['after']))
            keys.add(key)
            plans.setdefault(key,set()).add(tuple(bool((e.get(k) or {}).get('text')) for k in ('hypothesis','strategy')))
            for o in p['outcomes']:
                outcomes.add(key+tuple(str(o.get(k)) for k in fields))
    log = (folder/'logs'/cp['turns'][-1]['log']).read_text()
    tokens = re.findall(r'tokens used\s+([\d,]+)',log)
    row = dict(doc=doc,episodes=len(episodes),rows=len(pairs),distinct_pairs=len(keys),
               outcomes=sum(len(p['outcomes']) for p in pairs),attempts=cp['attempts'],
               seconds=cp['elapsed_seconds'],session=cp['session'],model=cp['model'],effort=cp['effort'],
               last_turn_reported_tokens=int(tokens[-1].replace(',','')) if tokens else None)
    for name in ('hypothesis','strategy'):
        row[name+'_episodes']=sum(bool((e.get(name) or {}).get('text')) for e in episodes)
    return row, keys, outcomes, plans


def review(b, source):
    archive='extractor_000'
    zipfile=source/'dist'/f'{archive}.zip'
    require(sha(zipfile)==read(b/'key.json')['sha256']==read(source/'FROZEN_MANIFEST.json')['files'][zipfile.name]['sha256'],'archive drift')
    [(sid,docs)]=read(b/'manifest.json')['sessions'].items()
    before=source/'work/results'/archive
    after=b/'gpt3k/work/results'/sid
    require(sorted(f.stem for f in (before/'checkpoints').glob('doc_*.json'))==sorted(docs),'wrong archive')
    rows, comparisons, differences=[],[],[]
    for doc in docs:
        old,p,o,h=profile(before,doc)
        rows.append(dict(reader='historical',**old))
        cp=after/'checkpoints'/f'{doc}.json'
        if not cp.exists() or not read(cp).get('complete'):continue
        new,q,r,g=profile(after,doc)
        rows.append(dict(reader='replay',**new))
        common=p&q
        comparisons.append(dict(doc=doc,shared=len(common),union=len(p|q),
            historical_coverage=len(common)/len(p) if p else None,
            pair_jaccard=len(common)/len(p|q) if p|q else None,
            exact_outcomes_shared=len(o&r),exact_outcomes_union=len(o|r),
            same_HS_presence=sum(h[k]==g[k] for k in common)))
        for k in sorted(p^q):
            differences.append(dict(doc=doc,parent=k[0],product=k[1],only_in='historical' if k in p else 'replay'))
    df=pd.DataFrame(rows)
    for _,group in df.groupby('reader'):
        require(group.session.notna().all() and group.session.nunique()==1,'session discontinuity')
    with pd.ExcelWriter(b/'GPT5.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False}}) as w:
        for name,frame in [('Readings',df),('Matched',pd.DataFrame(comparisons)),('Pair differences',pd.DataFrame(differences))]:
            frame.to_excel(w,index=False,sheet_name=name,freeze_panes=(1,1))
            w.sheets[name].set_column(0,18,25)
    print(df.groupby('reader').sum(numeric_only=True).to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('--source',type=Path,default=Path.home()/'Downloads/covalentformer_labelling_task/v93_prod3000')
    parser.add_argument('--stage',action='store_true',help='prepare only, never launches a reader')
    args=parser.parse_args()
    if args.stage:
        stage_fixture(args.batch,args.source)
    review(args.batch,args.source)
