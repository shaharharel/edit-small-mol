"""Balanced edit-specific CF probes. Synthetic refinements are separate from native S.
No synthetic clause ever enters the ordinary AR stream or generation.
"""
import json,collections
import pandas as pd
from rdkit import Chem,DataStructs
from pairs import fp
from wave_watch import BASE
from sarsmith_model.round2 import code,norm
from cf17 import smarts

# Presence in the product and absence in the parent required. Avoid methyl or
# amide count changes where a new bond could cause a nonlocal SMARTS relabel.
labels={'fluoro':'a fluorine atom','chloro':'a chlorine atom','bromo':'a bromine atom',
        'cyano':'a nitrile group','nitro':'a nitro group','methoxy':'a methoxy group',
        'piperidine':'a piperidine ring','piperazine':'a piperazine ring','morpholine':'a morpholine ring',
        'cyclopropyl':'a three-membered saturated carbon ring','cyclobutyl':'a four-membered saturated carbon ring',
        'cyclopentyl':'a five-membered saturated carbon ring','cyclohexyl':'a six-membered saturated carbon ring',
        'trifluoromethyl':'a trifluoromethyl group','alkyne':'a carbon-carbon triple bond',
        'sulfonamide':'a sulfonamide group','sulfone':'a sulfone group','sulfoxide':'a sulfoxide group'}
from functools import lru_cache
@lru_cache(None)
def motifs(s):
    m=Chem.MolFromSmiles(s)
    return frozenset(k for k in labels if m.HasSubstructMatch(smarts[k]))
def clause(s,k):
    return s.strip()+' Include '+labels[k]+' in the analogue.'
def build(w):
    d=pd.read_parquet(w.parent/'dataset/train.parquet')
    rows=d[d.eligible & d[['X','G','H','S','Y']].ne('').all(axis=1)].to_dict('records')
    assert all(r['partition']=='train' for r in rows)
    papers=collections.defaultdict(list)
    for r in rows:
        r['x']=motifs(r['canonX'])
        r['y']=motifs(r['canonY'])
        r['new']=r['y']-r['x']
        if r['new']:papers[r['paper_id']].append(r)
    pairs=[]
    seen=set()
    audit=collections.Counter()
    for paper,group in sorted(papers.items()):
        for r in group:
            candidates=[]
            for d in group:
                if r['pair_uid']>=d['pair_uid']:continue
                audit['considered']+=1
                a=r['new']-d['x']-d['y']
                b=d['new']-r['x']-r['y']
                if not a or not b:
                    audit['no_reciprocal_contradiction']+=1
                    continue
                same=r['canonX']==d['canonX']
                sim=DataStructs.TanimotoSimilarity(fp(r['canonX']),fp(d['canonX']))
                if not same and sim<.55:
                    audit['unmatched_scaffold']+=1
                    continue
                direct=norm(r['G'])==norm(d['G'])
                near=DataStructs.TanimotoSimilarity(fp(r['canonY']),fp(d['canonY']))
                arm='C2' if same else 'C1'
                candidates.append((same,direct,near,d['pair_uid'],r,d,sorted(a)[0],sorted(b)[0],arm))
            # Each accepted doublet has reciprocal feature swaps. Equal counts
            # per clause and label preclude a global positive/negative word cue.
            for same,direct,near,uid,x,y,a,b,arm in sorted(candidates,key=lambda u:u[:4],reverse=True):
                if any((arm,t['canonX'],t['canonY']) in seen for t in (x,y)):
                    audit['duplicate_anchor']+=1
                    continue
                block=code(x['pair_uid'],y['pair_uid'])
                for t,d,k,l in ((x,y,a,b),(y,x,b,a)):
                    seen.add((arm,t['canonX'],t['canonY']))
                    assert k in t['new'] and l not in t['x']|t['y']
                    pairs.append(dict(arm=arm,paper=paper,block=str(block),heldout=code(paper)%5==0,
                        anchor=t['pair_uid'],donor=d['pair_uid'],correct=clause(t['S'],k),wrong=clause(t['S'],l),
                        native=t['S'],positive=k,absent=l,same_parent=same,same_objective=direct,
                        product_similarity=near,**{f:t[f] for f in 'XGHY'}))
                audit[arm+'_doublets']+=1
    result=pd.DataFrame(pairs)
    dest=w/'expansion17'/'pairs'
    dest.mkdir(exist_ok=True,parents=True)
    result.to_json(dest/'reciprocal.jsonl',orient='records',lines=True)
    (dest/'reciprocal.audit.json').write_text(json.dumps(audit,indent=2))
    print(audit)
    print(result.groupby(['arm','heldout']).agg(n=('anchor','nunique'),papers=('paper','nunique'),same_goal=('same_objective','mean')))
    return result
if __name__=='__main__':build(BASE)
