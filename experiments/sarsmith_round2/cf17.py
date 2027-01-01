"""Construct strategy-only negatives on training publications. No validation or test inputs."""
import re,json,collections,itertools
from pathlib import Path
import pandas as pd
from rdkit import Chem,DataStructs
from pairs import fp,queries,uncertain,role,substitutes
from wave_pairs import GROUPS
from sarsmith_model.round2 import code,norm
from wave_watch import BASE

# Exclude heterogeneous substitutions (e.g. halogen -> thiol), ambiguous patterns and positional claims.
families=[['fluoro','chloro','bromo'],['fluorine','chlorine','bromine'],['cyclopropyl','cyclobutyl','cyclopentyl','cyclohexyl'],['piperidine','piperazine','morpholine'],['phenyl','pyridyl'],['sulfone','sulfoxide'],['methoxy','hydroxy','cyano'],['amide','ester','ether'],['methyl','ethyl','isopropyl']]
smarts={**queries,**{k:Chem.MolFromSmarts(v) for group in GROUPS for k,v in group.items()}}
smarts.update({k:Chem.MolFromSmarts('C1'+'C'*(i-1)+'1') for i,k in enumerate(families[2],3)})
features={k:g for g in families for k in g}
pattern=re.compile(r'\b('+'|'.join(features)+r')\b',re.I)
reject=re.compile(r'\b(?:instead|either|vary|except|or|remove|loss|replaceable|optionally|different|explore|series|various|possibly|including|multiple|range|such as|rather than|test whether|analogues?|variety|scan)\b',re.I)

def build(w):
    o=w/'expansion17'/'pairs'
    o.mkdir(exist_ok=True,parents=True)
    df=pd.read_parquet(w.parent/'dataset/train.parquet')
    rows=df[df.eligible & df[['H','S','Y','G']].ne('').all(axis=1)].to_dict('records')
    assert all(r['partition']=='train' for r in rows)
    annotated=collections.defaultdict(set)
    groups=collections.defaultdict(list)
    claims=[]
    counts=collections.Counter()
    for r in rows:
        annotated[r['canonX'],r['canonY']].add(norm(r['S']))
        groups[r['paper_id']].append(r)
        for m in pattern.finditer(r['S']):
            counts['mentions']+=1
            k=m[0].lower()
            if reject.search(r['S']) or role(r['S'],m)!='introduce':continue
            if re.match(r'[- ](?:free|replacement|isostere|bioisostere|surrogate|mimic|substitute|analogue)',r['S'][m.end():],re.I):continue
            if present(r['canonX'],k) or not present(r['canonY'],k):continue
            claims.append((r,m,k))
    counts['supported_claims']=len(claims)
    candidates=[]
    for donor,m,k in claims:
        s=donor['S']
        for other in features[k]:
            if other==k:continue
            counts['C1_considered']+=1
            if present(donor['canonX'],other) or present(donor['canonY'],other) or other in s.lower():continue
            if len(re.findall(r'\b'+k+r'\b',s,re.I))!=1:continue
            if re.search(r'\ban? $',s[:m.start()],re.I) and (k[0] in 'aeiou')!=(other[0] in 'aeiou'):continue
            wrong=s[:m.start()]+other+s[m.end():]
            if norm(wrong) in annotated[donor['canonX'],donor['canonY']]:continue
            candidates.append(record('C1',donor,donor,wrong,other,k))
        for r in groups[donor['paper_id']]:
            if r['pair_uid']==donor['pair_uid']:continue
            counts['C2_considered']+=1
            if norm(s) in annotated[r['canonX'],r['canonY']]:continue
            if present(r['canonX'],k) or present(r['canonY'],k):continue
            if not .5<=len(s)/len(r['S'])<=2:continue
            if r['canonX']!=donor['canonX'] and DataStructs.TanimotoSimilarity(fp(r['canonX']),fp(donor['canonX']))<.55:continue
            candidates.append(record('C2',r,donor,s,k,k))
    pairs=pd.DataFrame(candidates)
    if pairs.empty:raise ValueError(counts)
    pairs=pairs.sort_values(['same_parent','same_objective','similarity','donor'],ascending=[False,False,False,True]).drop_duplicates(['arm','anchor','wrong'])
    pairs.to_json(o/'pairs.jsonl',orient='records',lines=True)
    for a in ('C1','C2'):
        counts[a+'_accepted_raw']=sum(r['arm']==a for r in candidates)
        counts[a+'_rejected']=counts[a+'_considered']-counts[a+'_accepted_raw']
    (o/'audit.json').write_text(json.dumps(counts,indent=2))
    print(counts)
    print(pairs.groupby(['arm','heldout']).agg(rows=('anchor','size'),anchors=('anchor','nunique'),papers=('paper','nunique'),wrong=('wrong','nunique'),same_parent=('same_parent','mean')))
    return pairs

from functools import lru_cache
@lru_cache(maxsize=50000)
def present(mol,k):
    return Chem.MolFromSmiles(mol).HasSubstructMatch(smarts[k])

def record(a,r,d,wrong,missing,observed):
    assert d['paper_id']==r['paper_id'] and not present(r['canonY'],missing)
    return dict(arm=a,anchor=r['pair_uid'],donor=d['pair_uid'],wrong=wrong,paper=r['paper_id'],
        heldout=code(r['paper_id'])%5==0,missing=missing,observed_on_donor=observed,
        same_parent=r['canonX']==d['canonX'],same_objective=norm(r['G'])==norm(d['G']),
        similarity=DataStructs.TanimotoSimilarity(fp(r['canonY']),fp(d['canonY'])),
        **{k:r[k] for k in 'XGHSY'})
if __name__=='__main__':build(BASE)
