"""Freeze labeled directed pairs without mining new targets. Only train and common validation."""
import json,hashlib,sys
from pathlib import Path
from functools import lru_cache
import pandas as pd
from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
from rdkit import Chem

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(root,output):
 from reinvent.chemistry.conversions import convert_to_standardized_smiles
 a=Mol2MolAdapter()
 proof=a.verify_prior()
 if not proof['matches']:raise ValueError('prior mismatch')
 model=a.load()
 @lru_cache(None)
 def encode(s):
    if pd.isna(s) or not s:return '',0,'missing'
    try:
        t=convert_to_standardized_smiles(s)
        def stereo(m):
            return (sum(bool(a.GetChiralTag()) for a in m.GetAtoms()),sum(bool(b.GetStereo()) for b in m.GetBonds()))
        if stereo(Chem.MolFromSmiles(s))!=stereo(Chem.MolFromSmiles(t)):return t,0,'stereo count changed'
        tokens=model.tokenizer.tokenize(t)
        if model.tokenizer.untokenize(tokens)!=t:return t,0,'tokenization changed identity'
        model.vocabulary.encode(tokens)
        return t,len(tokens),'ok' if len(tokens)<=5000 else 'position limit'
    except KeyError:return s,0,'out of vocabulary'
    except (RuntimeError,ValueError):return s,0,'invalid'
 checks={k:v for v,k in (r.split() for r in (root/'dataset/SHA256SUMS').read_text().splitlines())}
 out={}; datasets={}
 for part in ('validation','train'):
    name=part+'.parquet';f=root/'dataset'/name
    assert sha(f)==checks[name]
    d=pd.read_parquet(f);assert set(d.partition)=={part}
    if part=='validation':
        mask=set((root/'wave1/baselines-validation/validation_clean_ids.txt').read_text().splitlines())
        assert len(mask)==256 and sha(root/'wave1/baselines-validation/validation_clean_ids.txt')==json.loads((root/'wave1/baselines-validation/exposure_totals.json').read_text())['mask_sha256']
        d=d[d.core & d.prompt_group_M2.isin(mask)]
    if part=='train':d=d.copy()
    for col in 'XY':
        d[[col+'s',col+'len',col+'reason']]=pd.DataFrame([encode(v) for v in d[col].fillna('')],index=d.index)
    for label,g in ([('validation',d)] if part=='validation' else [('12K',d[d.core]),('Extended',d)]):
        z=g.copy()
        z['reason']='ok'
        z.loc[z.Xs==z.Ys,'reason']='null edit'
        for k in ['Y','X']:
            bad=z[k+'reason']!='ok';z.loc[bad,'reason']=k+': '+z.loc[bad,k+'reason']
        if part=='train':z.loc[~z.eligible,'reason']='frozen exclusion'
        g=z[z.reason=='ok'].copy()
        u=g.drop_duplicates(['Xs','Ys']).sort_values(['Xs','Ys'])
        z['duplicate']=z.index.isin(g.index.difference(u.index))
        z[['pair_uid','paper_id','prompt_group_M2','reason','duplicate','Xlen','Ylen']].to_csv(output/(label+'.ledger.csv'),index=False)
        u[['Xs','Ys']].to_csv(output/(label+'.csv'),index=False)
        datasets[label]=u
        counts=u.Xs.value_counts()
        out[label]=dict(raw=len(z),waterfall=z.reason.value_counts().to_dict(),duplicates=len(g)-len(u),pairs=len(u),parents=u.Xs.nunique(),products=u.Ys.nunique(),max_frequency=int(counts.max()),p95_frequency=float(counts.quantile(.95)),over_generation_budget=int((u.Ylen>128).sum()),sha256=sha(output/(label+'.csv')),source=checks[name])
        print(label,out[label],flush=True)
        if part=='train':
            v=datasets['validation']
            assert not set(z.paper_id)&set(v.paper_id)
            training=set(zip(u.Xs,u.Ys))
            assert not training & set(zip(v.Xs,v.Ys)) and not training & set(zip(v.Ys,v.Xs))
            out[label].update(shared_parents=len(set(u.Xs)&set(v.Xs)),shared_products=len(set(u.Ys)&set(v.Ys)),shared_molecules=len((set(u.Xs)|set(u.Ys))&(set(v.Xs)|set(v.Ys))))
 (output/'datasets.json').write_text(json.dumps(dict(summary=out,prior=proof),indent=2))
if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
