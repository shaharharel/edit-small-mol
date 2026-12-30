from meeting_cases import *
from rdkit.Chem.Scaffolds import MurckoScaffold as mur
from exposure12k import refs12
from collections import Counter
import pickle
qa=F.parent/'ScientificQA';qa.mkdir(exist_ok=True)
clean=set((R/'SARsmith-12K-v1/sealed_clean_ids.txt').read_text().split())
@functools.lru_cache(None)
def scaff(x):
 s=o.gen.scaffold(x)
 assert s is not None
 if not s:return ('','',None,'',None)
 mol=Chem.MolFromSmiles(s)
 return (s,Chem.MolToSmiles(mol,isomericSmiles=False),s,Chem.MolToSmiles(mur.MakeScaffoldGeneric(mol),isomericSmiles=False),s)
def alt(x,y,i):
 a,b=scaff(x)[i],scaff(y)[i]
 return a!=None and b!=None and a!=b and (i!=4 or (scaff(x)[3]!=scaff(y)[3] and o.strat.tan(a,b)<.5))
def counts():
 rr=refs12();assert len(rr)==520 and len(clean)==428
 for q,r in rr.items():
  assert all(set(refs[q][k])==getattr(r,k) for k in 'DEP') and r.parent_key==refs[q]['parent']
 tab=[]
 for ids in [qs,sorted(clean)]:
  for i,label in enumerate(['Murcko','No stereo','Nonempty','Generic','Generic change + scaffold Tanimoto <0.5']):
   vals=[]
   for q in ids:
    r=refs[q];x=r['parent'];d=[y for y in r['D'] if None not in (scaff(x)[i],scaff(y)[i])]
    vals.append((len(d),sum(alt(x,y,i) for y in d),r['paper']))
   tab.append([label,len(ids),sum(n for n,v,p in vals),sum(v>0 for n,v,p in vals),sum(n==v>0 for n,v,p in vals),sum(0<v<n for n,v,p in vals),sum(n>0 and v==0 for n,v,p in vals),sum(v for n,v,p in vals),len({p for n,v,p in vals if v})])
   print(tab[-1],flush=True)
 pd.DataFrame(tab,columns='definition queries pairs eligible exclusive mixed no_alternative changing_pairs publications'.split()).to_csv(qa/'populations.csv',index=False)
if __name__=='__main__':counts()
