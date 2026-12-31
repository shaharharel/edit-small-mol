"""Reproducible deltas. Only eligible train rows contribute to scaling."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import pandas as pd
from rdkit import Chem,rdBase
from rdkit.Chem import Descriptors as D
names='MolWt MolLogP MolMR TPSA HeavyAtomCount NumHAcceptors NumHDonors NumRotatableBonds RingCount NumAromaticRings NumAliphaticRings NumSaturatedRings NumHeteroatoms FractionCSP3 NHOHCount NOCount NumAmideBonds NumBridgeheadAtoms NumSpiroAtoms NumAromaticHeterocycles NumAliphaticHeterocycles NumSaturatedHeterocycles NumAromaticCarbocycles NumAliphaticCarbocycles NumSaturatedCarbocycles LabuteASA'.split()
elements='C N O F P S Cl Br I B Si'.split()
def desc(m):
 atoms=[a.GetSymbol() for a in m.GetAtoms()]
 return [getattr(D,k)(m) for k in names]+[Chem.GetFormalCharge(m)]+[atoms.count(k) for k in elements]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(o,kind):
 t,v=[pd.read_parquet(o/'dataset'/(s+'.parquet')).query('eligible') for s in ('train','validation')]
 keys=sorted(set(t.canonX)|set(t.canonY)|set(v.canonX)|set(v.canonY))
 meta=dict(rdkit=rdBase.rdkitVersion,keys=keys,source=sha(Path(__file__)),data=sha(o/'dataset/SHA256SUMS'))
 if kind=='graph':
  import torch,chemprop
  from chemprop import data,nn,featurizers
  torch.set_num_threads(5)
  p=o/'chemeleon_mp.pt'
  assert sha(p)=='c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651'
  state=torch.load(p,map_location='cpu',weights_only=True)
  mp=nn.BondMessagePassing(**state['hyper_parameters'])
  mp.load_state_dict(state['state_dict'])
  mp.eval().requires_grad_(False)
  f=featurizers.SimpleMoleculeMolGraphFeaturizer()
  meta.update(weights=sha(p),license='MIT',record=15460715,chemprop=chemprop.__version__,pool='mean',features=str(type(f)))
  def encode(ms):
   batch=data.BatchMolGraph([f(m) for m in ms])
   return nn.MeanAggregation()(mp(batch),batch.batch).numpy()
  dim=2048
 else:
  assert kind=='descriptor'
  meta['dimensions']=names+['formal_charge']+elements
  dim=len(meta['dimensions'])
  def encode(ms):return np.array([desc(m) for m in ms])
 out=o/kind
 out.mkdir(exist_ok=True)
 manifest=out/'key.json'
 if manifest.exists():assert json.loads(manifest.read_text())==meta
 else:manifest.write_text(json.dumps(meta))
 path=out/'cache.npy'
 a=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(len(keys),dim))
 progress=out/'cursor'
 for i in range(int(progress.read_text()) if progress.exists() else 0,len(keys),64):
  batch=keys[i:i+64]
  a[i:i+len(batch)]=encode([Chem.MolFromSmiles(x) for x in batch])
  if i%1024==0:
   a.flush()
   progress.write_text(str(i))
   print(i,len(keys),flush=True)
 a.flush()
 idx={k:i for i,k in enumerate(keys)}
 def delta(g):return a[g.canonY.map(idx)]-a[g.canonX.map(idx)]
 sums=np.zeros(dim);ss=sums.copy();n=zero=0
 for i in range(0,len(t),512):
  d=delta(t.iloc[i:i+512]).astype(float)
  d=d[np.isfinite(d).all(1)]
  sums+=d.sum(0);ss+=(d*d).sum(0);n+=len(d);zero+=int((np.linalg.norm(d,axis=1)<1e-6).sum())
 mu=sums/n;sd=np.sqrt(np.maximum(0,ss/n-mu**2));sd[sd<1e-6]=1
 np.savez(out/'scale.npz',mu=mu,sd=sd)
 print('finite,near-zero',n,zero)
 (out/'ready.json').write_text(json.dumps({x.name:sha(x) for x in [manifest,path,out/'scale.npz']}))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
