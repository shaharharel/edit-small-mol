"""Recover original ChEMBL36 evidence for the complete benchmark."""
from w2_chembl_core import connect,load_document_activities,target_proteins
from pathlib import Path
from sarsmith_eval.molkey import mol_key
import pandas as pd,json,functools
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
base=Path.home()/'Documents/SARsmith/final/baseline2'
r=Path('data/v93_recovered_episodes')
def read(k,cols):return pd.concat(pd.read_parquet(p,columns=cols.split()) for p in r.glob('*_'+k+'.parquet'))
d=pd.read_csv(base/'structure_all.csv',dtype=str)
d=d.merge(read('pairs','pair_uid episode_uid paper_id product_smiles'),validate='1:1').merge(read('episodes','episode_uid paper_id objective objective_quote'),validate='m:1')
assert len(d)==12489
db=connect()
docs={f'doc_{i}':(ch,doi.lower()) for i,ch,doi in db.execute('select doc_id,chembl_id,doi from docs where doi is not null')}
assert all(docs[a][1]==b.lower() for a,b in zip(d.paper_id,d.doi))
d['doc']=d.paper_id.map(lambda a:docs[a][0])
key=functools.lru_cache(None)(lambda s:mol_key(s).key if s else None)
d['yk']=d.product_smiles.map(key)
assert (d.pk==d.parent_smiles.map(key)).all()
d.to_parquet(base/'pairs12.parquet')
print('ids',d.doc.nunique(),flush=True)
acts=load_document_activities(db,list(d.doc.unique()))
rows=[]
for doc,g in d.groupby('doc'):
 keys=set(g.pk)|set(g.yk)
 for a in acts.get(doc,[]):
  k=key(a['smiles'])
  if k and k in keys:rows.append(dict(**a,key=k))
a=pd.DataFrame(rows);print(len(a),a.doc.nunique(),flush=True)
a.to_parquet(base/'activities12.parquet')
targets=sorted(a.target.dropna().unique())
prot=target_proteins(db,targets)
(base/'proteins12.json').write_text(json.dumps(prot))
names=pd.read_sql('select td.chembl_id as target,cs.component_synonym as alias,cs.syn_type from target_dictionary td join target_components tc using(tid) join component_synonyms cs using(component_id)',db)
names[names.target.isin(targets)].to_parquet(base/'aliases12.parquet')
v=pd.read_sql('select variant_id,accession,isoform,mutation,organism,sequence from variant_sequences',db)
v[v.variant_id.isin(a.variant_id.dropna())].to_parquet(base/'variants12.parquet')
print(len(prot),'targets')
