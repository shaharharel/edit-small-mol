import sys
import sarsmith_eval.adapters.v93_reference as reference
import sarsmith_eval.molkey as keys
# Keep historical imports local to this audit without editing frozen sources.
sys.modules.setdefault("src.covalentformer_eval.adapters.v93_reference",reference)
sys.modules.setdefault("src.covalentformer_eval.molkey",keys)
from target_attribution import *
from pathlib import Path
base=Path.home()/'Documents/SARsmith'
out=base/'final/baseline2'
f=pd.concat(pd.read_csv(x) for x in base.glob('Research*/SARsmith-12K-v1/*_manifest.csv'))
assert len(f)==12489
p=Path('data/v93_production_reference/tables')
d=f.merge(pd.concat(pd.read_parquet(z,columns=['paper_id','episode_uid','pair_uid','parent_smiles']) for z in Path('data/v93_recovered_episodes').glob('*_pairs.parquet')),on=['paper_id','episode_uid','pair_uid'],validate='1:1')
assert len(d)==len(f)
papers=pd.concat(pd.read_parquet(z,columns=['paper_id','doi']) for z in Path('data/v93_recovered_episodes').glob('*_papers.parquet')).drop_duplicates()
assert papers.paper_id.is_unique and set(d.paper_id)<=set(papers.paper_id)
d=attribute(d,papers)
d.to_csv(out/'attributed_all.csv',index=False)
print(d.tier.value_counts(),flush=True)
con=connect()
seq=dict(con.execute('select td.chembl_id, max(length(cs.sequence)) from target_dictionary td join target_components tc using(tid) join component_sequences cs using(component_id) group by td.chembl_id'))
d['sequence_length']=d.assigned_target.map(seq)
complexes=set()
for path in out.glob('*.cifs'):
 for line in path.read_text().splitlines():
  size,name=line.split(' ',1);match=KEY_RE.fullmatch(Path(name).parent.name)
  if match and int(size)>0:complexes.add(match.groups())
raw,have,u=inventory()
raw.update(complexes)
ligands={lig for lig,_ in complexes}
con.execute("CREATE TEMP TABLE remote_ligands(id TEXT PRIMARY KEY)")
con.executemany("INSERT INTO remote_ligands VALUES (?)",[(x,) for x in ligands])
mapped={x:keys.mol_key(sm).key for x,sm in con.execute(
 "SELECT id, canonical_smiles FROM remote_ligands JOIN molecule_dictionary ON id=chembl_id JOIN compound_structures USING(molregno)")}
have.update((mapped[l],t) for l,t in complexes if mapped.get(l))
u+=sum(not mapped.get(l) for l in ligands)
print('inventory',len(raw),len(have),u)
d['existing_model0']=[(k,t) in have if pd.notna(t) else None for k,t in zip(d.pk,d.assigned_target)]
d.to_csv(out/'structure_all.csv',index=False)
for key,g in list(d.groupby('split'))+[('all',d)]:
 a=g.dropna(subset=['assigned_target']);z=a.drop_duplicates(['pk','assigned_target'])
 print(key,len(g),len(a),a.assigned_target.nunique(),len(z),z.existing_model0.sum(),z.sequence_length.notna().sum())
