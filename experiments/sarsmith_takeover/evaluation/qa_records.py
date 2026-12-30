from scaffold_qa import *
from exposure12k import canon
def annotations():
 t=pd.read_csv(R/'SARsmith-12K-v1/test_manifest.csv',dtype=str)
 assert len(t)==t.pair_uid.nunique()==1967
 def load(name,cols,key,ids):
  return pd.concat(pd.read_parquet(p,columns=cols.split(),filters=[(key,'in',list(ids))]) for p in Path('data/v93_recovered_episodes').glob('*'+name+'.parquet'))
 p=load('pairs','paper_id episode_uid pair_uid after_label parent_smiles product_smiles','pair_uid',t.pair_uid)
 e=load('episodes','paper_id episode_uid hypothesis_text strategy objective','episode_uid',t.episode_uid.unique())
 full=t.merge(p,validate='1:1').merge(e,validate='m:1')
 assert len(full)==1967 and full.hypothesis_text.notna().all() and full.strategy.notna().all()
 full['query']=full.prompt_group_M2
 full['y']=full.product_smiles.map(canon)
 full['x']=full.parent_smiles.map(canon)
 full['alt']=[alt(x,y,0) for x,y in zip(full.x,full.y)]
 for a in full.itertuples():
  assert a.x==refs[a.query]['parent'] and a.y in refs[a.query]['D'] and a.paper_id==refs[a.query]['paper']
 full.to_csv(qa/'references.csv',index=False)
 print(len(full),full.alt.sum(),full[full.alt].paper_id.nunique(),full.duplicated(['query','y']).sum())
 print(full[full.duplicated(['query','y'],False)][['pair_uid','alt']])
if __name__=='__main__':annotations()
