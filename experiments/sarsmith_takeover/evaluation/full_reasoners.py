"""Run the existing official scorer with verified publication IDs for both complete reasoners."""
import meeting_score as s
import pandas as pd
from pathlib import Path
import json,pickle
if __name__=='__main__':
 out=s.dest.parent/'Full520'
 out.mkdir(exist_ok=True)
 s.cache=out/'metrics';s.cache.mkdir(exist_ok=True)
 tasks=[(m,q) for q in s.qs for m in ('M3','M5')]
 assert all((s.P/m/(q+'.json')).exists() for m,q in tasks)
 with s.mp.get_context('fork').Pool(5) as pool:
  for i,_ in enumerate(pool.imap_unordered(s.calc,tasks),1):
   if i%25==0:print(i,flush=True)
 df=pd.DataFrame([r for m,q in tasks for r in pickle.loads((s.cache/f'{m}_{q}.pkl').read_bytes())])
 assert len(df)==5200 and df.paper.nunique()==190
 df.to_json(out/'queries.jsonl',orient='records',lines=True)
 print(df.groupby(['model','K'])[['hit_D','hit_E','hit_P']].sum())
 df.groupby(['model','K']).mean(numeric_only=True).to_excel(out/'M3-M5.xlsx')
