"""Pre-release replay from validation files, with zero model calls."""
from pathlib import Path
import json
from official import score,root
from sarsmith_eval.references.build import ReferenceSets
from sarsmith_eval.splits.sarsmith12k import digest
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product
def check():
 assert not parse_benchmark_product('<hypothesis>CCCNC(=O)CCC</hypothesis>').ok
 assert parse_benchmark_product('<product>CCN</product>').smiles=='CCN'
 ref=ReferenceSets('x','CCO',paper_id='fixture',D={'CCN'},E={'CCN'},P={'CCN'})
 for m in ('M1','M3','M5','M0-HSY','M0-Y','Qwen3-8B','MolOptAgent-7B','DrugAssist'):
  doc=dict(attempts=[dict(query_id='x',attempt_index=i,plan_index=i%10,raw_text='<product>CCN</product>' if i==3 else '') for i in range(20)])
  if m in ('M3','M5'):
   doc['plans']=[dict(hypothesis_index=i%5 if m=='M5' else None,hypothesis='h',strategy='add amine',ok=True) for i in range(10)]
  rows=list(score(m,'x',doc,ref,{'CCC'}))
  assert [r['hit_D'] for r in rows]==[0,0,1,1,1]
  assert rows[-1]['valid']==.05
  if m in ('M3','M5'):
   assert rows[-1]['hypothesis_present']==(5 if m=='M5' else 10)
   assert rows[-1]['strategy_present']==10
 print('validation fixture checks passed')
if __name__=='__main__':check()
