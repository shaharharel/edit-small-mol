import json,glob,collections,hashlib
from transformers import AutoTokenizer
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
tk=AutoTokenizer.from_pretrained('../modelcache/DrugAssist',local_files_only=True)
m={x['query_id']:x for x in map(json.loads,open('../test_XG.jsonl'))}
c=collections.Counter();length=[]
with open('drug_tokens.jsonl','w') as out:
 for f in glob.glob('legacy/*.json'):
  a=json.load(open(f))['attempts'];q=m[a[0]['query_id']];p=a[0]['prompt'];assert len(set(x['prompt'] for x in a))==1 and len(set(x['attempt_index'] for x in a))==20
  ids=tk(p)['input_ids'];length.append(len(ids));print(json.dumps([q['query_id'],ids]),file=out)
  c['double']+=ids[:2]==[tk.bos_token_id]*2;c['goal']+=q['goal_text'] in p;c['parent']+=q['parent_smiles'] in p
  seen=set()
  for x in a:
   c['limit']+=bool(x['hit_token_limit']);s=x['product_smiles_raw'];m1=Chem.MolFromSmiles(s) if s else None
   if m1:
    c['valid']+=1;y=Chem.MolToSmiles(m1);c['duplicates']+=y in seen;seen.add(y);c['copy']+=y==Chem.MolToSmiles(Chem.MolFromSmiles(q['parent_smiles']))
print(c,max(length))
