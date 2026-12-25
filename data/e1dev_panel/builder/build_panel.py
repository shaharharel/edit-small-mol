"""python build_panel.py PATH_TO_COVF_V93_PANELS OUTDIR. Uses the v1 matched-core snapshot."""
import sys,json,hashlib,collections,functools,csv
from pathlib import Path
from rdkit import Chem,rdBase
p,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def rank(s):return digest('20261222|E1Devv1|'+s)
def write(name,data): (out/name).write_text(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
@functools.lru_cache(None)
def mol(s):
 m=Chem.MolFromSmiles(s)
 assert m and m.GetNumAtoms()
 return Chem.MolToSmiles(m,True),len(Chem.GetMolFrags(m))
a=json.loads((p/'SPLIT_ASSIGNMENT.json').read_text())['assignment']
stats={'rdkit':rdBase.rdkitVersion,'source_sha256':{},'split_papers':dict(collections.Counter(a.values()))}
sets=[];groups=collections.defaultdict(list)
for t,part in [('train','train'),('dev','validation')]:
 f=p/f'matched_core_{t}_v1.jsonl';stats['source_sha256'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 r=list(map(json.loads,f.read_text().splitlines())); keep=[]; s=set()
 for x in r:
  assert a[x['paper_id']]==x['partition']==part and all(x[k].strip() for k in ('hypothesis','objective','strategy'))
  b,n=mol(x['parent_smiles']);c,j=mol(x['product']);assert b!=c
  s.update([b,c])
  if j>1:continue
  keep.append(x)
  if t=='dev' and n==1:groups[(x['paper_id'],x['parent_smiles'],x['objective'])].append(x)
 sets.append(s)
 stats[t]=dict(original=len(r),connected_products=len(keep),flagged_parents=sum(mol(x['parent_smiles'])[1]>1 for x in keep),papers=len(set(x['paper_id'] for x in keep)),episodes=len(set(x['episode_uid'] for x in keep)),prompts=len(set((x['parent_smiles'],x['objective']) for x in keep)),plans=len(set((x['hypothesis'],x['strategy']) for x in keep)),engines=dict(collections.Counter(x['engine'] for x in keep)))
stats['any_role_canonical_overlap']=len(sets[0]&sets[1]);assert not sets[0]&sets[1]
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(p.parent/'covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B'),local_files_only=True)
def lengths(x):
 h='<hypothesis>'+x['hypothesis'].strip()+'</hypothesis><strategy>'+x['strategy'].strip()+'</strategy>'
 y='<product>'+x['product'].strip()+'</product>'
 return tuple(len(tok.encode(z+'<|im_end|>',add_special_tokens=False)) for z in (y,h,h+y))
def fits(x):return all(v<=cap for v,cap in zip(lengths(x),(192,256,384)))
stats['excluded_groups']=[]
for k in list(groups):
 if not all(fits(x) for x in groups[k]):
  stats['excluded_groups'].append([k[0],len(groups[k]),list(map(max,zip(*(lengths(x) for x in groups[k]))))])
  del groups[k]
papers=sorted(set(k[0] for k in groups),key=rank)
assert len(papers)>=32
prompts=[];refs={};seen=set()
for paper in papers:
 k=min((x for x in groups if x[0]==paper),key=lambda x:rank(json.dumps(x)))
 rows=groups[k];q='e1_'+rank(json.dumps(k))[:16]
 assert (mol(k[1])[0],k[2]) not in seen;seen.add((mol(k[1])[0],k[2]))
 prompts.append(dict(join_keys=dict(query_id=q),inputs=dict(parent_smiles=k[1],objective=k[2])))
 refs[q]=dict(paper_id=paper,pair_uids=sorted(x['pair_uid'] for x in rows),engine=rows[0]['engine'],direct=sorted(set(mol(x['product'])[0] for x in rows)))
stats['panel']=dict(pool_papers=len(papers),pool_queries=len(groups),queries=len(refs),references=sum(len(x['direct']) for x in refs.values()),multi_reference=sum(len(x['direct'])>1 for x in refs.values()),engine=dict(collections.Counter(x['engine'] for x in refs.values())))
write('E1Dev_inputs.json',prompts);write('E1Dev_scoring_only.json',refs);write('panel_stats.json',stats);print(stats)
assert all(set(x['inputs'])=={'parent_smiles','objective'} and len(refs[x['join_keys']['query_id']]['direct'])>0 for x in prompts)
assert all(mol(x['inputs']['parent_smiles'])[0] not in refs[x['join_keys']['query_id']]['direct'] for x in prompts)
