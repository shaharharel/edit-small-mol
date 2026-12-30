from scaffold_qa import *
from sarsmith_model.inference import METHODS,Query,PromptRenderer,autonomous_record,plan_record,escape_field_text,resolve_decoding,decoding_for_method
from transformers import AutoTokenizer
import gzip,dataclasses
from rdkit.Chem import inchi
tk=next((Path.home()/'.cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots').iterdir())
render=PromptRenderer(AutoTokenizer.from_pretrained(tk,local_files_only=True))
cfg={m:decoding_for_method(resolve_decoding('chemdfm_base'),METHODS[m]) for m in ('M0-Y','M3','M5','M1','M0-HSY','M3-R','M3-M','M5-H','M5-S')}
(qa/'decoding.json').write_text(json.dumps({m:dataclasses.asdict(c) for m,c in cfg.items()},indent=2))
lock=json.load(open(F/'selection_locked.json'))
print('tokenizer',tk,flush=True)
for key,digest in lock['weights'].items():
 p=F/'selected'/('P-H' if key=='M5-H' else 'M3-M' if key=='M5-M' else key)/'adapter_model.safetensors'
 print(key,sha(p)==digest)
rows=[];hits=[]
for m in ['M0-Y','M3','M5','M1','M0-HSY']:
 base=F/'sealed'/m
 if not base.exists():base=P/m
 with gzip.open(qa/(m+'-production.jsonl.gz'),'wt') as out:
  for f in sorted(base.glob('*.json')):
   d=json.load(open(f));q=f.stem;u=qmap[q];ref=refs[q];rec=Query(query_id=q,parent_smiles=u['parent_smiles'],objective=u['goal_text']).record()
   plan=d.get('plans',[]);count=wrong=0
   def check(pr,r,task):
    global count,wrong
    if not pr:return
    count+=1;wrong+=int(render.render(r,task)!=pr)
   for p in plan:
    r=autonomous_record(rec)
    if m=='M5':
     if p['hypothesis_call']:check(p['hypothesis_call']['prompt'],r,'P-H')
     r.hypothesis=escape_field_text(p.get('hypothesis') or '')
    check(p['prompt'],r,'M3-R' if m=='M3' else 'M5-S')
   got=False
   for a,y in zip(d['attempts'],o.unpack(m,q,d)):
    r=autonomous_record(rec)
    if plan and a['prompt']:
     p=plan[a['plan_index']];r=plan_record(rec,p['hypothesis'],p['strategy'])
    check(a['prompt'],r,METHODS[m].task)
    if m!='M0-Y':continue
    z=o.met.accept_generated(y)
    if not z.ok or z.key not in ref['D'] or z.key==ref['parent']:continue
    raw=a['raw_text'].strip();mol=Chem.MolFromSmiles(raw);pr=Chem.MolFromSmiles(z.key)
    hits.append(dict(query=q,slot=a['attempt_index']+1,first=not got,raw=raw,target=z.key,parent=ref['parent'],unassisted_parse=mol is not None,canonical_match=bool(mol and Chem.MolToSmiles(mol,True)==z.key),inchi_match=bool(mol and inchi.MolToInchiKey(mol)==inchi.MolToInchiKey(pr)),fragments=len(Chem.GetMolFrags(pr)),unspecified=sum(tag=='?' for _,tag in Chem.FindMolChiralCenters(pr,includeUnassigned=True)),copy=z.key==ref['parent'],truncated=a['hit_token_limit'],status=a['status']))
    got=True
   print(json.dumps(dict(query=q,source=str(f),sha256=sha(f),record=d)),file=out)
   rows.append(dict(model=m,query=q,contexts=count,render_mismatch=wrong,decode=d['decode'],fingerprint_match=d['decode']==cfg[m].fingerprint(),adapters=str(d['adapters']),checkpoint=d['attempts'][0]['checkpoint']))
 print(m,len(list(base.glob('*.json'))),flush=True)
pd.DataFrame(rows).to_csv(qa/'prompt_audit.csv',index=False)
pd.DataFrame(hits).to_csv(qa/'frozen_hits.csv',index=False)
