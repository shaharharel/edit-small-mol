from pathlib import Path
import json,shutil,hashlib
base=Path('final1229')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
tasks={}
for c in base.glob('*.claim'):
 name=c.stem
 t=tasks[name]={}
 if (c/'exit').exists():t['exit']=(c/'exit').read_text().strip()
 if (c/'pid').exists():t['alive']=Path('/proc/'+(c/'pid').read_text().strip()).exists()
 path=base/(name+'.run')
 if not path.exists():continue
 d=Path(path.read_text().strip())
 t['path']=str(d)
 if (d/'train_log.jsonl').exists():
  rows=[json.loads(l) for l in (d/'train_log.jsonl').open() if l.endswith('\n') and '"lr"' in l]
  t.update(steps=len(rows),skips=sum(r['n_unencodable_skipped'] for r in rows))
 if t.get('exit')!='0' or t.get('skips')!=0:continue
 e=json.loads((d/'early_stopping.json').read_text())
 best=min((r for r in e['history'] if r['is_trained']),key=lambda r:r['value'])
 task='P-H' if name=='M5-H' else name
 w=Path(e['restore_target'])/'adapter'/task/'adapter_model.safetensors'
 if best['ckpt']==e['restore_target'] and best['detail'].get('selection_fields') and w.stat().st_size>0:
  t.update(selected=str(w),sha256=sha(w),loss=best['value'],epoch=best['epoch'])
if tasks.get('M3-M',{}).get('selected'):
 import sys,inspect
 sys.path.insert(0,str(base/'src'))
 from sarsmith_model.inference import METHODS,plan_record,decode_chain,PromptRenderer,Query
 from sarsmith_model.tasks import TASK_SPECS,render_prompt_body,render_completion,instruction_for
 model=Path('ckpt/OpenDFM__ChemDFM-v2.0-14B')
 tokenizer=[(p.name,sha(p)) for p in sorted(model.iterdir()) if p.name.startswith(('tokenizer','vocab','merges','special_tokens','added_tokens'))]
 assert tokenizer
 t=tasks['M3-M']
 config=json.loads((Path(t['path'])/'resolved_config.json').read_text())
 assert Path(config['model']).resolve()==model.resolve()
 assert config['tasks']==['M3-M'] and config['arms']==['M3-M']
 t['contracts']={}
 for arch in ['M3','M5']:
  generator=METHODS[METHODS[arch].generator]
  key=generator.task
  inputs,outputs=TASK_SPECS[key]
  rec=plan_record(Query('probe','CCO','increase potency').record(),'hypothesis probe','strategy probe')
  rec.product='CCN'
  prompt=(instruction_for(key),render_prompt_body(rec,key),render_completion(rec,key))
  t['contracts'][METHODS[arch].generator]=dict(task=key,adapter=generator.adapter,inputs=list(inputs),outputs=list(outputs),
    tokenizer=tokenizer,backbone=[str(model.resolve()),sha(model/'config.json')],training=sha(Path(config['records'])),
    weights=t['sha256'],prompt=hashlib.sha256(repr(prompt).encode()).hexdigest(),
    inference=[generator.max_new_tokens,hashlib.sha256(''.join(inspect.getsource(fn) for fn in (decode_chain,plan_record,PromptRenderer)).encode()).hexdigest()])
validation={}
for tag in ['Qwen3-8B','MolOptAgent-7B','M0-Y','M0-HSY','M1','M3','M5']:
 claim=base/('check-'+tag)
 f=Path('/dev/shm/sar1229')/tag
 ready=tag not in ('Qwen3-8B','MolOptAgent-7B') or len(list(f.glob('*.safetensors')))==(5 if tag=='Qwen3-8B' else 4)
 validation[tag]=dict(ready=ready,claimed=claim.exists(),count=len(list((base/'validation'/tag).glob('*.json'))),
                      exit=(claim/'exit').read_text().strip() if (claim/'exit').exists() else None)
calibrated={}
for f in base.glob('cal-*/exit'):
 calibrated[f.parent.name[4:]]=f.read_text().strip()
print(json.dumps(dict(tasks=tasks,calibrated=calibrated,validation=validation,staged=(base/'STAGED').exists(),free=max(shutil.disk_usage(p).free for p in [Path.home(),Path.cwd()])//2**30)))
