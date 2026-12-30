"""Read compact metrics on a GCP host. Invoked over IAP."""
import json, re, shutil, subprocess
from pathlib import Path

out = {}
for d in Path('.').glob('codex_*_0959*'):
    if not (d/'resolved_budget.json').is_file():
        continue
    try:
        budget = json.loads((d/'resolved_budget.json').read_text())
        rows = [json.loads(line) for line in (d/'train_log.jsonl').open() if line.endswith('\n')]
        steps = {x['step']:x for x in rows if 'lr' in x}
        seq = [steps[i] for i in sorted(steps)]
        ids = [i for r in seq for i in r['example_ids']]
        log = (d/'train.out').read_text().splitlines()
        metrics = [line for line in log if line.startswith('[earlystop] step ') or
                   line.startswith('[gap]') and 'content train' in line]
        r = dict(n=len(seq), last=seq[-1]['loss'] if seq else None, ids=ids,
                 spe=budget['steps_per_epoch'], sampler=budget['sampler'],
                 skips=sum(x['n_unencodable_skipped'] for x in seq),
                 contiguous=list(steps)==list(range(len(seq))), latest=metrics[-3:],
                 tokens=sum(x['supervised_tokens'] for x in seq),
                 free=round(shutil.disk_usage(d).free/2**30,1))
        if d.name.startswith('codex_product_') and ids:
            # Canonical SMILES order depends on the deployed RDKit version.
            import sys
            sys.path.insert(0,str(Path('src/codex1243/src').resolve()))
            import contextlib,io
            from sarsmith_model.cli import shared_episodes,load_records
            from sarsmith_model.trainer import epoch_stream,TrainConfig,example_id
            task=d.name.split('_')[2]
            with contextlib.redirect_stdout(io.StringIO()):
                recs=shared_episodes(load_records('panels/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl'),[task],0,20261222)
                cfg=TrainConfig(task=task,sampler=r['sampler'],seed=20261222)
                stream=[]
                for epoch in range(5):
                    stream.extend(example_id(recs[i],t,i) for i,t in epoch_stream(recs,cfg,epoch))
                    if len(stream)>=len(ids):break
                r['deployed_order']=stream[:len(ids)]==ids
        gaps = {}
        for line in log:
            match = re.match(r'\[gap\] step (\d+)  content train (\S+)  content val (\S+)',line)
            if match:
                gaps[int(match[1])] = (float(match[2]),float(match[3]))
            match = re.match(r'\[earlystop\] step (\d+) epoch (\S+) monitor (\S+) NEW MIN',line)
            if match and int(match[1]) not in gaps:
                r.update(best=int(match[1]),agg=float(match[3]),provisional=True)
            if match and int(match[1]) in gaps:
                step = int(match[1])
                r.update(best=step,agg=float(match[3]),content=gaps[step][1],
                         train_at_best=gaps[step][0],provisional=True)
        if (d/'early_stopping.json').is_file():
            task=json.loads((d/'resolved_config.json').read_text())['tasks'][0]
            r['provisional']=False
            e=json.loads((d/'early_stopping.json').read_text())
            hist=[x for x in e['history'] if x['is_trained']]
            best=min(hist,key=lambda x:x['value'])
            snap=Path(e['restore_target'])
            assert snap.name==Path(best['ckpt']).name and (snap/'adapter'/task/'adapter_model.safetensors').stat().st_size>0
            r.update(agg=best['value'],content=best['detail']['field_values']['product' if task in ('M1','M3-M') else 'hypothesis'],fields=best['detail']['field_values'],
                     best=int(snap.name[-6:]),epoch=best['epoch'],stop=e['stopped_reason'],
                     final=hist[-1]['value'], checkpoint=str(snap),
                     done=bool(e['stopped_reason']) and (d/('train_'+task+'.json')).is_file())
        out[d.name]=r
    except Exception as error:
        out[d.name]={'error':str(error)}
teacher={}
for mode in ['correct','shuffled','empty']:
    path=Path('codex_teacher_1243')/(mode+'.json')
    if path.exists() and path.stat().st_size:
        teacher[mode]=json.loads(path.read_text())
base=Path('/mnt/aigpu/be') if subprocess.check_output(['hostname','-s'],text=True).strip()=='ai-gpu-a100' else Path.cwd()
capacity=[shutil.disk_usage(f).free//2**30 for f in (base,Path.home())]
print(json.dumps(dict(capacity=capacity,teacher=teacher,gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),runs=out)))
