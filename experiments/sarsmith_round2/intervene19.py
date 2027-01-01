"""Validation only. First autonomous plan, no selection by success or target."""
import json,sys,hashlib,os
from pathlib import Path
import pandas as pd

def prepare(base,remaining=False):
    inv=pd.read_csv(base/'validation20v2/predictions.csv')
    data=pd.read_parquet(base.parent/'dataset/validation.parquet')
    data=data[data.core].sort_values('pair_uid')
    assert len(data)==1124 and set(data.partition)=={'validation'}
    lookup={}
    for name in ('A5','A6'):
        group=inv[inv.arm==name]
        assert group.checkpoint.nunique()==1
        for r in group.itertuples():
            raw=Path(r.path).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r.sha256
            d=json.loads(raw)
            assert d['model']==name and d['checkpoint']==r.checkpoint and d['query_id']==r.query
            k=d['inputs']['X'],d['inputs']['G']
            p=next(p for p in d['plans'] if p['plan_index']==0)
            entry=lookup.setdefault(k,{})
            assert name not in entry
            entry[name]=dict(pin=r.checkpoint,H=p.get('hypothesis') or '',S=p.get('strategy') or '',ok=p['ok'],source=r.sha256)
            if remaining:
                entry[name]['other']=[[t['hypothesis'] or '',t['strategy'] or '',t['ok']] for t in d['plans'][1:]]
                assert [t['plan_index'] for t in d['plans']]==list(range(10))
    rows=data.to_dict('records')
    result=[]
    for i,r in enumerate(rows):
        plans=lookup.get((r['X'],r['G']),{})
        if len(plans)!=2:continue
        t=next(rows[(i+j)%len(rows)] for j in range(541,541+len(rows)) if rows[(i+j)%len(rows)]['paper_id']!=r['paper_id'] and rows[(i+j)%len(rows)]['X']!=r['X'])
        result.append(dict(**{k:r[k] for k in ('X','G','H','S','Y','paper_id','query','pair_uid')},plans=plans,donor=t['pair_uid'],shuffle=[t['H'],t['S']]))
    print(len(result),len({r['query'] for r in result}))
    assert len(result)>0
    (base/'expansion17'/('other19.json' if remaining else 'intervene19.json')).write_text(json.dumps(result))

def run(name,ck,modelpath):
    import torch
    from sarsmith_model.round2 import Arm,encode,padded,MODULES
    from sarsmith_model.backbone import build_arm
    from sarsmith_model.round2_training import digest
    folder=Path(__file__).resolve().parent
    src=folder/('other19.json' if len(sys.argv)>4 else 'intervene19.json')
    rows=json.loads(src.read_text())
    pin=digest(ck)
    assert {r['plans'][name]['pin'] for r in rows}=={pin}
    arm=Arm(name)
    state=torch.load(ck,map_location='cpu',weights_only=True)
    model,tok,_=build_arm(modelpath,['shared']+(['taskH','taskS','taskY'] if arm.specialized else []),arm.rank,arm.rank*2,.05,MODULES,checkpointing=False,verbose=False)
    params={n:p for n,p in model.named_parameters() if 'lora_' in n}
    assert params.keys()==state['params'].keys()
    model.eval()
    dest=folder/(name+'-'+digest(src)[:12])
    dest.mkdir(exist_ok=True)
    with torch.no_grad():
        for k,p in params.items():p.copy_(state['params'][k])
        del state
        for i,r in enumerate(rows):
            f=dest/(r['pair_uid']+'.json')
            if f.exists():continue
            p=r['plans'][name]
            variants=dict(reference=[r['H'],r['S']],autonomous=[p['H'],p['S']],shuffled=r['shuffle'],empty=['',''])
            if 'other' in p:
                variants={f'plan{j}':[h,s] for j,(h,s,ok) in enumerate(p['other'],1)}
            items=[next(encode(tok,dict(r,H=h,S=s),arm,'Y')) for h,s in variants.values()]
            targets=[[a for a,b in zip(t['ids'],t['labels']) if b=='Y'] for t in items]
            assert targets[0] and all(t==targets[0] for t in targets)
            values=[float(x['Y'].mean()) for j in range(0,len(items),4) for x,_ in padded(model,arm,items[j:j+4])]
            tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(zip(variants,values),query=r['query'],paper=r['paper_id'],valid_plan=p['ok'],tokens=len(targets[0]),checkpoint=pin),allow_nan=False))
            os.replace(tmp,f)
            if i%25==0:print(i+1,len(rows),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        from wave_watch import BASE
        prepare(BASE,len(sys.argv)>2)
    else:run(*sys.argv[1:4])
