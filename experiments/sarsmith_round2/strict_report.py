"""Compare inherited incumbents against additional evaluations only."""
from wave_watch import BASE
from strict_wave import audit
import json,pandas as pd
D=BASE/'strict-v1'
def refresh():
    table=[]
    for a in ['A1','A2','A3','A4','A5','A6','B1','B2','B3','B4']:
        path=BASE/(a+'.metrics.jsonl')
        final=D/'selected'/a/'events.jsonl'
        if final.is_file() and (BASE/'validation20v2/gates'/a/'final').exists():path=final
        events=list(map(json.loads,path.open()))
        lineage=D/(a+'.json')
        local=D/'gcp/strict-v1/production'/a/'lineage.json'
        if local.exists():lineage=local
        record=dict(arm=a,**audit(path))
        if a in ('B1','B2','B3','B4'):
            record.update(budget_policy="original 3500 updates, continuation held" if a in ("B1","B2") else "strict patience continuation from 3500",matched_budget=3500)
        if lineage.exists():
            src=json.loads(lineage.read_text())
            old=src['step']
            evals=[e for e in events if e['event']=='evaluation']
            first=next(e for e in evals if e['step']==src['best_step'])
            assert first['common']['query_y']==src['incumbent']
            def gain(e):
                c=e['common']
                return 100*(1-c['alignment']/c['constant']) if c.get('constant') else None
            record.update(original_step=first['step'],original_loss=src['incumbent'],original_alignment_gain_pct=gain(first),best_sha256=src['hashes']['best.pt'],latest_sha256=src['hashes']['latest.pt'],source=src['source'],archive=src['archive'])
            updates=[e for e in events if e['event']=='train' and e['step']>old]
            new=[e for e in evals if e['step']>old]
            if updates:record.update(continued_last_update=updates[-1]['step'],extra_optimizer_hours=sum(e['seconds'] for e in updates)/3600)
            if new:
                e=min(new,key=lambda e:e['common']['query_y'])
                record.update(continued_best_step=e['step'],continued_best_loss=e['common']['query_y'],continued_alignment_gain_pct=gain(e),improved=e['common']['query_y']<src['incumbent'])
        table.append(record)
    df=pd.DataFrame(table)
    tmp=D/'comparison.tmp'
    df.to_csv(tmp,index=False)
    tmp.replace(D/'comparison.csv')
if __name__=='__main__':refresh()
