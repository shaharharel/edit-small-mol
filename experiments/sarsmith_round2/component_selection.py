"""Observe recorded minima without training, checkpoint changes or generation."""
import hashlib, json, sys
from pathlib import Path
import pandas as pd

def run(root):
    rows, inventory=[],[]
    reg=pd.read_csv(root/'expansion17/registry.csv').set_index('arm')
    for a in "A1 A2 A3 A4 A5 A6 B1 B2 B3 B4".split():
        events=[json.loads(s) for s in (root/(a+'.metrics.jsonl')).read_text().splitlines()]
        ev={e['step']:e for e in events if e['event']=='evaluation'}
        selected=int(reg.loc[a,'best_step'])
        assert abs(ev[selected]['common']['query_y']-reg.loc[a,'best_query_Y'])<1e-9
        hashes={e['sha256']:e['step'] for e in events if e['event'] in ('best','checkpoint')}
        paths=[root/'validation20v2/gates'/a/'best.pt']
        for sub in ['archive','selected','gcp/production']:
            paths.extend((root/'strict-v1'/sub/a).glob('*.pt'))
        paths.extend((root/"completed-curves").glob(a+"-step*.pt"))
        found=set()
        for f in paths:
            if not f.exists(): continue
            with f.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
            step=hashes.get(h)
            if step is not None: found.add(step)
            inventory.append(dict(model=a,step=step,file=str(f),sha256=h,verification='Hash matched' if step else 'Unmatched history'))
        for step,location in [(selected,'selected'),(max(ev),'latest')]+([(5524,'pre-continuation')] if a in ('A4','A5') else []):
            if step not in found:
                inventory.append(dict(model=a,step=step,file=('GCP' if a in ('A4','A5') else 'BIU')+' '+location,verification='Remote listing and logs'))
                found.add(step)
        for k in ['H','S','Y','query_y','alignment']:
            def loss(e):
                v=e['common']
                return v['loss'].get(k) if k in ('H','S','Y') else v.get(k)
            points=[e for e in ev.values() if loss(e) is not None]
            if not points:continue
            assert all(e['common']['queries']==308 for e in points)
            b=min(points,key=loss); val=loss(ev[selected]);delta=val-loss(b)
            rows.append(dict(model=a,component=k,step=b['step'],epoch=b['epoch'],minimum=loss(b),selected_step=selected,
                selected_epoch=ev[selected]['epoch'],at_selected=val,deterioration=delta,percent=100*delta/loss(b),
                availability='Located' if b['step'] in found else 'Not located'))
    out=root/'completed-curves'
    with pd.ExcelWriter(out/'Checkpoint-selection.xlsx',engine='xlsxwriter') as writer:
        for title,t in [('Component selection',pd.DataFrame(rows)),('Inventory',pd.DataFrame(inventory))]:
            t.to_excel(writer,sheet_name=title,index=False)
            w=writer.sheets[title];w.freeze_panes(1,2);w.autofilter(0,0,len(t),len(t.columns)-1)
            for i,key in enumerate(t):w.set_column(i,i,68 if key in ('file','sha256') else 21)
            t.to_csv(out/(title+'.csv'),index=False)
    for r in rows:
        if r['component']!='query_y':print(r['model'],r['component'],r['step'],round(r['epoch'],2),round(r['percent'],2),r['availability'])
if __name__=='__main__':run(Path(sys.argv[1]))
