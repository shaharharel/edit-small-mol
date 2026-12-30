"""Paper-paired pointwise differences. Does not correct selection or estimate seed variance."""
import json
from pathlib import Path
import numpy as np

root=Path.home()/'Documents/SARsmith/campaign0959'
def history(path):
    doc=json.loads(path.read_text())
    if 'extra' in doc:doc=doc['extra']['early_stop']
    return [x for x in doc['history'] if x['is_trained']]

def fields(row,field='hypothesis'):
    return row['detail']['field_paper_values'][field]

def paired(first,second,field='hypothesis'):
    a,b=fields(first,field),fields(second,field)
    assert set(a)==set(b)
    dif=np.array([b[k]-a[k] for k in sorted(a)])
    sample=np.random.default_rng(20261222).choice(dif,(20000,len(dif))).mean(axis=1)
    return len(dif),round(dif.mean(),6),np.quantile(sample,[.025,.975]).round(6).tolist(),int(sum(dif<0))

if __name__=='__main__':
    ref=min(history(next(root.glob('b/m5h_FULL*/early_stopping.json'))),key=lambda x:x['value'])
    for path in sorted(root.glob('?/codex_*_0959*/early_stopping.json')):
        h=history(path)
        best=min(h,key=lambda x:x['value'])
        if 'p1_' in path.parent.name:continue
        first=min((x for x in h if x['epoch']<=1),key=lambda x:x['detail']['field_values']['hypothesis'])
        print(path.parent.name,'vs full',paired(ref,best),'vs epoch one',paired(first,best))
