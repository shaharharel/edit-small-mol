"""Training-only opportunity census. Candidate pairs are unordered, not negative labels."""
from wave_watch import BASE
from native_sites19 import witness
from edit_pairs17 import motifs
from cf17 import role,pattern,reject,present
from sarsmith_model.round2 import norm
import pandas as pd, itertools,re,html,base64,collections
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from io import BytesIO

def run():
    target=BASE/'expansion17'
    d=pd.read_parquet(BASE.parent/'dataset/train.parquet')
    d=d[d.eligible].copy()
    assert set(d.partition)=={'train'} and d.pair_uid.is_unique
    for f in 'GHS':d[f.lower()]=d[f].map(norm)
    d['x']=d.canonX
    d['y']=d.canonY
    results=[]
    def record(label,ids,n):
        sub=d.loc[list(ids)]
        results.append(dict(category=label,parents=sub.x.nunique(),papers=sub.paper_id.nunique(),records=len(ids),pairs=int(n)))
        print(results[-1],flush=True)
    def different(group,diff):
        fields=list(group+diff)
        sub=d[d[fields].ne('').all(axis=1)]
        counts=lambda cols:sub.groupby(list(cols)).pair_uid.transform('size')
        partners=counts(group)
        for size in range(1,len(diff)+1):
            for cols in itertools.combinations(diff,size):
                partners=partners+(-1)**size*counts(group+''.join(cols))
        record(group+' same / '+diff+' each different',sub.index[partners>0],partners.sum()//2)
    for g,k in [('x','g'),('xg','h'),('xg','sy'),('h','s'),('s','y')]:different(g,k)
    def pairs(label,edges):
        record(label,{i for pair in edges for i in pair},len(edges))
    # Direct verb-object links only, excluding ambiguous compound objectives.
    r=re.compile(r'\b(increase|enhance|raise|reduce|decrease|lower|minimize) (?:the )?(?:aqueous )?(solubility|lipophilicity|clearance|permeability|half-life|logp|logd|molecular weight|polarity|bioavailability)\b')
    groups=collections.defaultdict(lambda:[[],[]])
    cache={}
    for i,x,g in d[['x','g']].itertuples():
        hits=r.findall(g)
        if len(hits)!=1 or re.search(r'\b(not|without|avoid|prevent)\b',g):continue
        verb,prop=hits[0]
        if x not in cache:cache[x]=MurckoScaffoldSmiles(smiles=x,includeChirality=True)
        if cache[x]:groups[cache[x],prop][int(verb in ('increase','enhance','raise'))].append(i)
    pairs('Opposite explicit property directions / nonempty Murcko',[(i,j) for a,b in groups.values() for i in a for j in b])
    cols='pair_uid paper_id endpoint units value_before value_after unit_suspect value_suspect'.split()
    o=pd.concat([pd.read_parquet('data/v93_production_reference/tables/outcomes.parquet',columns=cols),
                 pd.read_csv('data/v93_claude2k_ingest/reference/outcomes.csv',usecols=cols,dtype=str)])
    o=o.merge(d[['pair_uid','paper_id','x','y']].assign(idx=d.index),on=['pair_uid','paper_id'])
    for k in ('value_before','value_after','unit_suspect','value_suspect'):o[k]=pd.to_numeric(o[k],errors='coerce')
    o=o[(o.unit_suspect==0)&(o.value_suspect==0)&(o.value_before>0)&(o.value_after>0)].copy()
    for k in ['endpoint','units']:o[k]=o[k].fillna('').map(norm)
    o=o[(o.endpoint!='')&(o.units!='')]
    edges=set()
    for _,group in o.groupby(['paper_id','x','endpoint','units','value_before']):
        for (i,y,v),(j,z,w) in itertools.combinations(group[['idx','y','value_after']].itertuples(index=False,name=None),2):
            if y!=z and max(v,w)>=2*min(v,w):edges.add(tuple(sorted((i,j))))
    pairs('Same paper, parent, endpoint, units, baseline / >=2x product value',edges)
    candidates=[]
    core=d[d[['g','h','s']].ne('').all(axis=1)]
    for _,grp in core.groupby(['paper_id','x','g']):
        if grp.s.nunique()<2:continue
        for a,b in itertools.combinations(grp.itertuples(),2):
            if a.y==b.y or a.s==b.s:continue
            for u,v in ((a,b),(b,a)):
                missing=motifs(u.y)-motifs(u.x)-motifs(v.y)
                verified=[m[0] for m in pattern.finditer(u.S) if m[0].lower() in missing and role(u.S,m)=='introduce' and not reject.search(u.S)]
                candidates.append((u.Index,v.Index,','.join(sorted(missing)),','.join(verified),witness(u,v)))
    t=pd.DataFrame(candidates,columns=['source','other','missing','explicit','witness'])
    t['donor_uid']=d.loc[t.source,'pair_uid'].values
    t['other_uid']=d.loc[t.other,'pair_uid'].values
    t['paper']=d.loc[t.source,'paper_id'].values
    t.to_csv(target/'NativeSwaps.csv',index=False)
    for k,q in [('All swaps',t),('Post-hoc site witness',t[t.witness!='']),('Missing motif',t[t.missing!='']),('Explicit introduction screen',t[t.explicit!=''])]:
        pairs(k,set(tuple(sorted(x)) for x in q[['source','other']].itertuples(index=False,name=None)))
    pd.DataFrame(results).to_csv(target/'Opportunities.csv',index=False)
    chosen=[]
    for part,limit in [(t[t.witness!=''],6),(t[t.explicit!=''],8),(t[t.missing!=''],16),(t,25)]:
        for item in part.itertuples():
            if len(chosen)>=limit:break
            if item.paper not in {c.paper for c in chosen}:chosen.append(item)
    doc=['<meta charset=utf-8><style>body{margin:auto;max-width:1100px;font:16px/1.5 system-ui;color:#18374b}article{page-break-inside:avoid;border-top:1px solid #9ab;padding:1em}img{max-width:100%}</style><h1>Extended training · Native strategy swaps</h1>Both products are published. Screening concerns the left strategy applied to the right product. No synthetic text or outcomes supplied.']
    for n,c in enumerate(chosen,1):
        a,b=d.loc[c.source],d.loc[c.other]
        im=Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in [a.y,a.x,b.y]],molsPerRow=3,subImgSize=(350,270),legends=['Product A','Shared parent','Product B'])
        buf=BytesIO();im.save(buf,'PNG')
        reason=c.witness or ('Review for local contradiction: introduction of '+c.explicit+' is supported in A but absent in B.' if c.explicit else 'Reject as a negative. '+('A alone gains '+c.missing+', but an obligatory operation was not established.' if c.missing else 'Different products and strategy wording alone do not prove incompatibility.'))
        doc.append(f'<article><h2>{n}. {html.escape(a.doi)}</h2>Objective A · {html.escape(a.G)}<br>Objective B · {html.escape(b.G)}<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">')
        for title,p in [('A',a),('B',b)]:doc.append(f'<p><b>{title} · {p.pair_uid}</b><br>H · {html.escape(p.H)}<br>S · {html.escape(p.S)}</p>')
        doc.append('<strong>'+html.escape(reason)+'</strong></article>')
    (target/'NativeSwaps.html').write_text(''.join(doc))
    print('Cases',len(chosen))
if __name__=='__main__':run()
