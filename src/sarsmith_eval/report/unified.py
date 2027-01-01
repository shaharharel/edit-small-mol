"""Query-weighted reports. No attempt-level independence assumption."""
from collections import defaultdict
from itertools import combinations
import csv,hashlib,html,json,os
from pathlib import Path
import pandas as pd
import numpy as np
from paper_clustered_uncertainty import clustered_ci_columns

RECOVERY='hit_D recall_D hit_E recall_E hit_S recall_S hit_P recall_P scaffold novel_scaffold alternative_scaffold_recall exact_change exact_change_recall retain_hit change_hit retain_recall change_recall'.split()
QUALITY='valid connected_fraction yield_nonparent diversity unique parent compliant_fraction scaffold_diversity max_tan delta_tan'.split()
PRIMARY=RECOVERY+QUALITY+'R1_complete R1_operations R1_generic_only R2_pair_similarity R3_strategy_jaccard R4_coverage R5_molecular_delta R5_edit_delta'.split()
BINARY=set('hit_D hit_E hit_S hit_P scaffold novel_scaffold exact_change retain_hit change_hit'.split())

def contrasts(df,root):
    """Group identical cluster draws, including pairwise complete-case masks."""
    groups=defaultdict(list)
    for k,sub in df.groupby('K'):
        methods={m:x.set_index('query').sort_index() for m,x in sub.groupby('model')}
        for a,b in combinations(methods,2):
            left,right=methods[a],methods[b]
            idx=left.index.intersection(right.index)
            x,y=left.loc[idx],right.loc[idx]
            if not x.paper.equals(y.paper):raise ValueError('Unmatched paper assignments')
            cols=[c for c in PRIMARY if c in sub]
            v,w=x[cols].to_numpy(float),y[cols].to_numpy(float)
            for j,col in enumerate(cols):
                ok=np.isfinite(v[:,j])&np.isfinite(w[:,j])
                n=int(ok.sum())
                if not n:continue
                papers=tuple(x.paper[ok])
                l,r=v[ok,j],w[ok,j]
                delta=l-r
                item=dict(first=a,second=b,K=k,metric=col,n=n,papers=len(set(papers)),common=len(idx),
                          first_available=len(left),second_available=len(right),left=l.mean(),right=r.mean(),
                          diff=delta.mean(),low=None,high=None,greater=int(sum(delta>0)),equal=int(sum(delta==0)),
                          less=int(sum(delta<0)),population_sha256=hashlib.sha256(json.dumps(idx[ok].tolist()).encode()).hexdigest(),
                          exploratory=True)
                groups[papers].append((item,delta))
    out=[];cache=root/'.ci';cache.mkdir(exist_ok=True)
    for papers,items in groups.items():
        if len(set(papers))>=2:
            values=np.stack([d for _,d in items],axis=1)
            key=hashlib.sha256(json.dumps([papers,values.shape,10000,'paired-v1']).encode()+values.tobytes()).hexdigest()
            path=cache/(key+'.json')
            if path.exists():ci=json.loads(path.read_text())
            else:
                ci=clustered_ci_columns(list(papers),values,n_boot=10000)
                temp=path.with_suffix('.tmp');temp.write_text(json.dumps(ci));temp.replace(path)
            for (item,_),(d,l,h) in zip(items,ci):
                item.update(diff=d,low=l,high=h)
        out.extend(r for r,_ in items)
    return pd.DataFrame(out)

def curves(df,path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path/'recovery.pdf') as pdf:
        for n,(total,g) in enumerate(df.groupby('cohort')):
            names=sorted(g.model.unique())
            for start in range(0,len(names),7):
                fig,axs=plt.subplots(2,2,figsize=(9,6),layout='constrained')
                for ax,k,title in zip(axs.flat,['hit_D','hit_E','hit_P','novel_scaffold'],
                                      ['Exact product','Episode','Same paper','Alternative scaffold']):
                    for m in names[start:start+7]:
                        x=g[g.model==m].sort_values('K')
                        if k in x:ax.plot(x.K,x[k]*100,marker='o',ms=3,lw=1.4,label=str(m))
                    ax.set(title=title,xlabel='Product slots',ylabel='Hit rate (%)',ylim=(0,None))
                    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
                axs[0,0].legend(fontsize=7,frameon=False)
                fig.suptitle('Queries with identical coverage across K · '+str(total)[:10])
                pdf.savefig(fig);plt.close(fig)

def gallery(path):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from .alignment import mapmol
    sample={}
    with (path/'attempts.jsonl').open() as f:
        for line in f:
            t=json.loads(line)
            kind=('invalid' if not t['valid'] else 'parent' if t.get('parent_copy') else
                  'conflict' if t.get('conflict') else 'exact' if t.get('hit_D') else 'other')
            key=(t['model'],kind)
            if key not in sample:sample[key]=t
    def esc(v):return html.escape(str(v or ''))
    with (path/'examples.html').open('w') as f:
        print('<meta charset=utf-8><style>body{font:16px system-ui;margin:4%;max-width:1100px;color:#20334a}article{break-inside:avoid;border-top:1px solid #9caebe}code{overflow-wrap:anywhere}</style><h1>Generation examples</h1>First observed case per category and method. Alignment highlights are approximate.',file=f)
        for (m,k),t in sorted(sample.items()):
            print('<article><h2>',esc(m),' · ',k,'</h2>',esc(t['query']),'slot',int(t['attempt_index'])+1,file=f)
            for j in ['objective','hypothesis','strategy','parent','smiles','local_verdict','structural_verdict']:
                if t.get(j):print('<p><b>'+j+'</b> <code>'+esc(t[j])+'</code></p>',file=f)
            x=Chem.MolFromSmiles(t['parent']);y=Chem.MolFromSmiles(t.get('canonical') or '')
            if x and y and y.GetNumAtoms():
                try:
                    rdDepictor.Compute2DCoords(x);marks=mapmol(x,y)
                    for mol,(atoms,bonds) in zip((x,y),marks):
                        d=rdMolDraw2D.MolDraw2DSVG(475,285);d.DrawMolecule(mol,highlightAtoms=atoms,highlightBonds=bonds);d.FinishDrawing()
                        svg=d.GetDrawingText();print(svg[svg.index('<svg'):],file=f)
                except (ValueError,RuntimeError,TypeError):print('Alignment unavailable',file=f)
            print('</article>',file=f)

def build(output):
    root=Path(output)
    data=pd.DataFrame(json.loads(x) for x in (root/'queries.jsonl').open() if x.strip())
    if data.empty:raise ValueError('No scored query prefixes')
    if data.duplicated(['model','query','K']).any() or data.groupby('query').paper.nunique().max()>1:
        raise ValueError('Duplicate prefix or inconsistent publication')
    by=['model','K'];groups=data.groupby(by,sort=True)
    cols=[c for c in data.select_dtypes(include=['number','bool']) if c not in by]
    mu=groups[cols].mean();counts=groups[cols].count()
    overview=groups.agg(queries=('query','size'),publications=('paper','nunique'))
    overview['cohort']=groups['query'].agg(lambda q:hashlib.sha256(json.dumps(sorted(q)).encode()).hexdigest())
    summary=overview.join(mu).reset_index()
    denom=counts.stack().rename('n').to_frame().join(mu.stack().rename('mean')).reset_index()
    denom.columns=['model','K','metric','n','mean']
    denom['numerator']=(denom.n*denom['mean']).round().where(denom.metric.isin(BINARY))
    denom=denom.merge(overview.reset_index()[by+['queries']],on=by);denom['missing']=denom.queries-denom.n
    def section(keys):
        return summary[by+['queries','publications']+[c for c in keys if c in cols]]
    paired=contrasts(data,root)
    tabs={'Recovery':section(RECOVERY),'Generation':section(QUALITY+sorted(set(cols)-set(QUALITY+RECOVERY)-{c for c in cols if c.startswith('R')})),
          'Reasoning':section(sorted(c for c in cols if c.startswith('R'))),'Paired':paired,
          'Denominators':denom,'Summary':summary}
    notes=['Exploratory. Rates use fractions. Query means exclude unavailable values. Counts are per query unless otherwise labeled.',
           'D direct, E episode, P paper, S verified series only. Novel scaffold uses eligible queries.',
           'Contrast = first minus second on paired observed queries. Greater and less describe the metric direction, not preference.',
           '95% pointwise intervals from 10,000 publication-clustered replicates. No multiplicity correction. One cluster cannot support an interval.',
           'Coverage can vary across methods and K. Each panel in recovery.pdf is restricted to one identical set of query identifiers.',
           'R1–R5 are computational diagnostics. Structural checker support does not establish biological activity or scientific correctness.',
           'Attempt and plan evidence, scoring versions, eligibility and hashes are in the accompanying files.']
    tabs['Read me']=pd.DataFrame({'Interpretation':notes})
    for name,frame in tabs.items():
        stem=name.lower().replace(' ','-')
        frame.to_csv(root/(stem+'.csv'),index=False)
        frame.to_json(root/(stem+'.json'),orient='records',double_precision=15)
    curves(summary,root);gallery(root)
    tmp=root/'report.pending.xlsx'
    with pd.ExcelWriter(tmp,engine='xlsxwriter',engine_kwargs={'options':{'strings_to_urls':False,'strings_to_formulas':False}}) as w:
        header=w.book.add_format(dict(bg_color='#19374E',font_color='white',bold=True))
        fmt=w.book.add_format({'num_format':'0.0000'})
        pct=w.book.add_format({'num_format':'0.0%'})
        for label,frame in tabs.items():
            frame.to_excel(w,index=False,sheet_name=label)
            sheet=w.sheets[label];sheet.freeze_panes(1,min(2,len(frame.columns)))
            sheet.hide_gridlines(2);sheet.set_row(0,26)
            if len(frame.columns):sheet.autofilter(0,0,len(frame),len(frame.columns)-1)
            for i,c in enumerate(frame.columns):
                width=136 if label=='Read me' else max(20 if i<2 else 13,len(c)+4,35 if c=='metric' else 0)
                style=pct if c in BINARY or c.startswith('recall_') else fmt if frame[c].dtype.kind=='f' else None
                sheet.set_column(i,i,width,style);sheet.write(0,i,c,header)
    tmp.replace(root/'Evaluation.xlsx')
    return summary
