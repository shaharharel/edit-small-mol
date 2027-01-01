"""Refresh from the existing dynamics workbook without touching training artifacts."""
from pathlib import Path
import json,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from wave_watch import BASE as w

def refresh():
    out=w/'expansion17'
    out.mkdir(exist_ok=True)
    book=pd.ExcelFile(w/'Dynamics.xlsx')
    v=book.parse('Curves')
    j=book.parse('JEPA')
    v=v.merge(j,on=['arm','step'],how='left',validate='one_to_one')
    o=pd.read_parquet(w/'sampler_replay.parquet')
    axes={'step':'Optimizer updates','epoch':'Epoch','supervised':'Supervised tokens','distinct':'Distinct supervised transformations'}
    plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
    groups=['A1 A2 A3 A4 A5 A6','A4 B1 B2 A5 B3 B4','A2 A4 A3 A5','A2 A4 B1 B2','A3 A5 A6 B3 B4','B1 B3 B2 B4','A4 A5 C1 C2','B3 D1 D2',' '.join(sorted(set(v.arm)))]
    plots=[('query_y','fixed_y','Product NLL per query'),('loss_Y','fixed_Y','Product token NLL'),('gap',None,'Query NLL gap'),('loss_H','fixed_H','Hypothesis token NLL'),('loss_S','fixed_S','Strategy token NLL'),('loss_F','fixed_F','Format token NLL'),('common','fixed_train','Alignment loss'),('lr',None,'Learning rate'),('grad_norm',None,'Gradient norm')]
    with PdfPages(out/'curves.tmp.pdf') as pdf:
        for a,g in v.groupby('arm'):
            family='A1' if a=='A1' else 'A2' if a in ('A2','A3') else 'A4'
            s=o[(o.family==family)&(o.XY!='')].drop_duplicates('XY').step.sort_values()
            raw={}
            for line in (w/(a+'.metrics.jsonl')).read_text().splitlines():
                e=json.loads(line)
                if e['event']=='resume':raw={k:d for k,d in raw.items() if k<=e['step']}
                if e['event']=='train':raw[e['step']]=(e['lr'],e['grad_norm'])
            g=g.copy()
            g['distinct']=s.searchsorted(g.step,side='right')
            v.loc[g.index,'distinct']=g.distinct
            g['lr']=[raw.get(i,(None,None))[0] for i in g.step]
            g['grad_norm']=[raw.get(i,(None,None))[1] for i in g.step]
            best=g.loc[g.query_y.idxmin()]
            boundary={'A4':5524,'A5':5524,'B3':3500,'B4':3500}.get(a)
            final=int(g.step.max())
            note=f'   |   Shaded continuation after {boundary}' if boundary else ''
            for x,label in axes.items():
                fig,ax=plt.subplots(3,3,figsize=(11,8),layout='constrained')
                fig.suptitle(f'{a}    Blue validation   ·   Orange fixed train   ·   Best {best.step:.0f} (dotted)   ·   Final {final}'+note,fontsize=11)
                for p,(m,n,title) in zip(ax.flat,plots):
                    p.set_title(title)
                    if g[m].isna().all():p.set_axis_off();p.text(.3,.5,'Unavailable');continue
                    p.plot(g[x],g[m],color='#25567a',lw=1.45)
                    if n:p.plot(g[x],g[n],color='#ad6026',lw=1.3)
                    if boundary:
                        split=g.loc[g.step==boundary,x]
                        if len(split):p.axvspan(split.iloc[0],g[x].max(),color='#e9f0f4',zorder=-3)
                    p.axvline(best[x],ls=':',lw=1,color='.3')
                    if m=='common':p.plot(g[x],g.constant,color='.4',ls='--')
                    p.set_xlabel(label)
                pdf.savefig(fig);plt.close(fig)
        for names in groups:
            sub=v[v.arm.isin(names.split())]
            if sub.arm.nunique()<2:continue
            fig,ax=plt.subplots(2,2,figsize=(11,8),layout='constrained')
            fig.suptitle('Common validation   |   Query-weighted product NLL   ·   Points mark observed minima')
            for p,(x,label) in zip(ax.flat,axes.items()):
                for a,g in sub.groupby('arm'):
                    best=g.loc[g.query_y.idxmin()]
                    line,=p.plot(g[x],g.query_y,label=a)
                    p.scatter(best[x],best.query_y,color=line.get_color(),s=15)
                p.set_xlabel(label)
                p.legend(ncol=3,fontsize=8,frameon=False)
            pdf.savefig(fig);plt.close(fig)
    os.replace(out/'curves.tmp.pdf',out/'curves.pdf')
    v.to_csv(out/'observations.csv',index=False)
if __name__=='__main__':refresh()
