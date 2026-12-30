from pathlib import Path
import json, re, ast, statistics, datetime, hashlib, csv, math
import xlsxwriter
F=Path.home()/'Documents/SARsmith/final'
C=F.parent/'campaign0959'
def read(p):return json.loads(p.read_text()) if p.is_file() else {}
runs={d.parent.name:d.parent for pat in ('[ab]/*/early_stopping.json','*_sec5*/early_stopping.json') for d in C.glob(pat)}
runs.update({p.parent.name:p.parent for p in (F/'training').rglob('resolved_config.json')})
coverage=[];summary=[];rows=[];sources=[];charts=[];curves=[]
for name,p in sorted(runs.items(),key=lambda v:(not v[0].startswith('final'),v[0])):
 cfg=read(p/'resolved_config.json'); budget=read(p/'resolved_budget.json');spe=budget.get('steps_per_epoch') or 1
 e=read(p/'early_stopping.json');hist=e.get('history',[])
 out=(p/'train.out').read_text(errors='replace') if (p/'train.out').exists() else ''
 gaps={int(i):(ast.literal_eval(t),ast.literal_eval(v)) for i,t,v in re.findall(r'\[gap\] step (\d+)  per-field train (\{.*?\})  val (\{.*?\})',out)}
 log={}
 if (p/'train_log.jsonl').exists():
  for line in (p/'train_log.jsonl').open():
   if not line.endswith('\n'):continue
   r=json.loads(line)
   if 'lr' in r:log[len(log)+1]=r
 if name.startswith('final'):
  task=name.split('_')[-1]
  panel={'M5-H':'H','M3-R':'HS','M5-S':'HS'}.get(task,'Complete')
  index={(v['paper_id'],v['pair_uid'],v['plan_id']):v for v in map(json.loads,(F/'production'/(panel+'_train.jsonl')).open())}
  def units(v):
   h,s=[' '.join((v.get(k) or '').split()) for k in ('hypothesis','strategy')]
   prompt=(v['parent_smiles'],v['objective'])
   if task=='M5-S':prompt+=(h,)
   if task=='M3-M':prompt+=(h,s)
   return [h,s,prompt,v.get('product'),v['paper_id']]
  sets=[set() for _ in range(5)];allsets=[set() for _ in range(5)]
  for v in index.values():
   for z,y in zip(allsets,units(v)):
    if y:z.add(y)
  for step,r in log.items():
   for eid in r['example_ids']:
    v=index[tuple(eid.split('|')[1:4])]
    for z,y in zip(sets,units(v)):
     if y:z.add(y)
   if step%10==0 or step==len(log):
    coverage.append([task,step,step/spe,*[len(z) for z in sets],*[len(z) for z in allsets]])
 if not hist:
  hist=[dict(epoch=i/spe,value=statistics.mean(v.values()),detail=dict(field_values=v)) for i,(t,v) in gaps.items() if v]
 if not hist:continue
 start=len(rows)
 for j,h in enumerate(hist):
  step=round(h['epoch']*spe);f=h['detail'].get('field_values',{});tr=gaps.get(step,({},{}))[0];r=log.get(step,{});ex=r.get('exposure',{})
  mean=lambda d:statistics.mean(z) if (z:=[v for k,v in d.items() if not k.startswith('_') and isinstance(v,(float,int))]) else None
  a,b=mean(tr),mean(f)
  row=[name,step,h['epoch'],h['value'],a,b,b-a if a!=None and b!=None else None,f.get('_structure'),*[f.get(k) for k in ('hypothesis','strategy','product')],*[tr.get(k) for k in ('hypothesis','strategy','product')],*[ex.get('distinct_'+k) for k in ('records','plans','canonical_products','papers')],r.get('lr'),r.get('grad_norm'),h.get('detail',{}).get('aggregate_value'),h.get('ckpt')]
  rows.append(row)
 block=rows[start:];trained=[z for z in block if z[1] and z[3]!=None]
 if not trained:continue
 best=min(trained,key=lambda z:z[3]);last=trained[-1];zero=next((r for r in block if not r[1]),None)
 summary.append([name,str(cfg.get('arms')),cfg.get('rank'),cfg.get('alpha'),cfg.get('lr'),cfg.get('dropout'),budget.get('sampler'),budget.get('lr_decay_steps'),cfg.get('seed'),zero[3] if zero else None,best[3],best[1],best[2],best[5],best[6],best[8],best[9],best[10],last[3],last[1],e.get('stopped_reason','In progress'),str(e.get('restore_target') or ''),best[4],zero[5] if zero else None,last[5]])
 if name.startswith('final'):charts.append((name,start+1,len(rows)))
 for k in ['resolved_config.json','early_stopping.json','train.out','train_log.jsonl']:
  if (p/k).exists():sources.append([name,k,str(p/k),hashlib.sha256((p/k).read_bytes()).hexdigest()])
inv=read(F/'extended/inventory.json')
q=read(F/'queue.json');dec=q['decision']
wb=xlsxwriter.Workbook(str(F/'Training.tmp.xlsx'),{'strings_to_urls':False})
title=wb.add_format(dict(font_size=16,bold=True,font_color='white',bg_color='#10314D',valign='vcenter'))
head=wb.add_format(dict(bold=True,font_color='white',bg_color='#007777',text_wrap=True,valign='vcenter'))
fm=[wb.add_format(dict(bg_color=c,valign='vcenter',text_wrap=True)) for c in ('#E9F3F5','#FFFFFF')]
num=[wb.add_format(dict(bg_color=c,num_format='0.000000',valign='vcenter')) for c in ('#E9F3F5','#FFFFFF')]
def table(tag,desc,cols,data,widths=None,ht=22):
 ws=wb.add_worksheet(tag);ws.hide_gridlines(2);ws.freeze_panes(3,1);ws.set_tab_color('#007777');ws.set_row(0,34);ws.merge_range(0,0,0,max(1,len(cols)-1),desc,title);ws.set_row(2,35)
 for j,col in enumerate(cols):ws.set_column(j,j,(widths or {}).get(j,17));ws.write(2,j,col,head)
 for i,row in enumerate(data):
  ws.set_row(i+3,ht)
  for j,v in enumerate(row):ws.write(i+3,j,v,(num if isinstance(v,float) else fm)[i%2])
 ws.autofilter(2,0,2+len(data),len(cols)-1)
 return ws
table('Overview','SARsmith   /   Training evidence     •     '+datetime.datetime.now().strftime('%d %b %Y   %H:%M Israel'),['Question','Evidence'],[
['Rank decision',f"Rank 32 selected. Rank 8 minus rank 32 hypothesis loss {dec['delta']:.6f}, paired 95% interval {dec['ci']} across {dec['papers']} publications."],
['Production','Pinned ChemDFM, rank 32, alpha 64, learning rate 3e-5, original cosine decay, dropout 0.05, BF16. One epoch of patience. Five epochs maximum.'],
['Interpretation','Component content loss drives production selection. Historical monitor values include formatting. The minimum and restored snapshot may differ. Use the restored path for identity.'],
['Molecular control','M1 and M3-M share 9,260 records. M3-M uses reference reasoning for product loss. This teacher-forced result cannot establish autonomous generation accuracy.'],
['M5-H','Provisional while training. Live rows use rounded log values. Missing fields and step zero stay blank if unavailable.'],
['Coverage','Exposure counts are cumulative unique identities from optimizer logs. Plans are distinct from normalized hypotheses. Gaps use validation minus fixed training diagnostic content.'],
['Benchmark','Test-Full 520 queries across 11 methods. Test-Clean 428 for Mol2Mol alone. Test outcomes remain sealed during selection.'],
['Historical exposure','Four superseded panels contained 132–136 official test publications each. Panel membership does not establish training exposure. Those adapters are excluded from production.']],{0:25,1:108},48)
table('Runs','Optimization and final models   /   Minimum trained monitor by run','Run|Arm|Rank|Alpha|LR|Dropout|Sampler|Decay steps|Seed|Frozen monitor|Best monitor|Best step|Best epoch|Best content|Content gap|Hypothesis|Strategy|Product|Last monitor|Last step|Stop reason|Restore path|Train content at best|Frozen content|Last content'.split('|'),summary,{0:39,1:21,6:24,20:34,21:70},43)
table('Dynamics','Held-out and fixed-subset training losses   /   Steps count completed optimizer updates','Run|Step|Epoch|Monitor|Train content|Validation content|Gap|Format validation|H val|S val|Y val|H train|S train|Y train|Records seen|Plans seen|Products seen|Papers seen|Learning rate|Gradient norm|Aggregate|Snapshot'.split('|'),rows,{0:40,21:68})
ws=wb.add_worksheet('Learning curves');ws.hide_gridlines(2)
for i,(name,first,last) in enumerate(charts):
 for n,(axis,label) in enumerate([(1,'Optimizer updates'),(2,'Epoch'),(14,'Distinct records')]):
  ch=wb.add_chart({'type':'scatter','subtype':'straight'})
  for j,col,color in [(4,'Fixed train','#D47728'),(5,'Validation','#057474')]:
   ch.add_series({'name':col,'categories':['Dynamics',first+2,axis,last+2,axis],'values':['Dynamics',first+2,j,last+2,j],'line':{'color':color,'width':2}})
  ch.set_title({'name':name+'   /   Content loss'});ch.set_x_axis({'name':label});ch.set_legend({'position':'bottom'});ws.insert_chart(i*17,n*8,ch)
table('Populations','SARsmith-12K v1   /   Preserved publication splits',['Split','Records','Publications','Queries'],[['Train',9398,921,2372],['Validation',1124,112,308],['Test',1967,190,520],['Total',12489,1223,3200]],{0:25})
keys=list(next(iter(inv.values())))
table('Extended','SARsmith-Extended v1   /   Before production scope filtering',['Population']+keys,[[n]+[v.get(k) for k in keys] for n,v in inv.items()],{0:28})
table('Architecture','Final eligible training and validation records',['Component','Input','Output','Population','Train','Validation','Sampling unit'],[[m,x,y,p,23485 if p=='H' else 9260,2679 if p=='H' else 1039,u] for m,x,y,p,u in [('M1','X,G','Y','Complete','Prompt'),('M3-R','X,G','H,S','HS','Hypothesis'),('M3-M','X,G,H,S','Y','Complete','Prompt'),('M5-H','X,G','H','H','Hypothesis'),('M5-S','X,G,H','S','HS','Strategy'),('M5-M','X,G,H,S','Y','Complete','Shared M3-M')]])
table('Intervention','Historical M3-M   /   Teacher-forced prediction only',['Condition','Product loss','Source'],[[n,read(C/(n+'.json'))['field_values']['product'],str(C/(n+'.json'))] for n in ['correct','empty','shuffled']],{2:90})
table('Coverage','Cumulative coverage from consumed example IDs   /   Prompt includes component inputs',['Task','Update','Epoch','H seen','S seen','Prompts seen','Y strings seen','Papers seen','H eligible','S eligible','Prompts eligible','Y strings eligible','Papers eligible'],coverage)
table('Replication','M5-H repeated controls and rank comparison   /   Monitor and field minima may differ',['Run','Best aggregate','H at best aggregate','Minimum H','Epoch at H minimum'],[[r[0],r[10],r[15],*min((v[8],v[2]) for v in rows if v[0]==r[0] and v[1]>0 and v[8]!=None)] for r in summary if r[15]!=None and r[16]==None and not r[0].startswith('final')],{0:42})
table('Provenance','Training artifacts   /   SHA-256',['Run','Input','Path','Digest'],sources,{0:38,1:28,2:90,3:72},42)
wb.close();(F/'Training.tmp.xlsx').replace(F/'Training.xlsx')
print(len(summary),len(rows),len(charts))
