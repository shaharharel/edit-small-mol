from meeting_cases import *
import ast,pickle,itertools,sys,numpy as np
from paper_clustered_uncertainty import clustered_ci_columns
from pathlib import Path
D=Path(__file__).parent
for f in ast.parse((D/'reason_extend.py').read_text()).body:
 if isinstance(f,ast.FunctionDef) and f.name in ('words','overlap'):exec(ast.unparse(f))
snap=json.loads((dest/'snapshot.json').read_text());panel=snap['panel']
clean=set((R/'SARsmith-12K-v1/sealed_clean_ids.txt').read_text().split())
methods=['M3','M5','M1','M0-Y','M0-HSY','DrugAssist','Qwen3-8B','MolOptAgent-7B','frequent','random','Mol2Mol']
assert set(methods)==set(tags)
ks=[1,2,5,10,20];rows=[];prov=[]
for m,q in itertools.product(methods,panel):
 f=dest/'metrics'/f'{m}_{q}.pkl'
 if f.exists() and (m!='Mol2Mol' or q in clean):
  rows+=pickle.loads(f.read_bytes());p=P/m/(q+'.json')
  prov.append(dict(model=m,query=q,file=str(p),sha256=sha(p)))
df=pd.DataFrame(rows).merge(pd.read_csv(dest/'transforms.csv'),on=['model','query','K'],validate='1:1')
assert len(df)==len(rows)==5*len(prov)
c=pd.read_json(dest/'cases.jsonl',lines=True);c=c[c['query'].isin(panel)].copy()
assert len(c)==40*len(panel)
ep=pd.concat(pd.read_parquet(p,columns=['episode_uid','hypothesis_text','strategy']) for p in Path('data/v93_recovered_episodes').glob('*episodes.parquet')).fillna('').set_index('episode_uid')
lit=defaultdict(set)
for a in csv.DictReader((R/'SARsmith-12K-v1/test_manifest.csv').open()):
 q=a['prompt_group_M2']
 if q in panel:lit[q].add(tuple(ep.loc[a['episode_uid']]))
for key,i in [('h',0),('s',1)]:
 c[key+'_overlap']=[max([overlap(t,ref[i]) or 0 for ref in lit[q]]) if t else np.nan for t,q in zip(c[key],c['query'])]
c['hs_overlap']=[overlap(h,s) for h,s in zip(c.h,c.s)]
c['exact']=(c.hit=='D')&(c.x!=c.y)
curves=[];chem=[];reason=[];checks=[];utility=[];strata=[];status=[];expos=[]
for k,m in itertools.product(ks,methods):
 g=df[(df.model==m)&(df.K==k)];n=len(g);w=n*k
 expected=len(clean.intersection(panel)) if m=='Mol2Mol' else len(panel)
 b=dict(Method=m,K=k,Queries=n,Publications=g.paper.nunique(),Scope='Clean only' if m=='Mol2Mol' else 'Common',Status='Pending' if not n else 'Partial' if n<expected else 'Available')
 r=b.copy();curves.append(r)
 if not n:continue
 for l,label in zip('DEP',['Exact','Episode','Paper']):
  r[label]=g['hit_'+l].sum();r[label+' %']=g['hit_'+l].mean();r[label+' recall']=g['recall_'+l].mean();r[label+' molecules']=len(set().union(*g['recovered_'+l]))
 r.update({'Series':'N/A','Valid %':g.valid.mean(),'Unique nonparent':g.unique_nonparent.mean(),'Diversity':g.diversity.mean()})
 z=dict(b,Slots=w)
 for a in 'valid unique unique_nonparent yield_nonparent diversity scaffold novel_scaffold max_tan parent_baseline delta_tan median_dist iqr_dist median_abs_dheavy training_novelty scaffold_diversity median_qed median_mw median_clogp'.split():
  z[a]=g[a].mean();z[a+' n']=g[a].count()
 for a in 'duplicates parent truncated failed_paths raw_parseable chemistry_failures native_ok'.split():
  z[a]=g[a].sum();z[a+' %']=z[a]/w
 for a in 'target_edits matched_edits episode_only paper_only'.split():z[a]=g[a].sum()
 chem.append(z)
 for rec in g.itertuples():
  for s in rec.direct_strata:strata.append(dict(Method=m,K=k,**s))
  for name,num in rec.status_counts.items():status.append([m,k,name,num])
 if m not in ('M3','M5','M0-HSY'):continue
 a=dict(b,Slots=w)
 for key in 'hypothesis_draws hypothesis_present hypothesis_distinct strategy_draws strategy_present strategy_distinct plan_draws complete_plans unique_plans strategy_operations generic contradictions undecidable verified_local missing_text_or_product reasoning_calls reasoning_tokens'.split():
  a[key]=g[key].sum(min_count=1)
 for key in ['within_plan','between_plan']:a[key]=g[key].mean();a[key+' n']=g[key].count()
 reason.append(a)
 if m=='M0-HSY':continue
 cc=c[(c.model==m)&(c.slot<=k)]
 plans=cc.drop_duplicates(['query','plan']);hh=plans[plans.plan<=5] if m=='M5' else plans
 a.update(H_lit=hh.h_overlap.mean(),S_lit=plans.s_overlap.mean(),HS_lexical=plans.hs_overlap.mean())
 for key in ['verdict','local','cat']:
  for name,sub in cc.groupby(key):
   checks.append([m,k,key,name,len(sub),len(sub)/w,sub.exact.sum(),sub.exact.mean()])
 for unit,part in [('draw',cc.groupby(['query','plan'])),('distinct text',cc.groupby(['query','h','s']))]:
  for _,v in part:
   s=v.s.iloc[0];utility.append([m,k,unit,bool(o.rc.EDIT_VERB.search(s)),bool(o.rc.GENERIC.search(s)),int(v.exact.any()),int((v.local=='VERIFIED_POSITIVE').any())])
curves=pd.DataFrame(curves);reason=pd.DataFrame(reason)
utility=pd.DataFrame(utility,columns='Method K Unit Operation Generic Exact Local'.split()).groupby(['Method','K','Unit','Operation','Generic']).agg(Plans=('Exact','size'),Exact=('Exact','sum'),Local=('Local','sum'),Rate=('Exact','mean')).reset_index()
stats=[]
measures='hit_D hit_E hit_P recall_D recall_E recall_P valid yield_nonparent scaffold max_tan delta_tan diversity novel_scaffold unique_nonparent parent truncated'.split()
for key in ('generic','strategy_operations','complete_plans','unique_plans'):
 df[key+'_rate']=df[key]/df.plan_draws
for key in ('verified_local','contradictions','undecidable','missing_text_or_product'):
 df[key+'_rate']=df[key]/df.K
for x,y in itertools.combinations([m for m in methods if m in set(df.model)],2):
 metrics=measures+(['within_plan','between_plan']+[key for key in df if key.endswith('_rate')] if (x,y)==('M3','M5') else [])
 a,b=[df[df.model==m].set_index(['query','K'])[metrics].unstack() for m in (x,y)]
 u=(a-b).dropna(how='all')
 for mask,cols in itertools.groupby(sorted(u.columns,key=lambda j:tuple(u[j].notna())),key=lambda j:tuple(u[j].notna())):
  sub=u.loc[list(mask),list(cols)];papers=[refs[q]['paper'] for q in sub.index]
  if not len(papers):continue
  for (metric,k),(avg,lo,hi) in zip(sub.columns,clustered_ci_columns(papers,sub.to_numpy(),n_boot=10000,seed=20261227)):
   stats.append([x,y,metric,k,len(papers),len(set(papers)),avg,lo,hi,'Clean pairs' if y=='Mol2Mol' else 'Common available'])
stats=pd.DataFrame(stats,columns=['A','B','Metric','K','Queries','Papers','A minus B','Low','High','Scope'])
stats.to_csv(dest/'paired.csv',index=False);curves.to_csv(dest/'curves.csv',index=False)
print(curves.tail(11)[['Method','Queries','Exact','Episode','Paper','Valid %']].to_string(index=False));print(reason.tail(2).T)
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
pubs=len({refs[q]['paper'] for q in panel})
subtitle=f"{len(panel)} matched queries   /   {pubs} publications   /   {snap['time'][:16].replace('T',' ')} Israel   /   preliminary"
main=curves[curves.K==20];rr=reason[reason.K==20]
guide=[
('Panel',subtitle),('Ordering',snap['publication_order']+'. Completion order can bias this sample. No model selection.'),
('Populations','All available methods use the common panel except Mol2Mol. Only Mol2Mol uses the published-corpus mask (either direction across direct, episode and paper).'),
('Comparisons','Paired differences use only shared, nonmissing queries, including clean pairs against Mol2Mol. 10,000 publication bootstrap draws, seed 20261227, nominal 95% intervals. Multiple exploratory contrasts.'),
('Definitions','M0-Y = frozen ChemDFM direct. M0-HSY = frozen reasoning. K prefixes of one run. Failed, duplicate and invalid slots consume budget. Pending means no result.'),
('Recovery','Exact = direct product. Episode and paper include broader published products. Counts are queries with a hit. Recall is the mean recovered reference fraction. Molecules are globally distinct. Verified series IDs unavailable.'),
('Chemistry','Means across nonmissing queries with n. Slot counts and % use all attempts. Native OK is backend status, not strict formatting. Raw parseability and suite validity differ. Target and matched edits sum query-level single-cut sets.'),
('Reasoning','Counts sum within queries. Plan draws differ from unique text. M5 reuses five hypotheses for ten strategies. Operation and generic flags are lexical. Within / between are mean query-level product similarities.'),
('Verification','Local positives support a specific edit only. Undecidable is abstention. Checker detail uses accepted molecules, while the official reasoning summary uses canonicalizable outputs. Neither proves mechanism.'),
('Alignment','H_lit and S_lit average maximum lexical Jaccard against the query’s annotated episodes. HS_lexical compares fields. Lexical overlap cannot verify semantic alignment, causality or efficacy.'),
('Specificity','Within Jaccard measures repetition. Same / cross compare publication overlap. Failed control_ok limits interpretation. Chemistry delta is exploratory. No external judging.'),
('Utility','Exact and Local count groups with any positive. Rate is exact per group. Repeated products are nested. Edit description does not establish execution.'),
('Provenance','Frozen test manifest SHA256 '+sha(R/'SARsmith-12K-v1/test_manifest.csv')),('Protocol',sha(F/'protocol.json')),('Panel SHA256',sha(dest/'common100.json')),('Mask SHA256',sha(R/'SARsmith-12K-v1/sealed_clean_ids.txt'))]
tables={'Meeting':main,'Read me':pd.DataFrame(guide,columns=['Topic','Notes']),'All prefixes':curves,'Chemical quality':pd.DataFrame(chem),'Reasoning':reason,'Specificity':pd.read_csv(dest/'specificity.csv'),'Execution':pd.DataFrame(checks,columns=['Method','K','Checker','Verdict','Slots','Fraction','Exact','Exact rate']),'Plan utility':utility,'Paired 95 CI':stats,'Direct strata':pd.DataFrame(strata).groupby(['Method','K','stratum','scaffold']).hit.agg(['size','sum','mean']).reset_index(),'Output status':pd.DataFrame(status,columns=['Method','K','Status','Slots']).groupby(['Method','K','Status']).sum().reset_index(),'Panel':pd.DataFrame([[j,q,refs[q]['paper'],q in clean,*[len(refs[q][l]) for l in 'DEP']] for j,q in enumerate(panel,1)],columns=['Order','Query','Publication','Mol2Mol eligible','Direct','Episode','Paper']),'Query data':df,'Reasoning slots':c.drop(columns=['claims']),'Sources':pd.DataFrame(prov)}
initial=json.loads((dest/'initial.json').read_text())
tables['First snapshot']=df[df['query'].isin(initial)].groupby(['model','K']).agg(queries=('query','size'),papers=('paper','nunique'),exact=('hit_D','sum'),episode=('hit_E','sum'),paper_hits=('hit_P','sum'),valid=('valid','mean')).reset_index()
with pd.ExcelWriter(dest/'Preliminary.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as wr:
 book=wr.book
 fmt=lambda **opts:book.add_format(dict(font_name='Calibri',**opts))
 title=fmt(bg_color='#12304B',font_color='white',bold=True,font_size=15,valign='vcenter')
 heads=fmt(bg_color='#00786F',font_color='white',bold=True,valign='vcenter')
 for name,t in tables.items():
  t.to_excel(wr,sheet_name=name,index=False,startrow=4,header=False);s=wr.sheets[name];s.hide_gridlines(2);s.freeze_panes(4,1);s.set_zoom(85);s.set_row(0,32);s.set_row(3,24)
  end=len(t.columns)-1;s.merge_range(0,0,0,min(end,9),'SARsmith    /    '+name.upper()+'     •     PRELIMINARY',title)
  s.merge_range(1,0,1,min(end,9),subtitle);s.write_row(3,0,list(t.columns),heads);s.autofilter(3,0,len(t)+3,end)
  s.set_landscape();s.fit_to_pages(1,0);s.repeat_rows(0,3)
  for j,col in enumerate(t):
   w=max(13,len(col)+4,min(40,t.iloc[:,j].astype(str).str.len().max()+2))
   typ='0.00%' if '%' in col or 'recall' in col else '0.0000' if t.iloc[:,j].dtype.kind=='f' and col not in ['Exact','Episode','Paper'] else 'General'
   s.set_column(j,j,w,fmt(num_format=typ))
  s.conditional_format(4,0,len(t)+3,end,{'type':'formula','criteria':'=MOD(ROW(),2)=0','format':fmt(bg_color='#EAF4F4')})
  if name=='Read me':
   s.set_column(1,1,108,fmt(text_wrap=True,valign='vcenter'));s.set_column(0,0,23)
   for i in range(4,len(t)+4):s.set_row(i,48)
pdf=Canvas(str(dest/'Meeting.pdf'),pagesize=(960,540))
def label(x,y,t,size=14,color='#12304B',bold=False):
 pdf.setFillColor(HexColor(color));pdf.setFont('Helvetica-Bold' if bold else 'Helvetica',size);pdf.drawString(x,y,str(t))
def page(n,title,cols,rows,notes):
 label(36,502,'SARsmith    /    PRELIMINARY                                     '+subtitle,13,'#10776C',True)
 label(36,451,title,29,bold=True);step=min(46,317/(len(rows)+1))
 for i,row in enumerate([cols]+rows):
  y=414-i*step
  pdf.setFillColor(HexColor('#10354D' if not i else '#FCEFD8' if 'Mol2Mol' in str(row[0]) else '#E5F4F0' if i%2 else '#F5F8FA'));pdf.rect(35,y-step+5,890,step,fill=1,stroke=0)
  for j,v in enumerate(row):label(43+(165+(j-1)*720/(len(cols)-1) if j else 0),y-step*.64,v,13 if not i else 14,'#FFFFFF' if not i else '#12304B',j==0)
 for i,t in enumerate(notes):label(36,72-i*20,t,13)
 label(900,24,f'0{n}',11);pdf.showPage()
names={'M0-Y':'Frozen direct','M0-HSY':'Frozen reasoning','frequent':'Frequent rules','random':'Random rules'}
page(1,'Literature recovery at 20 product slots',['Method','Queries','Exact','Episode','Paper','Validity','Unique NP'],[[names.get(r.Method,r.Method)]+([int(r.Queries),int(r.Exact),int(r.Episode),int(r.Paper),f"{r['Valid %']:.2%}",f"{r['Unique nonparent']:.2f}"] if r.Queries else ['Pending']) for _,r in main.iterrows()],['Recovery counts queries. Validity uses all slots. Unique NP is mean unique valid non-parent yield per query.','Mol2Mol uses a smaller exposure-clean panel. Compare only on paired queries on page 3.','This completion-ordered subset may differ from the full 520 queries.'])
page(2,'How recovery changes with the product budget',['Exact hits','Queries','K = 1','K = 2','K = 5','K = 10','K = 20'],[[names.get(m,m),g.Queries.iloc[0],*g.Exact.astype(int)] for m,g in curves[curves.Queries>0].groupby('Method',sort=False)],['Each column uses the same ordered stream. No resampling of failures.','M3 and M5 cover ten plan draws before the second product per plan.'])
rows=[]
for _,r in stats[(stats.A.isin(['M3','M5']))&(stats.Metric=='hit_D')&(stats.K==20)].iterrows():
 rows.append([r.A+' vs '+names.get(r.B,r.B),r.Queries,r.Papers,*[f'{100*r[t]:+.1f}' for t in ['A minus B','Low','High']]])
for i in range(0,len(rows),11):page(3+i//11,'Paired exact recovery at K = 20',['Contrast','Queries','Papers','Delta (pp)','95% low','95% high'],rows[i:i+11],['Percentage points, first method minus second. Each pair shares the same queries.','10,000 publication-clustered bootstrap draws. Nominal intervals across exploratory comparisons.','Intervals spanning zero leave the direction unresolved.'])
page(3+(len(rows)+10)//11,'Reasoning draws and molecular execution',['Method','H draws','Plans','Unique','Edit verb','Generic','Local +','Abstain'],[[a.Method,*[int(a[v]) for v in 'hypothesis_draws plan_draws unique_plans strategy_operations generic verified_local undecidable'.split()]] for _,a in rr[rr.Method.isin(['M3','M5'])].iterrows()],['Unique plans, operation verbs and generic strategy flags use plan units within each query.','Local positives and checker abstentions use product slots. An abstention is unresolved.','Local evidence supports only the checked feature. Plan quality and biological activity remain unverified.'])
pdf.save()
