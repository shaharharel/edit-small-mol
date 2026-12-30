from scaffold_qa import *
import numpy as np,ast,datetime
def csvin(n):return pd.read_csv(qa/(n+'.csv'))
sc=csvin('scaffold');pairs=csvin('paired')
main=sc[(sc.definition=='Murcko')&(sc.budget=='slots')]
focus=main[(main.K==20)&(main.population=='Eligible')].copy()
assert all(focus.n==np.where(focus.model=='Mol2Mol',309,360))
cols=['model','n','papers','alt_scaf_hit_count','alt_scaf_hit','alt_scaf_recall','alt_hit_D_count','alt_recall_D','distinct','generated','pooled_precision','valid','unique_nonparent','diversity']
pop=csvin('populations')
ref=csvin('references')
pop=pop.rename(columns={'pairs':'unique reference products within queries','changing_pairs':'distinct changing products within queries'})
for i in pop.index:
 qset=set(qs) if pop.loc[i,'queries']==520 else clean
 dat=ref[ref['query'].isin(qset)]
 mode=i%5
 pop.at[i,'manifest rows']=len(dat)
 pop.at[i,'changing rows']=sum(alt(t.x,t.y,mode) for t in dat.itertuples())
data=pd.read_json(qa/'reviewed.jsonl',lines=True)
execs=data.groupby(['model','global_check','recheck','accepted'],dropna=False).agg(slots=('slot','size'),queries=('query','nunique'),conflicts=('conflict','sum'),supported=('supported_local','sum'),exact=('exact','sum')).reset_index()
conf=csvin('conflicts')
examples=data.groupby(['model','global_check'],sort=True).head(2)
replay=csvin('replay');previous=replay.groupby('model').sum(numeric_only=True).reset_index()
s=csvin('semantic');unit=data.groupby(['model','query','plan']).agg(success=('exact','max'),any_local=('supported_local','max'),conflict=('conflict','max'),changed=('y',lambda arr:any(arr!=''))).reset_index().merge(s,on=['model','query','plan'],validate='1:1')
unit['similarity_band']=pd.cut(unit.paired,[-2,.25,.4,.55,2],labels=['below .25','.25 to .40','.40 to .55','above .55'])
utility=unit.groupby(['model','operation','generic','similarity_band'],observed=True).agg(plans=('query','size'),queries=('query','nunique'),recovery=('success','mean'),changed=('changed','mean'),any_local=('any_local','mean'),conflicts=('conflict','sum')).reset_index()
dates=[]
for p in set(v['paper'] for v in refs.values()):
 f=qa/'dates'/(p+'.json')
 d=json.load(open(f)) if f.exists() else {'paper':p}
 d['year']=min([v[0] for v in d.values() if isinstance(v,list)],default=None)
 dates.append(d)
frozen=csvin('frozen_hits')
iv=pd.DataFrame([['Earlier M3-M',name,value,'Historical validation only'] for name,value in [('correct',.423964),('shuffled',.481988),('empty',.458056)]]+[['Selected M3-M',name,None,'Prepared · pending GPU'] for name in ['correct','shuffled','empty','M3','M5','H_only','S_only','shuffle_H','shuffle_S','independent']],columns=['Generator','Condition','Product loss','Evidence'])
notes=[
('Scope','Scientific QA v1.1. Canonical 520 queries across 190 publications. Mol2Mol appears only on its 428 published-exposure-clean queries. No between-population contrasts. M0-Y denotes frozen ChemDFM direct.'),
('Availability','Full-method tables require 520 complete query files. M1 is in progress. Frozen reasoning is blocked by validation. DrugAssist held. Qwen3-8B and MolOptAgent-7B blocked. Missing results are pending.'),
('Scaffolds','Canonical isomeric RDKit Murcko. Parent-changing D products define eligibility. Counts distinguish 1,967 rows from 1,966 distinct query–product entries. Duplicated pair targets count once for recall.'),
('Reference sets','D is direct, E pooled episode, P pooled publication. Filter each independently to molecules with scaffold different from input. Hit = at least one eligible match. Recall = mean per-query fraction of distinct eligible targets recovered. No inferred series IDs.'),
('Denominators','Full hit includes zero for queries with no eligible target. Empty-target recall is undefined. Eligible includes mixed and exclusively alternative queries. Retained has no alternative D products. Use _n columns.'),
('Extraction','Use official.unpack and accepted canonical non-parent products for recovery. Invalid, duplicate and parent slots consume K. any_scaffold excludes parent copies. Legacy official scaffold on the standard tab includes all accepted outputs.'),
('Exploration','Generated = mean distinct alternative scaffolds. Precision averages recovered/generated within evaluable queries. Pooled precision sums matching and generated scaffold counts before division. Distinct is the global number of unique published alternative cores hit.'),
('Robustness','No stereo strips scaffold stereochemistry. Generic uses MakeScaffoldGeneric. Nonempty excludes empty parent or reference cores. Substantial is exploratory, requiring different generic frameworks and scaffold Tanimoto <0.5, both cores nonempty.'),
('Matched budgets','First K distinct valid non-parent candidates in the original 20 slots. Never replenish. Paired table restricts to queries reaching K in both arms. Coverage reports excluded queries by subtraction. No estimate if zero reach.'),
('Uncertainty','Differences A minus B. Resample publications 10,000 times, seed 20261227, query-weighted percentile 95% intervals. Nominal exploratory intervals, many correlated contrasts. No confirmatory significance claim.'),
('Strata','Bands numbered from 1 with upper-exclusive breaks. Parent canonical SMILES characters 65/129/193, heavy atoms 20/35/50, minimum absolute heavy-atom delta 1/3/6, maximum parent–reference Tanimoto .4/.6/.8. Categories are regex screens. Truncation pair 2=A, 1=B, 3=both.'),
('Cost','Total recorded generation seconds only. Hardware, batching and token definitions differ. No price comparison. Calls include all reasoning calls. No comparable token count for rules or Mol2Mol.'),
('Semantics','Pinned all-MiniLM-L6-v2, masked mean pooling, cosine. Each plan matched to the single episode maximizing mean H and S cosine. Separate H-only statistic uses one H draw. Generic is goal-word flag. Similarity does not establish reasoning quality.'),
('Execution','Global and local checkers answer different questions. Missing or undecidable evidence is separate. Local support is a feature only. Diagnostic 45-second retry follows 5-second timeouts. Conflicts require human review. Rates over all slots are incidence, not conditional accuracy.'),
('Controls','Preliminary first five conflicts use 100 queries and accepted products. Three more canonicalizable outputs fail that acceptance filter. Historical MCS timeout provenance was not retained per slot. Replay counts are sensitivity analyses.'),
('Prompt audit','Inspect raw gzip exports and decoding.json. Local adapters match selection lock including M5-M = M3-M. Prompt identity proves no separate reference field. It cannot exclude revealing user text, training memorization or undocumented weight exposure.'),
('Screening','Objective and annotation flags are review triggers. Literal canonical product and after-label checks cannot exclude synonyms or implicit disclosure. Intervention filtered subset excludes explicit ID, literal target or matching label.'),
('Dates','Crossref DOI metadata. Missing dates remain blank. Publication dates bound possible exposure only. No verified ChemDFM corpus membership.'),
('Review','Blinded pilot and independent review form are separate. Never provide the private key, source or aggregate results to judges. No paid judging performed.'),
('Version',datetime.datetime.now().isoformat(timespec='seconds')+' Israel time. Additional scientific analyses preserve original files.')]
std=pd.read_excel(F/'official.xlsx',sheet_name='Test results')
clean_tab=std[(std.model=='Mol2Mol') & (std.population=='Test-Clean')]
std=std[(std.model!='Mol2Mol') & std.model.isin(sc.model.unique())]
if 'M1' in set(std.model):notes[1]=(notes[1][0],notes[1][1].replace('M1 is in progress.','M1 complete.'))
tables={'Alternative K20':focus[focus.model!='Mol2Mol'][cols],'Read me':pd.DataFrame(notes,columns=['Topic','Interpretation']),'Populations':pop,'Standard generation':std,'Mol2Mol clean only':clean_tab,'Mol2Mol scaffold':main[main.model=='Mol2Mol'],'Paired headline':pairs.query("budget=='slots' and population=='Eligible' and K==20 and metric=='alt_scaf_hit'"),'Coverage':csvin('budget'),'Paired statistics':pairs,'Incremental':csvin('incremental'),'Stratified errors':csvin('error_strata'),'Strata':csvin('strata'),'Costs':csvin('cost'),'Reasoning quality':csvin('reason_quality'),'Execution fidelity':execs,'Pilot conflicts':conf[conf.first5],'Conflict audit':conf,'MCS replay':previous,'Six discrepancies':replay[replay.early!=replay.official],'Reasoning utility':utility,'Reasoning inventory':pd.read_csv(qa/'qa_inventory.tsv',sep='\t'),'Intervention':iv,'Checker examples':examples,'Representative errors':csvin('errors'),'Gallery index':csvin('examples'),'Prompt QA':csvin('prompt_audit'),'Frozen exact audit':frozen,'Frozen reasoning QA':csvin('frozen_validation'),'Objective audit':csvin('objective'),'Annotation audit':csvin('annotation_flags'),'Paper dates':pd.DataFrame(dates),'Pair mapping':ref[['query','paper_id','episode_uid','pair_uid','x','y','alt']]}
if (qa/'specificity.csv').exists():tables['Specificity']=csvin('specificity')
for poplabel in ['Full','Eligible','Exclusive','Retained']:tables['Scaffold '+poplabel]=main[(main.model!='Mol2Mol')&(main.population==poplabel)]
tables['Sensitivity']=sc[sc.definition!='Murcko']
tables['Unique budget']=sc[sc.budget=='unique']
with pd.ExcelWriter(qa/'ScientificQA.tmp.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as wr:
 book=wr.book
 title=book.add_format(dict(bg_color='#112F49',font_color='white',bold=True,font_size=15,valign='vcenter'))
 hdr=book.add_format(dict(bg_color='#06756B',font_color='white',bold=True,text_wrap=True,valign='vcenter'))
 band=book.add_format(dict(bg_color='#EDF7F5'))
 fmts={k:book.add_format(dict(num_format=k)) for k in ['0.0000','General','0.00%']}
 wrap=book.add_format(dict(text_wrap=True,valign='vcenter'))
 for nm,t in tables.items():
  t.to_excel(wr,sheet_name=nm,index=False,header=False,startrow=3);w=wr.sheets[nm];w.set_zoom(85);w.hide_gridlines(2);w.freeze_panes(3,1);w.set_row(0,30);w.set_row(2,36)
  w.merge_range(0,0,0,min(len(t.columns)-1,9),'SARsmith   /   '+nm.upper()+'     •     SCIENTIFIC QA',title)
  w.write_row(2,0,list(t.columns),hdr);w.autofilter(2,0,len(t)+2,len(t.columns)-1);w.set_landscape();w.fit_to_pages(1,0);w.repeat_rows(0,2)
  for j,k in enumerate(t.columns):
   form='0.00%' if k in ['alt_scaf_hit','alt_scaf_recall','alt_hit_D','alt_recall_D','alt_hit_E','alt_recall_E','alt_hit_P','alt_recall_P','valid','pooled_precision','precision','hit_D','hit_E','hit_P'] else '0.0000' if t[k].dtype.kind=='f' else 'General'
   width=min(54,max(15,len(k)+4,t[k].astype(str).str.len().max()+2 if len(t) else 15))
   w.set_column(j,j,width,fmts[form])
  if len(t):w.conditional_format(3,0,len(t)+2,len(t.columns)-1,dict(type='formula',criteria='=MOD(ROW(),2)=0',format=band))
  if nm in ['Read me','Reasoning inventory']:
   w.set_column(1,len(t.columns)-1,112 if nm=='Read me' else 46,wrap)
   for j in range(3,len(t)+3):w.set_row(j,65)
(qa/'ScientificQA.tmp.xlsx').replace(qa/'ScientificQA.xlsx')
