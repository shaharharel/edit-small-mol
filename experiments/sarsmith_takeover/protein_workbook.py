from pathlib import Path
import pandas as pd,json,zipfile
b=Path.home()/'Documents/SARsmith/final/baseline2'
q=pd.read_csv(b/'query_review.csv',keep_default_na=False)
r=pd.read_csv(b/'retrospective_pairs.csv',keep_default_na=False)
p=pd.read_parquet(b/'pairs12.parquet')
a=pd.read_parquet(b/'activities12.parquet')
pr=json.load(open(b/'proteins12.json'))
v=pd.read_parquet(b/'variants12.parquet')
cols=['target','target_name','target_type','organism','assay','assay_type','confidence_score','assay_organism','mutation','variant_id','assay_desc','relationship_type','cell_name']
t=a[cols].drop_duplicates()
t['context_screen']='other / unresolved'
for m,n in [('P','property'),('F','functional'),('B','binding'),('T','toxicity'),('A','ADME')]:t.loc[t.assay_type==m,'context_screen']=n
t.loc[t.target_type.isin(['CELL-LINE','ORGANISM','TISSUE']),'context_screen']='phenotypic / contextual'
t['site_or_construct_mentions']=t.assay_desc.str.contains('cofactor|allosteric|domain|residue|fragment|construct|mutant|binding site|isoform',case=False,na=False)
t['review_role']='unresolved'
t.loc[t.assay_desc.str.contains('counter.?screen|off.?target',case=False,na=False),'review_role']='possible counter-screen'
t.loc[t.context_screen.isin(['ADME','toxicity','phenotypic / contextual']),'review_role']='secondary or contextual unless objective supports'
screen=q.merge(r.groupby('query').agg(pairs=('pair_uid','size'),corroborated_rows=('corroboration','sum'),shared_rows=('shared_assays',lambda x:(x!='').sum()),numeric_rows=('matched_targets',lambda x:(x!='').sum())),on='query')
screen['review_tier']='unresolved'
screen.loc[screen.candidate!='','review_tier']='objective + direct assay'
screen.loc[screen.corroborated_rows>0,'review_tier']='retrospective support on some or all pairs'
screen['accessions']=screen.candidate.map(lambda k:'|'.join(str(r['accession']) for r in pr.get(k,[])))
screen['organism']=screen.candidate.map(lambda k:'|'.join(str(r['target_organism']) for r in pr.get(k,[])))
screen=screen.merge(p[['prompt_group_M2','doi','paper_id']].drop_duplicates().rename(columns={'prompt_group_M2':'query'}),validate='1:1')
stats=[]
for k,g in list(screen.groupby('split'))+[('all',screen)]:
 stats.append(dict(split=k,queries=len(g),original=g.previous.isin(['sole_paper_target','sole_measured_target']).sum(),same_assay=(g.shared_rows>0).sum(),paired_numeric=(g.numeric_rows>0).sum(),objective_candidates=(g.candidate!='').sum(),supported_any=(g.corroborated_rows>0).sum(),supported_all=(g.corroborated_rows==g.pairs).sum(),released=g.released.sum()))
print(pd.DataFrame(stats).to_string(index=False))
notes=['Preliminary ChEMBL 36 evidence audit. No structure release. Counts are queries unless marked rows.',
'Original assigns sole-paper or sole-measured single proteins. Neither is sufficient.',
'Candidate needs a unique objective alias in the parent assay context plus direct confidence 9 single protein binding or functional evidence, a sequence and no recorded variant for the qualifying assay. Risk flags defer decisions.',
'Alias and context screens are triage. Verify organism, construct, mutant status, binding site, cofactors, counter-screens and molecular pose against the paper before use.',
'Retrospective only. Shared means both compounds in the same assay in this paper. Numeric means same recognized endpoint, equality, positive concentration values normalized to nM within a factor of 1.05 on both sides. No ranking by product.',
'Support on any row does not certify an entire query. No product measurement, outcome or reference identifier is an inference input.',
'Original three attribution Parquets unavailable. Rebuilt using the original ChEMBL extraction and measurement utilities and recovered episode tables. All identifiers use exact stereochemical molecule keys.']
tables={'Coverage':pd.DataFrame(stats),'Definitions':pd.DataFrame({'Scope and limitations':notes}),'Test multi':screen[(screen.split=='test')&(screen.previous=='measured_in_paper_multi')],'Query review':screen,'Retrospective pairs':r,'Measurement links':pd.read_csv(b/'retrospective_links.csv'),'Assays':t,'Components':pd.DataFrame([c for components in pr.values() for c in components]).drop(columns='sequence'),'Variants':v.drop(columns='sequence')}
with pd.ExcelWriter(b/'Protein-review.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as w:
 for title,f in tables.items():
  f.to_excel(w,sheet_name=title,index=False)
  s=w.sheets[title];s.freeze_panes(1,1);s.set_column(0,len(f.columns)-1,23);s.set_row(0,32)
  s.add_table(0,0,len(f),len(f.columns)-1,{'columns':[{'header':k} for k in f.columns],'style':'Table Style Medium 2'})
  if title=='Definitions':s.set_column(0,0,120,w.book.add_format({'text_wrap':True}));s.set_default_row(55)
with zipfile.ZipFile(b/'Protein-evidence.zip','w',8) as z:
 for n in 'Protein-review.xlsx pairs12.parquet activities12.parquet proteins12.json aliases12.parquet variants12.parquet query_review.csv retrospective_pairs.csv retrospective_links.csv'.split():z.write(b/n,n)
 for n in ['chembl12_facts.py','chembl12_review.py','protein_workbook.py']:z.write(Path(__file__).with_name(n),n)
