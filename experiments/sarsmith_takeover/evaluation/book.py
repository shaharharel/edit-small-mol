from register import *
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
w=Workbook();w.remove(w.active)
def sheet(name,rows,widths=()):
 s=w.create_sheet(name);s.freeze_panes='B2';s.sheet_view.showGridLines=False
 s.sheet_properties.pageSetUpPr.fitToPage=True
 s.sheet_properties.tabColor='148578' if len(w.sheetnames)<10 else '396784'
 for i,row in enumerate(rows,1):
  s.append([ILLEGAL_CHARACTERS_RE.sub('',x)[:32000] if isinstance(x,str) else x for x in row])
  for cell in (s._cells[(i,j)] for j in range(1,len(row)+1)):
   if cell.data_type=="f":cell.data_type="s"
  if i==1 or name=='Guide':
   for c in s[i]:
    c.font=Font(name='Calibri',bold=i==1 or c.column==1,color='FFFFFF' if i==1 else '123952')
    c.fill=PatternFill('solid',fgColor='123952' if i==1 else ('E2F3F0' if i%2 else 'F1F6FA'))
    c.alignment=Alignment(wrap_text=True,vertical='center')
   s.row_dimensions[i].height=38
 for j,c in enumerate(s[1],1):s.column_dimensions[get_column_letter(j)].width=widths[j-1] if j<=len(widths) else max(14,min(36,len(str(c.value))+5))
 s.auto_filter.ref=s.dimensions
def records(name,rows,widths=()):
 keys=list(dict.fromkeys(k for row in rows for k in row))
 sheet(name,[keys]+[[r.get(k) for k in keys] for r in rows],widths)
def load(p):return json.loads(p.read_text())
def flat(x,p=''):
 if isinstance(x,dict):
  for k,v in x.items():
   if re.search(r'(^|_)(test|sealed|review_sample|per_query|examples|predictions|attempt_rows|query_ids|rows|samples|per_attempt|raw_text)($|_)',k,re.I) or re.fullmatch('[a-f0-9]{16,}',k):continue
   yield from flat(v,p+'/'+k)
 elif isinstance(x,list):
  if len(x)<=80:
   for i,v in enumerate(x):yield from flat(v,p+'/'+str(i))
 elif isinstance(x,(float,int,bool)) or x is None or (isinstance(x,str) and len(x)<100 and re.match('UNAVAILABLE|UNOBTAINABLE|NOT_|MISSING|PARTIAL',x)):
  yield [p,x if x is not None else 'NA']
guide=[['SARsmith  /  Development evaluation',datetime.datetime.now().strftime('%d %b %Y  •  %H:%M Israel time')],
['Scope','E1Dev and E2Dev have different targets. Compare within a panel, attempt budget and extraction policy. No test predictions or test scores.'],
['Generation','D, E and P count queries recovered against direct, episode and paper targets. P includes a wider corpus. Series labels are unavailable. Read MaxTan with its parent null.'],
['Coverage','M2 has 8 of 12 E2Dev shards. Compare on shared_256 only. No imputation. Blank cells indicate unavailable or inapplicable measurements. Validity uses the entire generated budget.'],
['Frozen controls','M0-Y and M0-HSY each have 381 × 50 attempts. Permissive HSY supersedes the 66-query historical extraction that repeated contract outputs. The two policies reuse the same attempts.'],
['Sensitivity','ref_filtered_360 retains the original references on the 360 queries. unexposed_360 excludes exposed references too. Paper recovery is omitted for that modified target.'],
['Reasoning','Use frozen100 for the historical reasoning panel and M2shared for paired comparisons. All includes partial M2. Consistency and structural decisions condition on parseability.'],
['Population','The 1,124 complete validation rows and E2Dev overlap on 1,097 row IDs. E2Dev drops 27 duplicate rows and adds 282 under different eligibility rules. 111 papers overlap.'],
['Monitor','Monitor is the aggregate loss. Compare field losses separately. M1 0.451832 and M3-M 0.423964 are product losses at aggregate selection. This comparison alone cannot establish a causal effect.'],
['Archive','Historical values and source metrics retain their original limitations. Prefer reconstructed scores for updated arms. Archive text is the f332c9345a2f snapshot.'],
['Evidence','Registry lists runs and shards. Inventory lists paths. Transfers compares BIU to Mac. Slurm is an accounting snapshot. Live optimizer status is timestamped separately.']]
sheet('Guide',guide,[35,110])
gen=[];diag=[];sources=[];old=[]
for p in sorted(M.glob('all_*.json')):
 d=load(p)
 if 'population_name' not in d:continue
 pop=d['population_name'];dep=p.with_name(p.stem+'_dep.json')
 hits=load(dep)['arms'] if dep.exists() else {}
 for arm,r in d['arms'].items():
  for k,x in r['k'].items():
   if not isinstance(x,dict) or int(k)>r['generated_budget']:continue
   h=hits.get(arm,{}).get('k',{}).get(k) or {}
   gen.append(dict(panel=pop,arm=arm,K=int(k),queries=r['n_scored'],budget=r['generated_budget'],**{key:h.get(key) for key in ('D','E','P','P_only_beyond_D_E')},**{'budget_'+a:b for a,b in r.get('validity',{}).items()},**x))
for p in sorted(M.glob('*.json')):
 if not re.search('^(all_|M2shared_|frozen100_|reasoning_100_X)',p.name):continue
 sources.append([p.name,sha(p),str(p)])
 if re.search('consistency|specificity|structural|_X',p.name):
  diag.extend([[p.stem,*r] for r in flat(load(p))])
if gen:
 records('E2Dev',[r for r in gen if r['panel']=='full_381'],[22,24])
 records('Paired and sensitivity',[r for r in gen if r['panel']!='full_381'],[24,24])
sheet('Reasoning and overlap',[['Reconstruction','Metric path','Value']]+diag,[43,100,24])
e1=[]
for arm,r in load(B/'E1_CONSOLIDATED.json')['arms'].items():
 e1.append({'Arm':arm,**{'Hit '+k:v for k,v in r.get('hit',{}).items()},**{k:v for k,v in r.items() if not isinstance(v,(dict,list))}})
records('E1Dev',e1,[46])
sheet('Campaign',[[v.strip() for v in x.strip('|').split('|')] for x in (D.parent/'RESULTS.md').read_text().splitlines() if x.startswith('|') and '---' not in x],[36,24,15,15,25,42,32])
for name,widths in [('waterfall',[76]),('registry',[14,42,82,17,16,70,25,48]),('slurm',[18,28,24,12,14,24,24,20,20,50,55]),('transfers',[75,70,95]),('inventory',[15,16,110])]:
 with (R/(name+'.csv')).open() as f:
  rows=list(csv.reader(f))
  if name=='waterfall':
   for row in rows[1:]:
    for i in range(2,len(row)):
     if row[i].isdigit():row[i]=int(row[i])
  sheet(name.capitalize(),rows,widths)
for p in sorted([*B.glob('[A-Z]*.json'),*Path('data/e2dev_reasoning_panel').glob('*.json')]):
 if re.search('PACKET|RESERVATION_IDS|QUERY_ID_MAP|VOCABULARY|JUDGE_PILOT|REPRESENTATIVE_EXAMPLES',p.name):continue
 sources.append([p.name,sha(p),str(p)])
 old.extend([[p.stem,*r] for r in flat(load(p))])
sheet('Historical metrics',[['Source','Metric path','Value']]+old,[52,100,24])
sheet('Sources',[['File','SHA256','Location']]+sources,[58,70,110])
sheet('Archive',[['Line','Original workbook']]+[[i,x] for i,x in enumerate((B/'COMPREHENSIVE_WORKBOOK.txt').read_text().splitlines(),1)],[12,165])
tmp=R/'building.xlsx';w.save(tmp)
check=load_workbook(tmp,read_only=True);print([(s.title,s.max_row) for s in check]);check.close()
complete=len(set(r['panel'] for r in gen))==7 and len(list(M.glob('all_*_dep.json')))==6
tmp.replace(R/('SARsmith.xlsx' if complete else 'SARsmith_progress.xlsx'))
