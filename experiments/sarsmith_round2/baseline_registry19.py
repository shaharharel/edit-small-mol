"""Refresh the validation baseline inventory from local evidence, without dispatch."""
from pathlib import Path
import pandas as pd,json
from datetime import datetime
base=Path.home()/'Documents/SARsmith'
v=base/'round2/wave1/baselines-validation'
x=v.parent/'expansion17'
b=base/'final/baseline2'
def count(m):return len(list((v/m).glob('*.json')))
def mirror(f):return (x/'gcp-v7-stage'/f).read_text().splitlines()[-1]
mask=json.load(open(v/'exposure_totals.json'))
data=[
('Random rules','Implemented',f'{count("random")}/308','CPU scores','Complete generation','0'),
('Frequent rules','Implemented',f'{count("frequent")}/308','CPU scores','Complete generation','0'),
('Mol2Mol','Local weights, CPU',f'{count("Mol2Mol")}/{mask["clean"]} clean','CPU generation then scoring','Running','0'),
('Frozen direct F1','A100-A',mirror('mirror.log'),'Monitor length policy','Panel passed','Running'),
('Frozen reasoning F4','A100-B',mirror('mirror4.log'),'Low strict format compliance','Panel passed with warning','Running'),
('Frozen reasoning F5','Hierarchical pilot','1/80 hypotheses clipped','Failed paths, long inputs','Blocked','Unknown'),
('DrugAssist','Factorial replay','16 queries x 8 conditions x 2','Finalize native prompt, single BOS, termination, parity','Pending','5.9 extrapolated from 101 pilot'),
('Qwen3-8B','Real-weight pilots','16 short + 27 long x 2','Long pilot 23/54 capped','Blocked','13.8 short / 91 long extrapolations'),
('MolOptAgent-7B','Single-turn adapter','Prior staging','Verify complete weights and native replay','Pending','Unknown'),
('MolAct','Upstream source','Examples','Verify tool access, feedback, stopping','Pending','Unknown'),
('PROBE','Adapter','Simulated backend evidence','Real local backend and tool parity','Pending','Unknown'),
('Delete','Adapter','Structural inventory','Verified pocket, mesh and upstream replay','Blocked','Unknown'),
('Diffleop','Adapter','Structural inventory','Verified pocket, anchors and upstream replay','Blocked','Unknown')]
for i,m in enumerate(("random","frequent","Mol2Mol")):
 if (v/(m+".csv")).is_file() and (v/(m+"-paired.csv")).is_file():
  data[i]=(*data[i][:3],"Consolidated scoring","CPU scores available","0")
ft=v.parent/"mol2mol-ft"
if (ft/"frozen/datasets.json").is_file():
 summary=json.loads((ft/"frozen/datasets.json").read_text())["summary"]
 for arm in ("12K","Extended"):
  name="Mol2Mol-FT-"+arm
  s=summary[arm]
  data.append((name,"REINVENT4 MMP",f"{s['pairs']} pairs, {count(name)}/256 clean","A100 QA, training and validation","CPU smoke passed" if (ft/("cpu2-"+arm)/"done.json").exists() else "Pending","Awaiting GPU timing"))
reg=pd.DataFrame(data,columns=['Method','Implementation','Evidence','Remaining work','Qualification','Production GPU-hours'])
reg['BIU new submission']='None'
reg['Snapshot']=datetime.now().isoformat(timespec='seconds')
reg.to_csv(v/'BaselineRegistry.csv',index=False)
with pd.ExcelWriter(v/'BaselineRegistry.xlsx',engine='xlsxwriter') as out:
 def sheet(name,t):
  t.to_excel(out,index=False,sheet_name=name)
  ws=out.sheets[name];ws.freeze_panes(1,1)
  ws.add_table(0,0,len(t),len(t.columns)-1,{'columns':[{'header':c} for c in t.columns],'style':'Table Style Medium 2'})
  for i,c in enumerate(t):ws.set_column(i,i,min(64,max(13,len(c)+2,t[c].astype(str).str.len().max()+2)))
 sheet('Readiness',reg)
 if (ft/"overlap.csv").exists():
  overlap=pd.read_csv(ft/"overlap.csv")
  sheet("FT overlap",overlap.groupby(["arm","clean","scope"]).agg(queries=("query","size"),forward=("forward","sum"),reverse=("reverse","sum")).reset_index())
 for m in ['frequent','random','Mol2Mol']:
  for suf in ['','-paired']:
   path=v/(m+suf+'.csv')
   if path.exists() and path.stat().st_size>5:sheet(m+suf,pd.read_csv(path))
 q=pd.read_csv(b/'query_review.csv')
 sheet('Target review',q[q.split=='validation'].groupby(['tier_new','released']).size().reset_index(name='queries'))
 sheet('Exposure',pd.DataFrame([dict(panel=308,clean=mask['clean'],corpus_rows=mask['published_rows'],mask_sha256=mask['mask_sha256'])]))
