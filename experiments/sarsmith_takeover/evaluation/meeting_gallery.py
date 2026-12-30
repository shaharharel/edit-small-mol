from meeting_cases import *
from exposure12k import canon
from rdkit.Chem import rdFMCS,rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from html import escape
from collections import Counter
def esc(x):return escape(str(x))
cs={a['id']:a for a in map(json.loads,(dest/'cases.jsonl').open())}
picks=[(cs[x],note) for x,note in (line.split(' ',1) for line in Path(__file__).with_name('meeting_picks.txt').read_text().splitlines())]
meta=metadata();papers={a['paper'] for a,_ in picks}
pairs=defaultdict(list);direct=defaultdict(set);episodes=defaultdict(set)
for r in csv.DictReader((R/'SARsmith-12K-v1/test_manifest.csv').open()):
 direct[r['prompt_group_M2']].add(r['pair_uid']);episodes[r['prompt_group_M2']].add(r['episode_uid'])
bad=set(sum(json.loads(Path('data/covf_v93_panels/QUARANTINE.json').read_text())['quarantined_pair_uids'].values(),[]))
for path in sorted(Path('data/v93_recovered_episodes').glob('*pairs.parquet')):
 df=pd.read_parquet(path,columns='paper_id pair_uid episode_uid product_smiles after_label structures_resolved null_edit'.split(),filters=[('paper_id','in',list(papers))])
 for r in df.itertuples():
  if str(r.structures_resolved)=='1' and str(r.null_edit)=='0' and r.pair_uid not in bad and isinstance(r.product_smiles,str):pairs[r.paper_id,canon(r.product_smiles)].append(r)
def mapmol(x,y):
 m=rdFMCS.FindMCS([x,y],timeout=2,ringMatchesRingOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 s=Chem.MolFromSmarts(m.smartsString)
 a=x.GetSubstructMatch(s);b=y.GetSubstructMatch(s);mapping=dict(zip(a,b))
 rdDepictor.GenerateDepictionMatching2DStructure(y,x,list(mapping.items()))
 def changes(z,w,t):
  atoms=set(range(z.GetNumAtoms()))-set(t);bonds=[]
  for bond in z.GetBonds():
   i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
   other=w.GetBondBetweenAtoms(t[i],t[j]) if i in t and j in t else None
   if not other or other.GetBondType()!=bond.GetBondType() or other.GetStereo()!=bond.GetStereo():
    bonds.append(bond.GetIdx());atoms.update([i,j])
  for i,j in t.items():
   u,v=z.GetAtomWithIdx(i),w.GetAtomWithIdx(j)
   def key(l):return (l.GetFormalCharge(),l.GetTotalNumHs(),l.GetProp('_CIPCode') if l.HasProp('_CIPCode') else '')
   if key(u)!=key(v):atoms.add(i)
  return sorted(atoms),bonds
 return changes(x,y,mapping),changes(y,x,{j:i for i,j in mapping.items()})
def draw(m,d,color,title,smiles):
 a,b=d;dr=rdMolDraw2D.MolDraw2DSVG(520,340);opt=dr.drawOptions();opt.padding=.065;opt.addStereoAnnotation=True
 dr.DrawMolecule(m,highlightAtoms=a,highlightBonds=b,highlightAtomColors={i:color for i in a},highlightBondColors={i:color for i in b});dr.FinishDrawing()
 svg=dr.GetDrawingText();svg=svg[svg.index('<svg'):]
 return f'<div><b>{title}</b>{svg}<code>{esc(smiles)}</code></div>'
head="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>SARsmith · 50 design cases</title>
<style>*{box-sizing:border-box}body{background:#eff3f5;color:#142f45;font:16px/1.45 -apple-system,BlinkMacSystemFont,Arial;margin:auto;max-width:1500px;padding:2vw}header,article{background:white;margin-bottom:25px;padding:2.2vw;border-radius:18px}header{background:#102f45;color:white}h1,h2,p{margin:.45em 0}h1{font-size:38px;letter-spacing:-1px}nav{position:sticky;top:0;background:#eff3f5;padding:12px 0;z-index:1}input,select{padding:10px;border-radius:6px;border:1px solid #bcd2d7;font-size:16px}input{width:45%}a,b{color:#08766d}a{text-decoration:none}.pill{background:#e4f4ef;color:#096c62;padding:6px 10px;border-radius:6px;font-weight:600}section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0}svg{display:block;width:100%;height:auto}code,details{font-size:12px;overflow-wrap:anywhere}code{display:block;color:#556775}.plan{grid-template-columns:1fr 1fr}.plan div{background:#f2f6f8;padding:15px;white-space:pre-wrap}aside{border-left:4px solid #028776;padding:8px 14px;background:#ebf7f4;margin:14px 0}summary{cursor:pointer}article{scroll-margin-top:80px}small{color:#547081}header a{color:#8bede1} @media screen and (max-width:760px){section,.plan{display:block}section div{margin:10px}}@page{size:A4 landscape;margin:8mm}@media print{header,nav,details{display:none}body{padding:0;font-size:15px;background:white}article{break-after:page;padding:0;margin:0}code{font-size:9px}section{margin:6px 0}.plan div{padding:6px}svg{max-height:235px}}</style>
<header> SARsmith &nbsp; / &nbsp; PRELIMINARY &nbsp; • &nbsp; MEDICINAL CHEMISTRY<h1>50 design cases from 30 publications</h1>
<p>22 M3 · 28 M5 &nbsp; | &nbsp; 16 exact · 3 additional episode · 9 additional paper recoveries · 22 design proposals</p>
<p>Selected for illustration from the available official runs, independent of the quantitative panel. Counts in this gallery cannot estimate success rates. Generated claims and predicted activities are unverified. <a href="#11">Cases 11–20</a> retain electrophilic motifs from two covalent-inhibitor series. Covalent binding of generated compounds has not been demonstrated.</p>
<p>Coral shows the parent edit site, mint the generated change, blue the published change relative to the parent. Shared substructures guide orientation. Symmetry can alter atom mapping. Stereochemical labels include CIP changes. Unmatched designs show the nearest direct reference by suite Tanimoto.</p></header>
<nav><select id="group"><option value="">All examples</option><option>M3</option><option>M5</option><option>Covalent</option><option>Exact</option><option>Episode only</option><option>Paper only</option><option>Unmatched</option><option>Both models</option></select> <input id="find" placeholder="Find a DOI, objective, structure or phrase"> <span id="count">50 cases</span></nav>"""
cards=[];records=[]
for i,(a,note) in enumerate(picks,1):
 q=a['query'];r=refs[q];x,y=a['x'],a['y'];paper=a['paper'];doi=meta[paper]['doi']
 assert doi and x!=y and y and not a['token_limit']
 hit=a['hit'];label={'D':'Exact','E':'Episode only','P':'Paper only','–':'Unmatched'}[hit]
 z=y if hit!='–' else max(sorted(r['D']),key=lambda v:o.strat.tan(y,v) or 0)
 pair=next(v for v in pairs[paper,z] if (v.pair_uid in direct[q] if hit in ['D','–'] else v.episode_uid in episodes[q] if hit=='E' else True))
 mx,my,mz=map(Chem.MolFromSmiles,(x,y,z));rdDepictor.Compute2DCoords(mx);ax,ay=mapmol(mx,my);_,az=mapmol(mx,mz)
 pics=draw(mx,ax,(1,.76,.66),'Parent',x)+draw(my,ay,(.52,.92,.76),'Generated · '+a['model'],y)+draw(mz,az,(.63,.81,1),'Published · '+esc(pair.after_label),z)
 file=Path(a['source']);raw=json.loads(file.read_text())['attempts'][a['slot']-1]
 cross=[j for j,(b,_) in enumerate(picks,1) if b['query']==q and b['model']!=a['model']]
 links=' '.join(f'<a href="#{j}" onclick="resetAll()">#{j:02}</a>' for j in cross)
 tag='Covalent series · '+('aldehyde' if paper=='doc_91760' else 'vinyl sulfone') if 11<=i<=20 else ''
 record=dict(**a,number=i,objective=qmap[q]['goal_text'],reference=z,reference_pair=pair.pair_uid,reference_episode=pair.episode_uid,reference_label=pair.after_label,doi=doi,source_sha256=sha(file),checkpoint=raw['checkpoint'],raw_product=raw['product_smiles_raw'],comment=note,category=label,series=tag)
 records.append(record)
 cards.append(f"""<article id="{i}" data-tags="{a['model']} {label} {tag} {'Both models' if cross else ''}"><span class=pill>#{i:02} &nbsp; {a['model']} &nbsp; / &nbsp; {label}</span> &nbsp; {tag} &nbsp; <a href="https://doi.org/{esc(doi)}">{esc(doi)}</a>
 <h2>{esc(record['objective'])}</h2><small>Plan {a['plan']} · Product slot {a['slot']} · {esc(paper)}</small> {(' &nbsp; Same objective in the other model '+links) if cross else ''}
 <section>{pics}</section><section class=plan><div><b>Generated hypothesis</b><br>{esc(a['h'])}</div><div><b>Generated strategy</b><br>{esc(a['s'])}</div></section>
 <aside><b>Discussion</b> &nbsp;{esc(note)}</aside><details><summary>Source, seeds, raw product and checker evidence</summary><code>{esc(json.dumps(record,ensure_ascii=False,default=str))}</code></details></article>""")
 print(i,a['id'],pair.after_label,flush=True)
tail="""<script>const g=document.querySelector('#group'),f=document.querySelector('#find');function filter(){let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!(a.dataset.tags.includes(g.value)&&a.textContent.toLowerCase().includes(f.value.toLowerCase()));if(!a.hidden)n++});document.querySelector('#count').textContent=n+' cases'}function resetAll(){g.value=f.value='';filter()}g.onchange=f.oninput=filter</script></html>"""
assert len(cards)==50
(dest/'Gallery.html').write_text(head+''.join(cards)+tail)
(dest/'Gallery.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,default=str))
