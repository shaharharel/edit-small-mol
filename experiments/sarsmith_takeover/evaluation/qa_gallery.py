from scaffold_qa import *
from rdkit.Chem import rdFMCS,rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from html import escape
from sarsmith_eval.report.alignment import mapmol
import ast
# Use the meeting gallery's RDKit alignment and SVG functions, without executing its legacy report.
for node in ast.parse(Path(__file__).with_name('meeting_gallery.py').read_text()).body:
 if isinstance(node,ast.FunctionDef) and node.name in ('esc','draw'):exec(ast.unparse(node))
 if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='head':head=ast.literal_eval(node.value)
a=pd.read_json(qa/'attempts.jsonl',lines=True)
r=pd.read_csv(qa/'references.csv',dtype=str)
meta=metadata()
hits=a[a.scaffold_match];frozen=set(hits[hits.model=='M0-Y']['query'])
spec='305cf602 30892413 325c4a14 34c7db07 35087019 35a32b13 3645bd10 37200005 3e02b901 35c2e507 36f6d803 532cd802 5813c304 5a2efe16 5bfb2405 5cf28707 5e0eb712 5f537d08 5f778d09 5f042d07'.split()
choices={t.model[-1]+t.query[:5]+f'{t.slot:02}':t for t in hits.itertuples() if t.model in ['M3','M5']}
html=head.split('<header>')[0].replace('50 design cases','Alternative scaffold recoveries')+'''<header>SARsmith / OFFICIAL TEST • CURATED EXAMPLES<h1>20 alternative scaffold recoveries</h1>Frozen direct did not recover any alternative reference scaffold on these queries at K=20. Examples selected for illustration. Common substructures orient each row. Coral, mint and blue highlight differences relative to the parent or the generated edit. Bottom row shows Murcko cores only. Scaffold equality does not establish activity or execution of the stated plan.</header>'''
out=[]
for j,key in enumerate(spec,1):
 t=choices[key];q=t.query
 assert q not in frozen and not t.truncated and scaff(t.x)[0]!=scaff(t.y)[0]
 ref=r[(r['query']==q)&r.y.map(lambda y:scaff(y)[0]==scaff(t.y)[0])].copy()
 assert len(ref)
 row=max(ref.itertuples(),key=lambda z:(z.y==t.y,o.strat.tan(z.y,t.y),z.pair_uid))
 doi=meta[t.paper]['doi'];assert doi
 def panel(x,y,z):
  mx,my,mz=map(Chem.MolFromSmiles,(x,y,z));rdDepictor.Compute2DCoords(mx);ax,ay=mapmol(mx,my);_,az=mapmol(mx,mz)
  return '<section>'+draw(mx,ax,(1,.74,.62),'Parent',x)+draw(my,ay,(.55,.92,.76),'Generated',y)+draw(mz,az,(.68,.82,1),'Reference',z)+'</section>'
 mols=[t.x,t.y,row.y];cores=[scaff(x)[0] for x in mols]
 assert cores[1]==cores[2]
 pair=lambda title,h,s:f'<div><b>{title} hypothesis</b><br>{esc(h)}<br><b>Strategy</b><br>{esc(s)}</div>'
 rec=dict(number=j,model=t.model,query=q,slot=t.slot,plan=int(t.plan)+1,paper=t.paper,doi=doi,episode=row.episode_uid,pair=row.pair_uid,exact=t.exact,generic_change=alt(t.x,t.y,3),source=t.source,sha256=sha(Path(t.source)),x=t.x,y=t.y,reference=row.y)
 out.append(rec)
 html+=f"""<article><span class=pill>#{j:02} · {t.model} · {'Exact product' if t.exact else 'Scaffold match'} · {'Generic framework changes' if rec['generic_change'] else 'Generic framework retained'}</span> <a href="https://doi.org/{esc(doi)}">{esc(doi)}</a><h2>{esc(qmap[q]['goal_text'])}</h2>{panel(*mols)}<section class=plan>{pair('Generated',t.h,t.s)}{pair('Annotated',row.hypothesis_text,row.strategy)}</section><details open><summary>Scaffold comparison · plan {rec['plan']} · slot {t.slot} · {row.pair_uid}</summary>{panel(*cores) if all(cores) else 'Ring-free parent or reference'}<code>{esc(json.dumps(rec))}</code></details></article>"""
(qa/'Scaffolds.html').write_text(html+'</html>')
pd.DataFrame(out).to_csv(qa/'examples.csv',index=False)
