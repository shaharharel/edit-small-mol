import json,re,sys
from pathlib import Path
sys.path.insert(0,'tools')
import _intent_schema as SCH
ids=json.loads(Path('pair_ids.json').read_text()); graphs=json.loads(Path('diagnostics/graphs.json').read_text()); out={}; sch=SCH.load()
for line in Path('diagnostics/labels.tsv').read_text().splitlines():
 p,k,target,atom,partner,dist,fate,group,reason,notes=line.split('|')
 t=Path('packets/'+p+'.txt').read_text(); b=re.search(r'analogue SMILES: (.+)',t)[1]
 assert re.search(r'^'+re.escape(atom)+r'\s+\S+\s+'+re.escape(partner)+r'\s+\S+\s+'+re.escape(dist)+r'\s',t,re.M),(p,atom,partner,dist)
 site=dict(re.findall(r'^\s{2,}(\S+)\s+(CHANGED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY|MOVED)',t,re.M))
 assert (atom not in site) if fate=='retained' else (atom in site),(p,atom,fate)
 if p=='P003410':group='Spiro morpholine/N-methylpiperidine to stereospecified methyl-aminopiperidine';notes='Two new stereocentres; primary amino and methyl substituents lie directly on the piperidine ring.'
 if p=='P003386':
  reason=reason.replace("the ether oxygen's packing against ASN606 does not establish a directed interaction that must be retained", "the deleted ether oxygen supplies no typed hydrogen bond to offset that packing cost")
 if p=='P003432':
  reason=reason.replace("and the deleted methyl packs against VAL53", "at the cap edge")
  # A second changed-site citation supports the independently deleted methyl.
 if p=='P003414':k='synthesis'
 g=graphs[p]
 audit='RDKit: formulas '+g['formula'][0]+' -> '+g['formula'][1]+'; ring sizes '+str(g['rings'][0])+' -> '+str(g['rings'][1])+'.'
 notes=(notes+' '+audit).strip()
 if p=='P003351': notes+=' Full-ring chiral MCS timed out; nonchiral search reached all 51 atoms but timed out on bond optimality; phosphate ring closure checked directly from both SMILES.'
 if p=='P003372': notes+=' Follow-up nonchiral MCS completed with all 44 A atoms, confirming pure growth; stereo reviewed separately.'
 rec=dict(pair_id=p,analogue_smiles=b,reasoning=reason,changed_group=group,intent_source='inferred' if k else 'none',intent_kind=k,intent_target=target,contacts_cited=[dict(ligand_atom=atom,partner=partner,distance_A=float(dist),fate=fate)],direction_conflict=False,notes=notes)
 if p=='P003432':rec['contacts_cited'].append(dict(ligand_atom='C19',partner='VAL53.CG1',distance_A=3.45,fate='spent'))
 if p in ['P003386','P003398','P003438']:rec['intent_kind_secondary']='metabolism' if k!='metabolism' else 'pocket'
 assert sch.words(reason)<=70 and len(sch.sentences(reason))<=2,(p,sch.words(reason),sch.sentences(reason))
 assert p not in out; out[p]=rec
assert set(out)==set(ids)
print('Preflight:',len(out),'pairs; exact packet SMILES; contact rows and fate membership checked; caps passed.')
print('MCS timeouts:',[p for p,g in graphs.items() if g['timeout']])
if '--save' in sys.argv:
 path=Path('label_out/raw/batch_0030_labA.json');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps({p:out[p] for p in ids},indent=2,ensure_ascii=False)+'\n'); print('Saved',path)
