import json,re,hashlib,collections
from pathlib import Path
r=json.loads(Path('chair_draft.json').read_text());d=json.loads(Path('rdkit_diagnostics.json').read_text())
a=json.loads(Path('label_out/raw/batch_0007_labA.json').read_text());b=json.loads(Path('label_out/raw/batch_0007_labB.json').read_text())
p=r['P000758']
p['reasoning']="Replacing the N-methylacrylamide connection with N-acryloylbenzimidazolone plausibly constrains electrophile presentation and broadens aromatic reach toward PHE227. A's original amide nitrogen packs against PHE227, so the larger cyclic urea must re-establish that local placement rather than inherit contacts measured on the unchanged nitrile-bearing aromatic region."
p['contacts_cited']=[{'ligand_atom':'N1','partner':'PHE227.CB','distance_A':3.46,'fate':'at_edit_site'}]
p['notes']='The two SMILES change the N-methylacrylamide region, while site_of_change instead lists N2 and C14-C16 at the nitrile-bearing aryl region. N2 is the nitrile nitrogen, not the amide N; both raw readings misattribute it. N1 is the amide nitrogen by elimination of the only other N, and its real PHE227 row is cited honestly at_edit_site although absent from site_of_change. No honest legal neighbouring anchor at the actual edit is supplied; a fate/site checker failure is expected rather than transferring nitrile packing to the changed linker. '+p['notes'].split(' Chair independently checked')[1].join(['Chair independently checked','']) if False else 'The two SMILES change the N-methylacrylamide region, while site_of_change instead lists N2 and C14-C16 at the nitrile-bearing aryl region. N2 is the nitrile nitrogen, not the amide N; both raw readings misattribute it. N1 is the amide nitrogen by elimination of the only other N, and its real PHE227 row is cited honestly at_edit_site although absent from site_of_change. No legal neighbouring anchor at the actual edit is supplied; a fate/site checker failure is expected rather than transferring nitrile packing to the changed linker. RDKit graph/MCS, formula, ring and stereo comparisons independently completed; formula C19H16Cl2N2O3 -> C25H17Cl2N3O4, rings 2 -> 4.'
p['why']+=' The final anchor is the actual amide nitrogen N1; its absence from the mapper is disclosed instead of citing unchanged nitrile-region rows as the changed group.'
p=r['P000793'];p['notes']='The indan-2-yl attachment has equivalent paths around the symmetrically dimethoxy-substituted indane and is not a new stereocentre; RDKit finds only the original specified piperidine centre. The two arm changes are confirmed from both SMILES; the metal is not an intent target. '+p['notes'][p['notes'].find('Chair independently'):]
p['disagreement']+=' A additionally calls the indanyl carbon stereogenic; the graph shows equivalent ring paths, so that claim is incorrect.'
p=r['P000800'];p['notes']='The hydrazide-to-primary-amide pair is a chemically coherent simplification; the natural identity of B alone does not require rejection. Hydrazide protonation is not established, so ASP159 is described as polar despite salt-bridge typing. The zinc coordination row is clean and citable, but the ion is not an intent target. Suspect PHE420 contacts excluded. '+p['notes'][p['notes'].find('Chair independently'):]
for k,v in r.items():
 residues=lambda x:set(re.findall(r'\b[A-Z]{3}\d+\b',x))
 overlap=residues(a[k]['reasoning'])&residues(b[k]['reasoning'])
 v['disagreement']+=' Raw prose overlap: '+(', '.join(sorted(overlap)) if overlap else 'no named residue in common')+'.'
 if d[k]['MCS_timeout']:
  v['notes']+=' Complete-ring MCS search hit its two-second timeout; its '+str(d[k]['MCS_atoms'])+'-atom match is a lower bound, not proof of scaffold loss. Explicit SMILES connectivity and ring/stereo analysis govern the edit description.'
 # ADOPT is verified against the actual chosen original sentence.
 if v['verdict']=='ADOPT':assert v['reasoning'] in [a[k]['reasoning'],b[k]['reasoning']],k
 if v['intent_source']=='none':assert v['intent']==v['intent_kind']==v['intent_target']==''
 assert len(v['reasoning'].split())<=70,k
body=Path('briefs/REVIEWER.md').read_bytes().splitlines(keepends=True)
assert hashlib.sha256(b''.join(body[7:])).hexdigest()=='ef1dc358863091b5d98b3dc7c086aaf75150e64ee418be28bbdc6e192751dedb'
Path('draft_batch_0007.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
print(collections.Counter(x['verdict'] for x in r.values()))
print('Agreement: identical raw target sets',sum(x['labellers_same_intent_target'] for x in r.values()),'/115; raw prose shares a residue',sum(x['labellers_shared_prose_residue'] for x in r.values()),'/115')
