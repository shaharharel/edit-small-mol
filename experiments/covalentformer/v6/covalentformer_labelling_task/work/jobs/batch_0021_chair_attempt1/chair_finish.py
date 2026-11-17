import json,re,collections,sys
from pathlib import Path
p=Path('chair_draft.json');d=json.loads(p.read_text())
reasons={
2315:'Replacing the branched chiral alcohol arm with a methyl ester removes a stereocentre and donor, plausibly aiming to improve permeability by reducing donor burden. The spent branch methyl packs against LYS46 and the mapped moving carbon against GLY31 in A; neither contact can be assigned to the new ester oxygens.',
2325:'Replacing the anilino NH and distal piperidine NH with oxygen plausibly aims to improve permeability by reducing donor count and cationic character. Neither changed nitrogen contacts protein within 4.0 Å in A, while the unchanged chloroacetamide should preserve its measured 1.82 Å CYS38 covalent anchor; terminal VAL595 contacts provide no defensible substitute.',
2367:'Replacing gem-dimethylmorpholine with stereodefined methylhydroxypiperidine converts a ring ether to an alcohol and removes one methyl, plausibly aiming to improve solubility through a new donor. A’s deleted ether packs against ILE174 and the methyl against TRP215, so the redesign risks both original surfaces while changing ring conformation and stereochemical presentation.',
2382:'Opening the azepane sulfonamide to N,N-diethyl and demethylating methoxy to phenol change two sites, plausibly aiming to improve solubility by reducing hydrocarbon content and restoring a donor. All mapped exchanged atoms lack contacts within 4.0 Å in A, so the unchanged pyrrole’s 2.82 Å PRO82 hydrogen bond is the measured constraint expected to survive.',
2390:'Replacing the anilinopiperidine cap with phenoxyisobutyryl removes a basic ring nitrogen and NH donor, plausibly aiming to improve permeability by reducing cationic character and size. The changed-site rows offer only barred terminal VAL595 contacts or no contact within 4.0 Å, so the unchanged chloroacetamide’s 1.81 Å CYS38 covalent bond is the defensible anchor to preserve.',
2395:'Deleting the fused heteroaryl carboxylic acid plausibly aims to improve permeability by reducing acidic charge while leaving the distal benzoic acid intact. This removes A’s carboxylate oxygens carrying 3.16 Å and 3.37 Å salt bridges to ARG214, so the proposal trades a measured ionic anchor for a less highly charged scaffold.',
2403:'Replacing N-methoxyethylpiperazine with methoxypiperidine removes a basic nitrogen and two heavy atoms, plausibly aiming to improve permeability through lower ionisation. The removed piperazine nitrogen has a 3.46 Å acceptor–acceptor approach to ASN42 in A, so no demonstrated hydrogen bond is spent; the adjacent carbon’s ASN42 packing is also reorganised.',
2406:'Removing the piperazine’s N-ethylpiperidinylmethyl arm and adding a stereodefined ring-carbon neopentyl carboxamide restores NH and removes a basic centre, plausibly tuning permeability through ionisation. The mapped boundary carbons pack against GLU1820 and TRP1816 in A, so this two-site redesign perturbs those surfaces without establishing contacts for the new amide arm.',
2407:'Deleting trifluoromethyl while relocating aryl chlorine changes two sites, plausibly aiming to improve solubility by reducing fluorinated bulk while testing a different halogen vector. A’s removed fluorines pack against PHE268, ILE291 and PRO287, so the truncation spends several surfaces; the relocated chlorine cannot inherit its original geometry or a measured new contact.'}
for n,reason in reasons.items():
 r=d[f'P{n:06d}'];r.update(reasoning=reason,verdict='REWRITE');r['why']='The actual edit and A-side trade are retained, with the physicochemical objective stated specifically and the new-group contacts left unmeasured.'
for r in d.values():
 if r['verdict']=='REWRITE':r['reasoning']=r['reasoning'].replace('plausibly improves','plausibly aims to improve').replace('plausibly improving','plausibly aiming to improve')
 r['intent']='' if r['intent_source']=='none' else re.split(r'(?<=[.!?])\s+(?=[A-Z])',r['reasoning'])[0]
d['P002321']['disagreement']='Both correctly identify O-to-methylene and the incompatible GLY48 polar approach. A correctly names the six-membered fused benzoxazine; B calls it benzoxazepine, which is the wrong ring size. A is adopted.'
d['P002315']['disagreement']+=' The chair makes permeability the specific non-pocket objective rather than merely restating lower donor count.'
d['P002373']['notes']+=' The checkers cannot settle atom-to-functional-group ownership; this uncertainty is scientific, not a missing distance row.'
d['P002303']['notes']=d['P002303']['notes'].replace('body sha256 ef1dc3588630','body sha256 ef1dc358863091b5d98b3dc7c086aaf75150e64ee418be28bbdc6e192751dedb')
# Review required shape and caps without changing evidence or running supplied submission checkers yet.
sys.path.insert(0,'tools');import _intent_schema as S
s=S.load();ids=json.load(open('pair_ids.json'));assert list(d)==ids and len(d)==115
for k,r in d.items():
 assert all(f in r for f in ['pair_id','analogue_smiles','reasoning','changed_group','intent','intent_source','intent_kind','intent_target','contacts_cited','direction_conflict','notes','verdict','why','disagreement','labellers_same_intent_target','labellers_shared_prose_residue'])
 assert s.words(r['reasoning'])<=70 and len(s.sentences(r['reasoning']))<=2,(k,r['reasoning'])
 assert type(r['labellers_same_intent_target']) is bool and type(r['labellers_shared_prose_residue']) is bool
print('Ready:',len(d),'records;',dict(collections.Counter(r['verdict'] for r in d.values())))
print('Maximum words:',max(s.words(r['reasoning']) for r in d.values()))
# This is the final data mutation of the task. Subsequent supplied checks are read-only.
Path('label_out/batch_0021.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
