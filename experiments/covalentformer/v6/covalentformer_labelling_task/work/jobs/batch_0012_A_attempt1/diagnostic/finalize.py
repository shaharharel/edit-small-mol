import json,re,hashlib
from pathlib import Path
D=json.load(open('diagnostic/draft.json'))
D['P001273']['contacts_cited'][0]['partner']='ASN42.ND2'
D['P001278']['reasoning']=D['P001278']['reasoning'].replace('a hydroxy-methylphenyl group','a 3-hydroxy-4-methylphenyl group')
D['P001321']['changed_group']='nucleobase exocyclic carbonyl replaced by amino'
D['P001348'].update(intent_kind='physchem',intent_target='',reasoning='Replacing a flavone phenol with phosphonic acid plausibly tests a more strongly acidic ionisation handle to alter solubility. The phenol’s 2.65 Å GLU26 polar contact is spent, so the larger acid cannot inherit that oxygen geometry; its additional charge and altered protonation must be balanced against removal of the original polar anchor.')
D['P001380'].update(intent_kind='pocket',intent_target='PHE20',reasoning='Adding meta methyl to the N-phenyl ring plausibly explores additional nonpolar recognition toward the PHE20 region while preserving the quinazolinone motif. The growth carbon has no contact within 4 Å in A, so no local packing gain can be assigned; the unchanged carbonyl should preserve its 2.81 Å ARG313 polar contact.',notes='C8 growth point uncontacted; PHE20 target is an aim from the surrounding aromatic contacts, not a measurement on the methyl.')
D['P001374']['reasoning']='Oxidising the bicyclic hydroxymethyl to carboxylic acid plausibly introduces an acidic ionisation handle, alongside inversion of the two bicyclic bridgehead centres. A’s hydroxymethyl carbon packs against THR253, and its alcohol has a 3.23 Å THR253 polar contact; the acid cannot inherit that geometry without accounting for the altered local stereochemistry.'
D['P001374']['changed_group']='hydroxymethyl to carboxylic acid; two bicyclic bridgehead inversions'
# Record exact private graph diagnostics without relying on the mapper.
G=json.load(open('diagnostic/graphs.json'))
for p,v in D.items():
 g=G[p]
 v['notes']=(v['notes']+' ' if v['notes'] else '')+'RDKit formulas A→B: '+g['formula'][0]+' → '+g['formula'][1]+'.'
# Validate fully before final mutation; do not inspect label_out.
import sys
sys.path.insert(0,'tools')
import _intent_schema as S
sch=S.load(); ids=json.load(open('pair_ids.json'))
assert set(D)==set(ids) and len(D)==115
for p,v in D.items():
 assert sch.words(v['reasoning'])<=70 and len(sch.sentences(v['reasoning']))<=2,(p,sch.words(v['reasoning']),sch.sentences(v['reasoning']))
 assert v['intent_source'] in ['inferred','none']
 assert v['intent_source']!='none' or (not v['intent_kind'] and not v['intent_target'])
 assert v['pair_id']==p
 for c in v['contacts_cited']:assert set(c)=={'ligand_atom','partner','distance_A','fate'}
body=Path('briefs/REVIEWER.md').read_text().splitlines(keepends=True)
assert hashlib.sha256(''.join(body[7:]).encode()).hexdigest().startswith('ef1dc3588630')
print('Validated',len(D),'records; words',min(sch.words(v['reasoning']) for v in D.values()),max(sch.words(v['reasoning']) for v in D.values()))
# Final data mutation: own complete submission.
Path('label_out/raw').mkdir(parents=True,exist_ok=True)
Path('label_out/raw/batch_0012_labA.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
