import json,re,collections
D=json.load(open('diagnostic/chair_draft.json'))
r=D['P003016'];r['reasoning']="Contracting cyclododecylamino to cyclooctylamino could improve aqueous solubility by reducing carbon burden while preserving the sulfonamide head. A's deleted ring segment packs against THR200, so the smaller ring trades measured local complementarity for a more compact substituent rather than demonstrating a better fit; the printed fingerprint similarity does not make the molecules identical.";r['verdict']='REWRITE';r['intent']=r['reasoning'].split('. ')[0];r['disagreement']=r['disagreement'].replace('Selected B as written.','Chair changed the solubility clause into an aim rather than an asserted improvement.')
r=D['P003067'];r['reasoning']="Replacing methoxyphenyl with 2-pyridyl could remove a methoxy O-demethylation site while reducing carbon burden to aid solubility. A's methoxy oxygen accepts a 3.24 Å hydrogen-bond-compatible contact from LYS160 and a replaced aromatic carbon packs against GLN15, so the new heteroaryl spends external acceptor geometry as well as changing aromatic shape.";r['verdict']='REWRITE';r['intent_kind']='metabolism';r['intent_kind_secondary']='physchem';r['intent']=r['reasoning'].split('. ')[0];r['disagreement']=r['disagreement'].replace('Selected B as written.','Chair makes the metabolic objective primary and replaces generic property balance with a specific solubility hypothesis.')
for p in ['P003026','P003058','P003060']:
 r=D[p];r['disagreement']+=' The raw reasonings share no named amino-acid residue, despite agreement of the empty intent_target fields; their distinct anchors are each supported by A.'
D['P003009']['notes']+=' First cited MOVED atom: at_edit_site consistently denotes kept moved atoms; no unchanged geometry is implied.'
# Remove the labeller's unverified attribution from an inherited note.
D['P003056']['notes']=D['P003056']['notes'].replace('Site mapper lists acid O1 as changed although acid is preserved; terminal alcohol/ring replacement follows actual SMILES.','The acid group is preserved by the molecular diff; the changed oxygen ownership is disputed between raw readings, so only the unequivocal chlorine row is used.')
# A full file-wide shape and citation audit using packet text only, before final save.
import sys
sys.path.insert(0,'tools')
import _intent_schema as S
sch=S.load();ids=json.load(open('pair_ids.json'));assert set(ids)==set(D)
for p,r in D.items():
 assert sch.words(r['reasoning'])<=70,(p,sch.words(r['reasoning']))
 assert len(sch and sch.sentences(r['reasoning']))<=2,(p,sch.sentences(r['reasoning']))
 assert all(k in r for k in sch.chair_required)
 assert r['analogue_smiles']==re.search(r'analogue SMILES: (.+)',open('packets/'+p+'.txt').read()).group(1)
 assert r['intent_source'] in ['inferred','none']
 assert type(r['labellers_same_intent_target']) is bool and type(r['labellers_shared_prose_residue']) is bool
D[ids[0]]['notes']+=' Submission audit: all 115 IDs and exact B echoes checked; both raw agreement measurements computed separately. Pre-save contact audit found no row, distance, fate, coverage or cap failures. Lexical warnings concern hypothetical property improvements, supported A-side polar verbs, and a negated room assertion; these are retained honestly. The supplied contact checker requires --file for chair output; the requested positional command will also be attempted, with supported invocation used for the evidence audit.'
print('Final audit',len(D),dict(collections.Counter(r['verdict'] for r in D.values())),dict(collections.Counter(r['intent_source'] for r in D.values())))
print('Agreement fields',sum(r['labellers_same_intent_target'] for r in D.values()),'prose',sum(r['labellers_shared_prose_residue'] for r in D.values()))
# Final data mutation: the complete deliverable. Subsequent actions are read-only checks.
with open('label_out/batch_0027.json','w') as f:json.dump(D,f,ensure_ascii=False,indent=2);f.write('\n')
