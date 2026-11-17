import json,re
from pathlib import Path
D=json.load(open('scratch/batch_0005_draft.json'))
R={c:json.load(open(f'label_out/raw/batch_0005_lab{c}.json')) for c in 'AB'}
G=json.load(open('scratch/graphs.json'))
def repair(n,text,why,kind=None,contacts=None):
 r=D[f'P{n:06}'];r.update(verdict='REWRITE',reasoning=text,why=why)
 if kind is not None:r['intent_kind']=kind
 if contacts is not None:r['contacts_cited']=contacts
 r['intent']=text.split('. ')[0] if r['intent_source']=='inferred' else ''
repair(492,"Hydroxylating the thioalkyl chain plausibly seeks greater aqueous solubility and creates an unspecified stereocentre. The parent methylene packs against TRP116 in A, so the added polar substituent must be accommodated beside a measured hydrophobic interface; its hydrogen-bond partner and stereochemical presentation remain unestablished.","B supplies the specific solubility objective; A correctly makes the new unspecified stereocentre explicit. Their common TRP116 boundary row is valid.")
repair(498,"Replacing the aryl sulfonamide with benzamide plausibly reduces polar surface to test permeability while changing the piperidine-to-aryl geometry. One removed sulfonyl oxygen packs against ILE219 in A, so the carbonyl must be accommodated in a different local arrangement without inheriting a hydrogen bond from that packing row.","Both correctly identify sulfonamide-to-amide replacement and the spent O08/ILE219 packing; specify the permeability objective rather than polarity alone.")
# Adopt the genuinely benzylic oxidation-site account, unchanged, from A.
p='P000524';old=D[p]
for f in ['reasoning','changed_group','intent_kind','intent_source','intent_target','contacts_cited']:old[f]=R['A'][p][f]
old['intent']=old['reasoning'].split('. ')[0]
old['why']='A is correct as written: the benzylic CH2-to-O substitution removes an oxidation site, and C21–GLY48.O 3.45 Å is a real spent packing anchor on chain P. B also identifies the edit correctly but gives a less specific physicochemical purpose.'
repair(534,"Truncating methoxyethylthio to methylthio plausibly removes an ether O-dealkylation site and reduces tail flexibility. The deleted ether oxygen and neighbouring carbons pack against VAL726 in A, so shortening the arm spends measured surface coverage without establishing that the smaller thioether reproduces the original tail presentation.","Both identify the real truncation and VAL726 packing. A's metabolic rationale is specific to the deleted ether; B's simplification wording alone does not explain its physicochemical purpose.",kind='metabolism')
repair(545,"Replacing the pendant pyridyl with thiazolylmethoxy-substituted phenyl removes a ring acceptor and adds a flexible heteroaryl ether, plausibly testing polar reach toward GLN483. A's removed pyridine nitrogen contacts a heme propionate, while the unchanged aminomethyl carbon packs against GLN483; neither row establishes contacts for the new arm.","B's heme contact is a real changed-site anchor, but the cofactor proximity is not a directed polar bond warranting a prose decimal. Keep both owning atoms and express the GLN483 extension only as an aim.")
repair(547,"Adding ortho methoxy to benzyl and deleting one piperidine hydroxyl plausibly lowers donor count to test permeability while changing ring stereochemical presentation. The removed hydroxyl only packs against ASP155 in A, so deletion spends no demonstrated hydrogen bond; the new methoxy has no measured polar partner.","Both identify two sites; combine the specific permeability hypothesis with B's correct distinction between ASP155 packing and a hydrogen bond.")
# B includes a real at-site cofactor anchor and a separate conditional protein constraint.
p='P000573';r=D[p]
for f in ['reasoning','changed_group','intent_kind','intent_source','intent_target','contacts_cited']:r[f]=R['B'][p][f]
r['intent']=r['reasoning'].split('. ')[0]
r['why']='B is correct as written: C15 has a real heme-propionate contact at the edited ring boundary, and N02–TRP356.O 2.66 Å is a separate retained polar constraint. Heme is not used as an intent target; A is chemically sound but omits the usable local contact.'
D['P000538']['notes']=D['P000538']['notes'].replace('complete-ring MCS 7 atoms','complete-ring MCS 31 atoms')+' Independent longer MCS rerun converged at 31 atoms without timeout.'
# The chair's graph diagnostics are its own, even when raw B printed a timeout undercount.
for pid,r in D.items():
 a,b=R['A'][pid],R['B'][pid]
 if a['intent_source']!=b['intent_source'] or a.get('intent_kind')!=b.get('intent_kind'):
  r['disagreement']+=f" Raw source/kind: A {a['intent_source']}/{a.get('intent_kind') or 'empty'}, B {b['intent_source']}/{b.get('intent_kind') or 'empty'}; chair {r['intent_source']}/{r.get('intent_kind') or 'empty'}."
 # Remove empty post-decision ambiguity in why; chair does not infer exact author purpose.
 if r['intent_source']=='none':r['intent']=''
 # Record all measured agreement counts in notes, not final prose.
 assert type(r['labellers_same_intent_target']) is bool and type(r['labellers_shared_prose_residue']) is bool
 assert r['analogue_smiles']==G[pid]['smiles'][1]
D['P000463']['notes']+=' The supplied contact checker CLI requires --file for chair records; run the requested bare invocation as well as the supported explicit-file invocation if needed.'
Path('scratch/batch_0005_draft.json').write_text(json.dumps(D,ensure_ascii=False,indent=2)+'\n')
from collections import Counter
print(Counter(r['verdict'] for r in D.values()),Counter(r['intent_source'] for r in D.values()))
