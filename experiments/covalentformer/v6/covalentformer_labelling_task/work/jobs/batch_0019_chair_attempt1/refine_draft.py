import json,collections,pathlib
p=pathlib.Path('chair_draft.json');d=json.loads(p.read_text())
def rewrite(k,reason,why,kind=None,target=None,intent=None,contacts=None):
 r=d[k];r['verdict']='REWRITE';r['reasoning']=reason;r['why']=why;r['disagreement']+=' Final chair resolution: '+why
 if kind is not None:r['intent_kind']=kind
 if target is not None:r['intent_target']=target
 r['intent']=intent or reason.split('. ')[0]+'.'
 if contacts is not None:r['contacts_cited']=contacts
rewrite('P002074','Extending the sulfonamide–carboxylate linker by one methylene and adding an anthraquinone hydroxyl could retune acidic-head positioning and polar recognition near HIS90 and SER374. A’s aromatic edit boundary lies against HIS90, so hydroxylation perturbs that ring surface while the separate linker extension may reposition the acid’s polar network.',
 'Both labellers identify both changes; only the actual aromatic boundary is used as a measured anchor, because the mapper does not reliably locate the separate acid-linker insertion.',contacts=[{'ligand_atom':'C13','partner':'HIS90.NE2','distance_A':3.27,'fate':'at_edit_site'}])
d['P002074']['notes']=d['P002074']['notes'].split(' O3 is chemically')[0]
rewrite('P002122','Replacing the thiazolyl amide head with a benzothiazolinone aryl group could test a larger recognition surface and different donor–acceptor arrangement around TYR11. A’s thiazole nitrogen has a 3.21 Å polar contact with TYR11; converting that acceptor into a lactam-like NH spends its original chemistry rather than merely enlarging an unchanged heterocycle.',
 'Both identify the scaffold exchange, but the thiazole acceptor becomes a nonaccepting ring NH: spent records destroyed contact chemistry despite the mapper calling N03 an attachment point.',kind='pocket',target='TYR11',intent='Test alternative aromatic recognition and donor–acceptor topology around TYR11.',contacts=[{'ligand_atom':'N03','partner':'TYR11.OH','distance_A':3.21,'fate':'spent'}])
rewrite('P002149','Replacing methoxypyridyl with pyrrolidinylpyrimidyl could improve aqueous solubility through altered nitrogen content, while a distant cyclobutylmethyl arm contracts to cyclopropylmethyl. A’s removed methoxy oxygen lies against LEU409 and a removed cyclobutyl carbon packs against TRP431, so the two-site redesign trades separate parent surfaces without demonstrating new pyrimidine hydrogen bonds.',
 'Both identify both sites; B supplies both genuine spent anchors, while the rewrite makes the non-pocket solubility hypothesis explicit instead of generic polarity tuning.',kind='physchem',target='',intent='Test aqueous solubility by changing the azaaryl/amine head while altering distal ring size.')
r=d['P002164'];r['disagreement']=r['disagreement'].replace('The page supports labeller A’s selected reading','The page supports labeller B’s selected reading')
# Audit primary/secondary objectives without promoting them to observed outcomes.
d['P002096']['intent_kind_secondary']='pocket'
# Store the actual agreement measurements independently of adjudication.
assert len(d)==115
for k,r in d.items():
 assert len(r['reasoning'].split())<=70
 assert all(f in r for f in ['pair_id','analogue_smiles','reasoning','changed_group','intent','intent_source','intent_kind','intent_target','contacts_cited','direction_conflict','notes','verdict','why','disagreement','labellers_same_intent_target','labellers_shared_prose_residue'])
p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
print('verdicts',dict(collections.Counter(r['verdict'] for r in d.values())))
print('intent',dict(collections.Counter(r['intent_source'] for r in d.values())))
print('target agreement',sum(r['labellers_same_intent_target'] for r in d.values()),'prose overlap',sum(r['labellers_shared_prose_residue'] for r in d.values()))
