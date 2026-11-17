import json,re
from pathlib import Path
p=Path('chair_draft.json');d=json.loads(p.read_text());a=json.load(open('label_out/raw/batch_0003_labA.json'));b=json.load(open('label_out/raw/batch_0003_labB.json'))
# Prefer the reading that avoids assigning cyclopropyl's contact from a possibly different aryl region.
v=d['P000273'];q=b['P000273'];v['reasoning']=q['reasoning'];v['changed_group']=q['changed_group'];v['contacts_cited']=q['contacts_cited'];v['intent_target']=q['intent_target'];v['intent']=q['reasoning'].split('.')[0];v['why']='Both identify hexyl-to-para-xylyl rigidification and cyclopropyl-to-methylsulfone exchange. B is preferable because it anchors only the confirmed linker contribution at PHE417 rather than A’s uncertain attribution of THR795 packing to cyclopropyl.';v['notes']+=' Chair adopts B as written; the two separate changes are both disclosed.'
# Keep the no-aim case honest while making retained geometry explicitly predictive.
v=d['P000246'];v['reasoning']='Replacing fluoroethoxy with isopropoxy removes fluorine and branches the ether side chain, without a uniquely supported design aim. Both listed edit atoms lack contacts within 4 Å in A, while the kept ether oxygen’s GLY104 packing should remain a local constraint, although branching may perturb its geometry.'
res=lambda s:set(re.findall(r'\b[A-Z]{3}\d+\b',s or ''))
for pid,v in d.items():
 pa,pb=res(a[pid]['reasoning']),res(b[pid]['reasoning']);ta,tb=res(a[pid].get('intent_target','')),res(b[pid].get('intent_target',''))
 assert v['labellers_same_intent_target']==(ta==tb)
 assert v['labellers_shared_prose_residue']==bool(pa&pb)
 v['disagreement']=('Raw targets A={'+', '.join(sorted(ta))+'}, B={'+', '.join(sorted(tb))+'}; raw prose residues A={'+', '.join(sorted(pa))+'}, B={'+', '.join(sorted(pb))+'}; prose shared={'+', '.join(sorted(pa&pb))+'}. Raw intent A='+a[pid]['intent_source']+'/'+a[pid].get('intent_kind','')+', B='+b[pid]['intent_source']+'/'+b[pid].get('intent_kind','')+'. '+v['why'])
 # Do not leave an imported claim that our own chemistry pass was performed by somebody else.
 if pid=='P000273':v['notes']=v['notes'].replace('Chair choice: A as written.','Chair choice: B as written.')
 v['notes']+=' MCS used as a correspondence aid, not a unique chemical edit; formula, ring topology and stereo were checked against both packet SMILES.'
assert len(d)==115
p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
print('Reviewed draft:',len(d),'pairs; max words',max(len(v['reasoning'].split()) for v in d.values()))
print('Contract body digest:')
import hashlib
print(hashlib.sha256(''.join(Path('briefs/REVIEWER.md').read_text().splitlines(keepends=True)[7:]).encode()).hexdigest())
