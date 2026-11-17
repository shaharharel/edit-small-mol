import json,re,collections
D=json.load(open('chair_draft.json'))
def revise(p,reason,why,intent=None,target=None):
 r=D[p];r['reasoning']=reason;r['verdict']='REWRITE' if r['verdict']!='REJECT' else 'REJECT';r['why']+=' '+why;r['notes']+=' Chair revision: '+why
 if intent is not None:r['intent']=intent
 if target is not None:r['intent_target']=target
revise('P001060',
'Two edits add ortho methoxy to the benzamide and expand cyclopentylmethoxy to cyclohexylmethoxy, plausibly testing amide presentation and broader packing toward LEU659. A’s ether-linked substituent lies against LEU659, so expansion challenges that local complementarity; the new methoxy may alter conformation, but neither added group has measured contacts.',
'The attachment-only mapping does not establish which ring atoms are conserved through expansion; avoid assigning a uniquely identified cyclopentyl carbon and remove the uncited SER599 aim.',
'Test amide presentation and broaden packing toward LEU659 through ortho methoxylation and ring expansion.','LEU659')
revise('P001112',
'Reversing the indazole orientation relative to its aryl attachment plausibly redirects its donor/acceptor edge toward TYR628. A’s ring nitrogen has a hydrogen-bond-compatible 2.82 Å TYR628.OH contact, so the positional change challenges that alignment; the mapper lists only noncontacting moved carbons and omits the chemically relevant nitrogen relocation.',
'The original nitrogen contact is the informative changed-site anchor; retained core geometry is not a substitute for it. N19 is omitted from site_of_change, so the honest at_edit_site citation is expected to trigger the membership checker.',
'Redirect the indazole donor/acceptor edge toward TYR628 through regioisomeric attachment.','TYR628')
D['P001112']['contacts_cited']=[{'ligand_atom':'N19','partner':'TYR628.OH','distance_A':2.82,'fate':'at_edit_site'}]
D['P001112']['disagreement']+=' B is right to prioritise N19 as chemically affected; A is right about the mapper membership gap. Chair cites the real affected atom, using the kept-MOVED at_edit_site convention rather than calling it deleted.'
revise('P001145',
'Esterifying the remaining phthalate acid adds a second 2-ethylhexyl arm, inverts the original side-chain stereocentre and specifies the new branch configuration, without a securely inferable medicinal design aim. The acid oxygen has no contact within 4 Å in A’s crystal, whose sparse carbon-framework packing against LEU37 cannot establish a pocket benefit from the diester.',
'A does not provide enough atom-to-graph information to call the C13 contact specifically aryl packing; preserve only the measured carbon-framework observation, with no prediction of unchanged side-chain geometry.',intent='')
# Specific edits can admit more than one aim without requiring either a secondary assignment or target agreement.
D['P001150']['notes']+=' Chair topology MCS with bond order ignored matches all 26 atoms without timeout; direct bond comparison independently identifies alcohol C–O single-to-double and ring C=C double-to-single changes. The strict MCS timeout is not evidence of scaffold replacement.'
# Per-pair intent field is concise and distinct from observation, with no accidental decimal split.
for p,r in D.items():
 if r['intent_source']=='none':r['intent']=''
 elif p not in ['P001060','P001112']:
  first=re.split(r'(?<=[.!?])\s+',r['reasoning'])[0]
  r['intent']=first
 if p=='P001038':
  r['notes']+=' Chair independently compared every supplied pair with RDKit; raw labeller diagnostic claims were not used in place of this comparison.'
 # The raw candidate flags are historical suggestions, not an independent verdict.
 r['notes']=r['notes'].replace('REJECT candidate: ','')
 assert r['pair_id']==p and re.fullmatch('P[0-9]{6}',p)
 assert len(r['reasoning'].split())<=70
 assert len(re.split(r'(?<=[.!?])\s+',r['reasoning']))<=2
 assert type(r['labellers_same_intent_target']) is bool
 assert type(r['labellers_shared_prose_residue']) is bool
json.dump(D,open('chair_reviewed_draft.json','w'),indent=2,ensure_ascii=False)
print(collections.Counter(r['verdict'] for r in D.values()))
print('raw same target',sum(r['labellers_same_intent_target'] for r in D.values()),'raw shared prose',sum(r['labellers_shared_prose_residue'] for r in D.values()))
