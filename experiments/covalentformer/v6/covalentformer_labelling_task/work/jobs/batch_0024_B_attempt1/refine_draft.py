import json,re
s=json.load(open('submission_draft.json'))
def change(p,reason=None,**kwargs):
 if reason: s[p]['reasoning']=reason
 s[p].update(kwargs)
change('P002654',"Methylating the macrocyclic ether chain creates a new stereocentre and could bias the ring conformation toward its TYR113-facing shape. The ether-chain carbon being substituted packs against TYR113 in A, so this conformational probe risks perturbing that local fit rather than merely adding hydrophobic area.",changed_group='macrocyclic ether-chain methylation creating a stereocentre')
s['P002685']['reasoning']=s['P002685']['reasoning'].replace('the smaller oxygen-containing ring','the oxygen-containing ring')
s['P002688']['intent_target']='LEU222'
change('P002663',"Homologating the alkynylamine by one methylene and converting the secondary amine to dimethylamine could tune ionisation and permeability while preserving aminopyridine recognition. A's tail nitrogen contacts heme propionate at 2.91 Å, so the redesigned amine changes donor chemistry and placement beside a measured cofactor contact rather than inheriting its geometry.",intent_kind='physchem',intent_target='',contacts_cited=[dict(ligand_atom='N11',partner='HEM801.O2A',distance_A=2.91,fate='at_edit_site')])
s['P002663']['notes']='SMILES show tail homologation and N-methylation; mapper also labels pyridyl carbon C09 as a growth point. The citation is the actual edited-tail nitrogen, not that ring carbon. Heme is an A-side cofactor contact and is not an intent target. '+s['P002663']['notes'].split('RDKit')[1].join(['RDKit','']) if False else 'SMILES show tail homologation and N-methylation; mapper also labels pyridyl carbon C09 as a growth point. The citation is the actual edited-tail nitrogen, not that ring carbon. Heme is an A-side cofactor contact and is not an intent target. RDKit graph/MCS, formula, rings and stereo checked.'
# Tautomer edit changes the donor chemistry of a mapped conserved atom: record the gap honestly.
s['P002706']['contacts_cited'][0]['fate']='spent'
s['P002706']['notes']+=' The N8 donor hydrogen moves in the supplied B tautomer, so its A donor contact is chemically spent despite N8 being absent from site_of_change; retained would be false. This is a known fate/mapping vocabulary gap and may be flagged by the contact checker.'
# Neutralisation destroys charge chemistry even when the oxygen is graph-conserved.
s['P002754']['reasoning']=s['P002754']['reasoning'].replace('neutralises its LYS68 salt-bridge chemistry','neutralises its 2.77 Å LYS68 salt-bridge chemistry')
s['P002754']['contacts_cited'].append(dict(ligand_atom='O',partner='LYS68.NZ',distance_A=2.77,fate='spent'))
s['P002754']['notes']+=' The additional O citation explicitly records the chemically spent ion pair; it lies outside site_of_change and may trigger the documented membership check.'
# Add a few secondary measured rows actually named in the prose.
for p,a,part,d,f in [('P002678','C15','THR433.CG2',3.56,'spent'),('P002760','C15','SER91.OG',3.32,'spent')]:
 if p=='P002760':s[p]['contacts_cited'].append(dict(ligand_atom=a,partner=part,distance_A=d,fate=f))
# Primary purpose with secondary chemistry only where explicitly justified.
for p,k in {'P002677':'metabolism','P002739':'pocket','P002742':'synthesis','P002748':'pocket'}.items(): s[p]['intent_kind_secondary']=k
# First moved citation occurs in this batch at P002651; convention already recorded there.
assert len(s)==115
for p,v in s.items():
 assert 0<len(v['reasoning'].split())<=70
 assert len(re.split(r'(?<=[.!?])\s+(?=[A-Z])',v['reasoning']))<=2,(p,v['reasoning'])
 for c in v['contacts_cited']:
  t=open('packets/'+p+'.txt').read(); assert c['partner'] in t
json.dump(s,open('submission_draft.json','w'),indent=2,ensure_ascii=False)
print('Audited draft: 115 records; caps and sentence checks pass')
