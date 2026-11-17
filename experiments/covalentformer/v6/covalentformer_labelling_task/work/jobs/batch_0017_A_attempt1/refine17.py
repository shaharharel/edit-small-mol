import json
from pathlib import Path
p=Path('diagnostic_labels.json'); D=json.loads(p.read_text())
def change(n,**kw): D[f'P{n:06d}'].update(kw)
change(1847,reasoning='Replacing the central piperidine NH with oxygen and adding two stereodefined methyl groups gives a dimethyltetrahydropyran, plausibly reducing basicity and controlling ring conformation. Reliable edited-site contacts are unavailable, so the unchanged chloroacetamide’s 1.82 Å covalent CYS38 bond should remain the anchoring constraint on this ring redesign.',contacts_cited=[dict(ligand_atom='C2',partner='CYS38.SG',distance_A=1.82,fate='retained')],notes='Edited C16 contact is to flagged chain-terminal VAL595; C17 and N4 have no contacts. Ring heteroatom exchange and both methylations disclosed; RDKit additionally finds an unassigned central stereogenic site.')
D['P001897']['reasoning']=D['P001897']['reasoning'].replace('an N=N-related ring motif','an N–N=C ring motif')
D['P001867']['reasoning']=D['P001867']['reasoning'].replace(' at 3.22 Å','')
D['P001929']['reasoning']=D['P001929']['reasoning'].replace(' at 3.55 Å','')
D['P001956']['reasoning']=D['P001956']['reasoning'].replace(' at 3.02 Å','')
D['P001957']['reasoning']=D['P001957']['reasoning'].replace(' at 3.02 Å','')
# Explicitly retain the honest role discrepancy for adjudication.
D['P001941']['notes'] += ' Expected contact-check finding: at_edit_site on mapper-CHANGED O2; this is recorded rather than changing the chemistry to satisfy the mapper.'
p.write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
print('Draft refined:',len(D))
