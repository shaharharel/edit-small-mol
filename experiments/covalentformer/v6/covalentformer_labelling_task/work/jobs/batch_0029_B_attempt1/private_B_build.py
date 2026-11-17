import json,re
from pathlib import Path
ids=json.loads(Path('pair_ids.json').read_text());chem=json.loads(Path('/tmp/chem29.json').read_text()); out={}
for line in Path('private_B_draft.tsv').read_text().splitlines():
 p,kind,target,group,reason,cites=line.split('|');t=Path('packets',p+'.txt').read_text();contacts=[]
 for c in cites.split(';'):
  atom,fate=c.split(':'); row=re.search(r'^'+re.escape(atom)+r'\s+\S+\s+(\S+)\s+\S+\s+([\d.]+)\s+.*?\| (.*)$',t,re.M)
  if not row:raise ValueError((p,atom))
  partner,dist,typ=row.groups();contacts.append(dict(ligand_atom=atom,partner=partner,distance_A=float(dist),fate=fate))
  if any(x in typ for x in ['uncertain','SUSPECT','NOT citable']):print('UNSAFE',p,atom,typ)
 d=chem[p];note=f"Independent RDKit graph/MCS review: formula {d['formula'][0]} -> {d['formula'][1]}; ring sizes {d['rings'][0]} -> {d['rings'][1]}; MCS {d['mcs']} atoms (bond-order/ring constrained, 2-second timeout; a lower bound if timed out). Stereo checked from both SMILES."
 out[p]=dict(pair_id=p,analogue_smiles=d['b'],reasoning=reason,changed_group=group,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=contacts,direction_conflict=False,notes=note)
assert list(out)==ids,(len(out),set(ids)-set(out))
out[ids[0]]['notes']='Contract v10; body sha256 ef1dc3588630. '+out[ids[0]]['notes']+' No coherent common aim inferred for the two-site redesign; GLU444 is suspect and O25 is uncertain.'
extra={
'P003224':'Amine-to-amide oxidation changes donor/basicity chemistry; N16 is outside site_of_change, so spent records the genuine chemical effect despite the audit membership gap.',
'P003229':'MOVED convention throughout this file: kept atoms use at_edit_site; no-contact changed atoms require a genuinely untouched downstream anchor. Bond-order change is reduction, not positional migration.',
'P003230':'Actual SMILES show three regions changed; symmetry does not erase the diazine constitutional change.',
'P003241':'Both difluoromethyl fluorines are removed although only F15 is listed; F14 is clash-omitted and ARG404 is suspect.',
'P003243':'O23 and C22 are uncontacted. Retained neighboring ether anchor is used without attributing its contact to the new hydroxymethyl.',
'P003244':'Mapper lists only linker growth but B additionally changes heterocycle bond orders and charge; intent abstention reflects this discrepancy.',
'P003248':'REJECT candidate: B looks structurally generated rather than made; RDKit parsing succeeds but indazole ring identity is lost and bridged 8-membered rings appear. No synthetic design rationale invented.',
'P003261':'A has a covalent row on a saturated core despite its SMILES lacking a matching obvious electrophile; no mechanistic claim built on that annotation.',
'P003263':'Metal-bearing core is important, but suspect/short metal annotations cannot license a local rationale; no metal intent target used.',
'P003266':'Stereoinversion independently confirmed; cannot assume the ether-linked aryl orientation is retained.',
'P003267':'Both metal sites suspect/short; no coordination-based aim claimed.',
'P003275':'REJECT candidate: coupled nucleobase, sugar and bridge changes require recognition/templating context absent from the packet.',
'P003280':'Sugar epimerisation is a real change; changes in CIP labels of the halogenated bridge also require reading its new substituent priorities. No single medicinal aim inferred. Cofactor-facing attachment point cannot supply a protein anchor.',
'P003283':'Terminal-ring replacement can reposition or remove the original pyridyl nitrogen; cited boundary atom C36 is a legal neighboring anchor, not evidence that the new thiazole keeps the HIS342 contact.',
'P003284':'Ionisable substituent provides a plausible physchem aim. Metal-bearing head retained but cofactors are not used as intent targets.',
'P003291':'NAA uncontacted; CBA faces suspect MG302. Retained fluorine packing is used because there is no reliable changed-site protein row. Metal-core mechanism is withheld.',
'P003295':'Only local attachment contact is to ANP, which is a cofactor and not an intent target. Retained ARG207 carbonyl anchor used. Delivery/handling intent is an inference, not evidence of a prodrug.',
'P003299':'Broad side-chain replacement, not simple CF3 substitution; both metal sites are suspect so no coordination consequence assigned.',
'P003302':'Actual SMILES replace meta carboxamide with para hydroxymethyl, more than the mapper MOVED rows describe; the four deleted amide atoms are unmodelled.',
'P003306':'Site_of_change uses C21 as a kept boundary although the N-acyl linkage is replaced; at_edit_site follows the provided role without claiming the new sulfonyl atoms retain carbonyl contacts.',
'P003313':'Sulfonyl oxygens are omitted from site_of_change despite the whole sulfonamide relocating. O19 retained is only an audit convention for an unlisted atom: prose explicitly warns that preservation is uncertain.',
'P003318':'Changed ether and local attachment atoms have no rows. Lactam also changes neighboring amine electronics even though N14 is not marked; distant untouched hinge anchor is the safe citation.',
'P003325':'Mapper understates alcohol deletion: O32 is outside site_of_change although donor chemistry is removed. Prose reports its real A-side 2.66 Å contact; structured anchor uses legal changed methyl C1.',
'P003326':'All useful local altered atoms face a flagged chain terminus or lack contacts; retained carbonyl packing is the safe protein anchor. Cyclohexyl growth is an aim, not a measured consequence.',
'P003328':'Both changed-site atoms are no-contact atoms; retained indole NH supplies the honest anchor.',
'P003329':'Growth point uncontacted; suspect CYS145 rows avoided. Retained phenol supplies the anchor.',
'P003334':'Deleted N-methyl contacts heme. Protein salt bridge used as retained anchor; heme is not made an intent target.',
'P003336':'REJECT candidate: glycoside/aglycone comparison with a nearby cofactor is compatible with biosynthetic chemistry; the packet supplies no coherent design aim. Close sugar rows are excluded.',
}
for p,n in extra.items():out[p]['notes']+=' '+n
for p in ['P003246','P003253','P003270','P003331']:out[p]['notes']+=' Stereo change included in reasoning; atom identity is not pose conservation.'
# remove a retained citation that did not underpin the deletion trade
out['P003259']['contacts_cited']=out['P003259']['contacts_cited'][:1]
out['P003259']['reasoning']=out['P003259']['reasoning'].replace('TRP368 and ILE222','TRP368')
# use the actual measured boundary while acknowledging that ring replacement changes polar geometry
out['P003283']['reasoning']="Replacing the pyridylmethyl ether terminus with thiazolylmethyl plausibly adjusts acceptor presentation and aromatic size while retaining the ether linker. A's terminal-ring boundary packs against TRP311 on chain B, while the pyridyl nitrogen has a 3.30 Å polar contact to HIS342.NE2 that the changed ring cannot be assumed to preserve."
for p,d in out.items():
 n=len(d['reasoning'].split())
 if n>70:print('OVER',p,n)
 if n<40:print('SHORT',p,n)
Path('private_B_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('draft',len(out),'maxwords',max(len(d['reasoning'].split()) for d in out.values()))
