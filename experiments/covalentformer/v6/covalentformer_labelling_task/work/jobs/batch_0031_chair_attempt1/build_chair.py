import json,re,copy,hashlib
from pathlib import Path
A=json.loads(Path('label_out/raw/batch_0031_labA.json').read_text());B=json.loads(Path('label_out/raw/batch_0031_labB.json').read_text()); G=json.loads(Path('diagnostic_graphs.json').read_text())
# Independent choices after packet and molecular review. Each line records the controlling judgment.
choices='''3453 A No coherent combined objective follows from contraction, defluorination and NH/O exchange; A's abstention is better supported than B's generic property aim.
3454 A Both identify loss of the fused benzene and the new stereodefined CF3 cap; A supplies both deleted-ring anchors.
3455 B Both correctly assign PRO206 packing to sulfonyl oxygen and GLU199 recognition to the kept aryl NH; B states the polar aim explicitly.
3456 A Both support an inferred oxidation-blocking aim and correctly keep the ALA353 contact on the parent aryl carbon.
3457 B Both recognise positional as well as functional replacement; ASP476 is usable but ARG404 cannot support a favorable aim.
3458 B Three regions actually change; B's shortened-alkyl anchor is supported and its preorganisation hypothesis remains prospective.
3459 B Both correctly identify dechlorination and the spent HIS41 packing; the reduced steric bias is an inference, not a binding outcome.
3460 B Both correctly describe hydrogenation; neither carbon deletion nor additional packing is established by the mapper's CHANGED role.
3461 B All listed edited atoms are noncontacting; B's property/scaffold interpretation avoids making the remote CYS38 anchor the destination of growth.
3462 A Fluorine changes CIP priority without establishing geometric inversion; A's nearby sulfonyl contact is a permissible retained polar constraint.
3463 A Both correctly shorten octyl to aminopentyl and infer solubility; chain-B packing is corroborated without assigning a biological assembly.
3464 B The unusual sulfur representation and SER801 bond prevent a reliable analogue-design interpretation; B correctly flags the chemistry/direction inconsistency.
3465 A The deleted tail includes the ASP241 salt-bridge nitrogen; A also identifies mapper overreach into the unchanged cyclopropyl group.
3466 A HIS208 is the directly supported side-chain anchor; B's PHE211/PHE213 aim is possible but less local to the replaced group.
3467 B Both recognise aromatisation plus linker extension; B's TRP376/PHE649 aim is licensed without assigning new phenyl contacts.
3468 A Both support a solubility objective and correctly spend the alcohol's ARG295 packing rather than credit the new basic arm.
3469 A Both detect the unflagged aldehyde-to-methyl change and ring contraction; A preserves the covalent trade while documenting the audit gap.
3470 A Both identify two regions; A more explicitly treats basic-centre and electrophile geometry as separate hypotheses.
3471 A Both identify the silicon-to-adamantyl cap replacement and spend a silyl-methyl anchor; neither establishes cage contacts.
3472 B The only deleted-atom row is uncertain; both are justified in using the unaffected ARG28 carboxylate anchor.
3473 B Both correctly anchor phenoxy growth on parent GLY132 packing; B explicitly states PHE131 as the prospective destination.
3474 B Both correctly exclude the uncertain edited oxygen and use the acid's ARG148 salt bridge for the metabolic hypothesis.
3475 A Both identify fluorination and nitrile/chlorine exchange; A explicitly records the nitrile's no-contact status.
3476 B Both identify cyanation without a pyrazole regioisomer; B avoids suggesting an unanchored polar partner beyond the measured ring boundary.
3477 A A's TYR193-directed polar alternative is supportable; B's metabolic rationale is less compelling because methoxy introduces its own oxidation liability.
3478 A Both identify two distant scaffold changes; A supplies separate local anchors for the two proposed shape changes.
3479 B Both see loss of the ASP241 amine; B's size/charge interpretation is more defensible than treating ASP241 as a measured new destination.
3480 B Both assign the methyl and NH contacts correctly; B's named LEU114-directed growth aim is clearer than an added-solubility aim for a substantially larger aryl arm.
3481 A Both identify hydroxylation plus amine relocation/extension and avoid assigning heme contacts to those new groups.
3482 A Both correctly identify CF3-phenyl replacement by thiophene; A includes a deleted phenyl anchor as well as CF3 packing.
3483 B Both correctly spend packing rather than an invented hydroxyl hydrogen bond; B makes permeability-oriented simplification an explicit hypothesis.
3484 A Both name the two ortho methyl additions and use the usable parent ring anchor without inventing methyl contacts.
3485 A Both identify the major regions; no coherent overall purpose is uniquely inferable from four coupled functional decisions.
3486 A Both recognise oxygen replacement, defluorination and methyl substitution; A avoids an unsupported claim that the new ring is more rigid.
3487 A A's branched-chain description and cited ASN194/GLU148 contacts are supported; B additionally attributes PHE103 packing to deleted ring atoms without a corresponding citation.
3488 B Both use the parent ALA126 boundary for fluorination and avoid transferring remote metal geometry to fluorine.
3489 B Both recognise linker rigidification and cyclopropyl/sulfone exchange; B keeps new sulfone recognition prospective and names the secondary property aim.
3490 A Both use a retained amide donor because the edit atoms have no rows; reducing ionisation is a plausible objective.
3491 A Both identify deamination and phenyl growth; A conservatively describes the rotatable amino contact and also anchors the growth boundary.
3492 A A's ALA366-local aim is sufficient; B's added PRO370 destination is possible but unnecessary to interpret the branch.
3493 A Both identify spacer insertion and hydroxymethyl addition; A correctly treats parent para-carbon packing as an attachment constraint.
3494 B Both exclude unverified local residues; B states the VAL121 aim and uses a fixed-backbone donor contact on unchanged sulfonamide oxygen.
3495 B Both infer solubility and new stereochemistry; B avoids A's unrecorded GLN459-directed aim.
3496 A A correctly abstains on a combined base/linkage objective; B's TYR167 stacking interpretation remains only one of several possible aims.
3497 B Both detect bridge contraction and diol stereochemistry; carbonyl group identity is described conservatively in the chair rewrite.
3498 B The new hydroxyl lacks a demonstrated partner; B's property interpretation is more defensible than a directed interaction aim at MET221's methyl group.
3499 B Both recognise phenylene/thiazole replacement; B's polarity interpretation avoids overclaiming a specific new ARG55 interaction.
3500 B Both recognise acceptor relocation; LEU380/MET434 define a supported qualitative face, without a new nitrile interaction claim.
3501 B Both correctly contract the tail ring; B's compact-tail property hypothesis does not need to imply a new SER585 interaction.
3502 B Tautomer-normalised core graphs are identical; B is right that the fused-core difference is representational, whereas A incorrectly adds a regioisomer edit.
3503 A Both identify O/N exchange and loss of explicit alkene geometry; A appropriately weakens the rotatable hydroxyl contact to polar recognition.
3504 B Both identify aza-to-carba ring replacement and exocyclic tether change; B clearly distinguishes this from simple carbon growth.
3505 A Both identify ring opening and thioether/ether exchange; A supplies anchors at both real edited regions.
3506 A Both anchor isopropyl growth on the parent N-methyl; A's local GLU203 aim suffices without another destination.
3507 A Both identify two nucleotide modifications and the created sugar stereocentre; chemical modification is interpretable without inventing strand selectivity.
3508 A Both identify replacement rather than simple growth; A includes the real changed methylene and the reorganised ring boundary.
3509 B Both identify three changed regions; B uses one clear ASN549 polar anchor without implying two independent bonds from the same donor.
3510 B Both correctly identify only carboxamide growth and keep THR201 packing on the parent indole atom.
3511 A Both identify linker shortening and O/N ring replacement; A supports the shortened-tether trade at two deleted carbons.
3512 A Both recognise relocation of thiophene substitution and distant aniline methylation; A explicitly names all decisions.
3513 B Both support electronic tuning but this is primarily a physicochemical hypothesis; A's SER144 target does not itself explain an acidity objective.
3514 A Both support additional acidic recognition near THR11/LYS15, without a new salt bridge or new stereocentre claim.
3515 A Both identify two regions and two created stereocentres; A's full edit description and deleted-cap anchors are supported.
3516 B Both correctly identify a bond-order edit rather than physical relocation; B's donor-dispensability hypothesis is chemically more precise.
3517 B Both support tail simplification and charge reduction; B correctly uses a deleted-tail anchor from the disclosed multichain complex.
3518 A Both correctly remove the entire aminopropyl branch, including an unmodelled terminal nitrogen; neither invents an ionic loss there.
3519 A Both identify hydroxypyridine tautomer uncertainty; A's TYR111-directed polar aim is permissible and remains prospective.
3520 A Both identify reduced aromaticity and a new ring nitrogen; A avoids over-specific ring naming for the partly unsaturated fused system.
3521 B B correctly qualifies donor reduction to the neutral state; A's unconditional donor destruction and spent fate overstate a protonation-dependent effect.
3522 A Both identify stereocentre elimination and a synthesis simplification aim, spending the methyl's GLY48 packing.
3523 B Both recognise tertiary-to-secondary amide change plus cumyl replacement; B states the ASP167/ILE56 aim explicitly.
3524 A Both recognise two benzofuran methyl additions; A's pair of attachment-site anchors supports the measured original edge.
3525 B Both support a diol solubility hypothesis while keeping the LEU114 contact on the original methyl carbon.
3526 A Both identify pyridylmethyl growth; the LEU380/MET434 face is licensed as an aim rather than a measured consequence.
3527 A Both correctly use the nearby unaffected donor because the fluorination site lacks a row; no triazole relocation exists.
3528 B Both recognise extension plus terminal demethylation and correctly exclude the chain-terminal nitrogen contact.
3529 A Both identify bridge contraction and functional replacement; B's extra hydrolytic-stability hypothesis is less directly supported than preorganisation.
3530 A Both correctly distinguish an aromatic oxidation-blocking aim from a forbidden conclusion about the contradictory room probe.
3531 A Both positional descriptions are compatible: fluorine is adjacent to both ethyl and hydroxyl in B; neither indicates an additional edit.
3532 A Both correctly exchange halogen packing without inferring a halogen bond or using zinc as the aim target.
3533 A Both identify two side-chain replacements; A's two local anchors support separate proposed aromatic vectors.
3534 A Selenium/sulfur and tautomer changes are real, but neither a redox benefit nor merely being conventional establishes a specific overall aim.
3535 A Both correctly flag saturated covalent A versus unreacted acrylamide B; the independent indole dealkylation does not repair chronology.
3536 A Both identify distal aryl deletion; A provides measured parent ring and fluorine anchors without assigning them to bromine.
3537 B Both identify fluorinated-tail/neopentyl replacement; B avoids suggesting every deleted fluorine has a contact.
3538 B Both correctly keep the TYR268 row on parent pyridine carbon; the amino interaction is an explicit aim.
3539 B Both correctly reject the mapper's extra N-edit and preserve the primary sulfonamide; B describes the real replacement coherently.
3540 B Both support a prospective SER578 donor aim and correctly cite only the parent pyrazole carbon.
3541 B Both identify N-methylation, but RDKit does not support ordinary tetrahedral stereocentres at the symmetric cyclobutane annotations; those tags should not be promoted to a physical stereo edit.
3542 A Both support an extension aim from PHE307; A explicitly identifies the long methoxyalkyl chain without an outcome claim.
3543 A Both correctly identify ortho fluorination relative to the heterobiaryl connection and keep its contact on A's aryl carbon.
3544 A Both recognise two growth regions; A supplies a local anchor for each without giving new atoms measured recognition.
3545 A Both correctly spend chlorine packing and describe cyclopropyl complementarity prospectively.
3546 A Both correctly use parent ARG415 packing to anchor a prospective nitrile acceptor vector.
3547 A Both remove the ring nitrogen and reposition the other amine; A additionally records the affected GLU121 ion pair and the mapping gap.
3548 A Both recognise two edits; A's conformational/tail-positioning interpretation is supportable without assuming a new nitrile hydrogen bond.
3549 A Both correctly describe cyclohexyl growth from the original amide methyl and leave the added ring unmeasured.
3550 A Both identify the correct ether rather than oxidation of the other thioether; A's polarity hypothesis is more direct than B's unproven metabolic objective.
3551 B Both identify aromatic simplification and hydroxyl addition; B relies only on a clearly usable deleted-ethynyl anchor.
3552 B Both correctly spend the carboxamide oxygen contact; B states a specific permeability hypothesis and qualifies rotatable Gln donor geometry.
3553 A Both identify the new stereocentre, but methylation does not eliminate the remaining ether-alpha hydrogen or demonstrate metabolic blocking.
3554 B Both identify positional plus functional exchange; B clearly directs the new amide aim toward ASN363 while spending old amino packing.
3555 A Both recognise the extraction-state conflict, but B's proposed covalent-capture intent contradicts its none field; A correctly abstains.
3556 A Both correctly contract phenyl to thiophene; A's PRO242/ILE259 face is a defensible shape-testing aim.
3557 A Both correctly anchor new benzylcarboxamide growth on GLY200; A includes the corroborated ARG199 face without using uncertain CAX.
3558 B Both correctly identify ring deletion plus NH/O exchange; B explicitly names both regions and avoids terminal VAL595 anchors.
3559 B Both identify the N-regioisomer and imidazolidine tail replacement; B's basicity/shape description is the more conservative aim.
3560 A Both identify a cofactor-linked catalytic-species comparison, not a medicinal analogue-design example; the thiol polar row remains expressible.
3561 B Both identify phenyl-to-adamantyl replacement despite attachment-only roles; B avoids A's uncertain assignment of C9 as linker rather than aromatic carbon.
3562 A Both identify three sites; the combined property/geometry interpretation is acceptable without claiming new compensating contacts.
3563 A Both correctly identify one large contiguous cap replacement; the acidic cap may target ARG415 but has no measured ion pair.
3564 A Both correctly identify two methoxy deletions; A records the asymmetric polar and packing costs rather than assuming equivalent environments.
3565 B Both identify a connected scaffold replacement and new stereocentres; B conservatively describes conformational restriction and basicity redistribution.
3566 A Both correctly identify a positional as well as elemental substitution and an inferred phenolic-conjugation objective.
3567 A Both name all actual changes across two regions; A explicitly separates the acid neutralisation from the distal ether/chlorine changes.'''
select={}; why={}
for line in choices.splitlines():
 n,s,w=line.split(' ',2); k='P'+n.zfill(6);select[k]=s;why[k]=w
assert set(select)==set(A)==set(B)
R={k:copy.deepcopy((A if select[k]=='A' else B)[k]) for k in A}
# Chair repairs where neither reading is fully adequate as written.
repairs={
'P003460':("Hydrogenating the allyl substituent to propyl plausibly removes an alkene oxidation liability while increasing flexibility of the three-carbon arm. Its terminal carbon packs against ILE324 in A; saturation perturbs that existing packing geometry, so the propyl arm's ability to reproduce the footprint remains a prediction.",'metabolism',''),
'P003477':("Replacing the central aryl methyl with methoxy plausibly seeks an acceptor-oriented alternative near TYR193 while changing local electronics. The original methyl packs against TYR193 in A, so the substitution exchanges that nonpolar contribution for an ether whose orientation and possible polar recognition would need to be established.",'pocket','TYR193'),
'P003485':("Four decisions change the benzyl substitution pattern, remove its aryl methyl, ethylate the linker nitrogen and replace oxazolidinone with pyrrolidinone, without a clear combined aim. The deleted heterocyclic oxygen has a 3.18 Å polar contact with LYS105 in A, while bromine removal also spends packing against VAL26; these are inseparable structural trades.",'',''),
'P003497':("Replacing the longer unsaturated ether bridge with a shorter stereodefined vicinal-diol bridge plausibly seeks greater aqueous polarity while changing macrocycle preorganisation. All listed bridge atoms lack contacts within 4.0 Å in A, so the carbonyl's 3.08 Å hydrogen bond to ILE87 is an interaction the contracted macrocycle should preserve.",'physchem',''),
'P003513':("Fluorinating the uracil carbon plausibly tunes dione acidity and the donor–acceptor balance of this recognition group. The parent carbon packs against SER144 in A, so this electronic change also perturbs a measured ring boundary; neither additional fluorine packing nor retention of the original polar geometry is established.",'physchem',''),
'P003534':("Replacing the selenium-containing imidoselenol with thiourea changes chalcogen identity and tautomeric donor–acceptor placement, without a specific objective inferable from A. Selenium packs against GLN115 in the parent, so this substitution exchanges that local footprint; the uncertain imine-nitrogen row cannot establish a compensating polar benefit or determine the replacement's geometry.",'',''),
'P003539':("Replacing the para methyl with a pentafluorophenylsulfonamido arm plausibly aims to extend aromatic coverage toward the PHE131 face. The methyl and its attachment carbon lack contacts within 4.0 Å in A, so the primary sulfonamide oxygen's 3.04 Å THR199 hydrogen bond is the available constraint the larger analogue should preserve.",'pocket','PHE131'),
'P003541':("Methylating the pyridone nitrogen plausibly reduces neutral-state hydrogen-bond donation to support permeability. Its NH has a 3.60 Å polar contact with MET366 in A whose geometry excludes a hydrogen bond, so the edit changes donor chemistry at a measured boundary without sacrificing a demonstrated NH hydrogen bond.",'physchem',''),
'P003553':("Adding methyl to the ether-linked methylene creates a specified stereocentre, plausibly biasing the relationship between the pyrrolidine and pyrimidine near GLU62. The parent methylene packs against GLU62 in A; the new branch tests a different local conformational preference, while neither its packing nor preservation of the original ether geometry is measured.",'pocket','GLU62'),
'P003561':("Replacing the iminosugar's phenethyl arm with adamantylethyl plausibly tests a larger, rigid hydrophobic surface toward TRP376 and PHE649. A's edited side-chain carbon packs against TRP376, so the cage replacement changes that local footprint and aromaticity; the mapper's attachment labels do not establish contacts by the added cage atoms.",'pocket','TRP376/PHE649')}
rejects={'P003464':'The sulfur valence/ligand representation conflicts with the covalent SER801 geometry; an ordinary synthetic analogue step is not safely interpretable.','P003535':'A is a saturated covalent adduct whereas B carries unreacted acrylamide; chronology and a chemical design step cannot be disentangled.','P003555':'Alcohol SMILES with a lysine covalent bond versus aldehyde B creates an extraction-state and direction conflict.','P003560':'Comparison of cofactor-linked catalytic substrate/intermediate species rather than a defensible medicinal analogue-design pair.'}
rx=re.compile(r'\b[A-Z]{3}\d+\b')
for k,r in R.items():
 r['verdict']='REJECT' if k in rejects else ('REWRITE' if k in repairs else 'ADOPT')
 if k in repairs:
  r['reasoning'],r['intent_kind'],r['intent_target']=repairs[k];r['intent_source']='inferred' if r['intent_kind'] else 'none';r.pop('intent_kind_secondary',None)
 r['why']=rejects.get(k,why[k])
 ta,tb=set(rx.findall(A[k].get('intent_target',''))),set(rx.findall(B[k].get('intent_target','')))
 pa,pb=set(rx.findall(A[k]['reasoning'])),set(rx.findall(B[k]['reasoning']))
 r['labellers_same_intent_target']=ta==tb
 r['labellers_shared_prose_residue']=bool(pa & pb)
 fielddiff=[]
 for f in ('intent_source','intent_kind','intent_target'):
  if A[k].get(f,'')!=B[k].get(f,''):fielddiff.append(f"{f}: A={A[k].get(f,'')!r}, B={B[k].get(f,'')!r}")
 r['disagreement']=('; '.join(fielddiff)+'. ' if fielddiff else 'Raw intent fields agree. ')+f"Prose residue sets: A={','.join(sorted(pa)) or 'empty'}; B={','.join(sorted(pb)) or 'empty'}. "+why[k]
 r['intent']=r['reasoning'].split('. ')[0]+'.' if r['intent_source']=='inferred' else ''
 g=G[k]
 rawnotes=r.get('notes','')
 rawnotes=re.sub(r'Both SMILES independently compared.*$', '',rawnotes).strip()
 rawnotes=re.sub(r'Contract v10, body sha256 ef1dc3588630\. RDKit graph/MCS, formula, rings and stereo checked\. ?', '',rawnotes)
 r['notes']=f"Chair independently checked both packet SMILES using RDKit graph/MCS, formula, rings and stereo: {g['formula'][0]} -> {g['formula'][1]}; ring sizes {g['rings'][0]} -> {g['rings'][1]}. "+rawnotes
 if k in repairs:r['notes']+=' Chair rewrote the reasoning; see why/disagreement for the controlling distinction.'
 if r['verdict']=='ADOPT':r['notes']+=f' Adopted labeller {select[k]} reasoning as written after independent evidence review.'
 if r['intent_source']=='none':r['intent_kind']='';r['intent_target']='';r.pop('intent_kind_secondary',None)
 if k=='P003453':r['notes']='Contract v10, body sha256 ef1dc3588630; MOVED contacts use at_edit_site consistently unless contact chemistry is destroyed. '+r['notes']
 if k=='P003502':r['notes']+=' Chair canonicalised the two isolated fused cores with RDKit TautomerEnumerator: identical connectivity after tautomer normalisation; A\'s second scaffold edit is incorrect.'
 if k=='P003460':
  r['contacts_cited'][0]['fate']='at_edit_site';r['notes']+=' Actual terminal carbon is kept; mapper labels it CHANGED because the bond order changes. at_edit_site is the honest chemical fate and may produce a checker role warning.'
 if k=='P003541':r['notes']+=' RDKit finds no ordinary tetrahedral stereocentres in either symmetric cyclobutane; dropped input @ tags do not establish a physical stereo change. Spent denotes removal of the neutral pyridone NH.'
 if k=='P003553':r['notes']+=' Methylation retains an ether-alpha C-H; metabolic blocking is not established and conformational bias is the safer inference.'
 if k=='P003534':r['notes']+=' Neither raw reading establishes a specific redox, exposure or synthetic objective; intent abstention is deliberate, not a rejection of a chemically interpretable pair.'
 if k in rejects:r['notes']+=' REJECT concerns the pair, not wording; reasoning preserves the usable A-side structural observation.'
# Validate against the lossless packets before the single final output save.
ids=json.loads(Path('pair_ids.json').read_text());assert set(R)==set(ids)
rowrx=re.compile(r'^(\S+)\s+\S{1,2}\s+(\S+\.\S+)\s+\S+\s+([0-9.]+)\s+\S+\s*\|\s*(.*)$')
cont=re.compile(r'^\s+(\S+\.\S+)\s+([0-9.]+)\s+\S+\s*\|\s*polar partner:\s*(.*)$')
for k,r in R.items():
 t=Path('packets',k+'.txt').read_text();assert r['analogue_smiles']==re.search(r'analogue SMILES: (.+)',t)[1]
 assert len(r['reasoning'].split())<=70,(k,len(r['reasoning'].split()))
 rows=[];atom=None
 for line in t.splitlines():
  m=rowrx.match(line)
  if m:atom=m[1];rows.append((atom,m[2],float(m[3]),m[4]))
  else:
   m=cont.match(line)
   if m:rows.append((atom,m[1],float(m[2]),m[3]))
 for c in r['contacts_cited']:
  matches=[x for x in rows if x[:3]==(c['ligand_atom'],c['partner'],c['distance_A'])];assert matches,(k,c)
  assert not any('uncertain' in x[3] for x in matches),(k,c)
 assert type(r['labellers_same_intent_target']) is bool and type(r['labellers_shared_prose_residue']) is bool
print('Pre-save packet/coverage/contact/cap validation passed:',len(R))
print('Verdicts', {v:sum(r['verdict']==v for r in R.values()) for v in ('ADOPT','REWRITE','REJECT')})
# Final data mutation of the job. All subsequent operations are read-only checks.
Path('label_out/batch_0031.json').write_text(json.dumps(R,ensure_ascii=False,indent=2)+'\n')
