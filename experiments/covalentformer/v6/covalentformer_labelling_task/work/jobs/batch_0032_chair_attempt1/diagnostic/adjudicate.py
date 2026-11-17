import json,re,pathlib,copy
ids=json.load(open('pair_ids.json'))
A=json.load(open('label_out/raw/batch_0032_labA.json')); B=json.load(open('label_out/raw/batch_0032_labB.json')); G=json.load(open('diagnostic/graphs.json'))
# Independent page-by-page decisions: reading selected, disposition, evidence judgement.
lines='''
3568 A REJECT Phosphate-state comparison; the deleted beta-phosphate LYS38 salt bridge is supported, but no medicinal purpose is established.
3569 A ADOPT Chlorine-to-methoxy changes polarity; A's cautious property aim is preferable to B's specific permeability hypothesis.
3570 B ADOPT Sulfur-to-N-methyl scaffold replacement directly changes the LEU267-facing edge; pocket reshaping is more directly supported than permeability.
3571 B ADOPT Butyl truncation removes an actual PHE133 packing carbon; both property readings are defensible.
3572 A ADOPT The sulfur heterocycle replacement supports a tentative oxidation-liability aim; B's TYR106 packing aim is also possible.
3573 B ADOPT Methyl-to-phenyl substitution trades the methyl's LEU471 packing; B keeps the aim local without asserting new-ring contacts.
3574 B ADOPT Both added sites are named; solubilising cyclohexyl amination is more specific than an invented polar interaction.
3575 A ADOPT Ester removal is a concrete metabolic hypothesis and the SER195 oxygen contact belongs to the removed arm.
3576 B ADOPT Piperazinone formation neutralises the distal amine, whereas the ASP164 salt bridge belongs to the separate central amine.
3577 A ADOPT Chlorine grows from the ASN879-facing indole carbon; both correctly keep chlorine packing hypothetical.
3578 B ADOPT Cyclopropyl-to-pyrrolidinyl is a ring replacement, not attachment-only growth; B cautiously names the mapped boundary without assigning it to the new ring.
3579 B ADOPT Bromine-to-methyl trades SER45 packing and leaves the aldehyde available; both distinguish this from a measured new methyl contact.
3580 B ADOPT The spiro topology and amide placement both change; B describes the actual ring identities more clearly.
3581 B ADOPT Para-to-meta cap relocation changes the vector; VAL194 is the measured boundary, whereas A's SER195 aim is less locally supported.
3582 A ADOPT Aminoacetyl replacement removes a primary amine with a LEU62 contact; the permeability aim is appropriately conditional.
3583 A ADOPT Deleted pyrazole nitrogen faces LEU718 oxygen as incompatible acceptors; no hydrogen bond is spent there.
3584 B ADOPT Two distant scaffold edits are disclosed and both genuine local packing constraints are cited.
3585 B ADOPT Methylthio removal plus two chlorines removes a sulfur oxidation liability and trades the ILE291/TYR129 edge.
3586 B ADOPT Oxazole-to-thiazole heteroatom redistribution has no specific supported medicinal objective; B's abstention is preferable to generic stability/polarity language.
3587 A ADOPT Meta-F to ortho-Cl changes both position and element; PRO431 is a plausible destination aim, with LEU380 as the old fluorine anchor.
3588 B REJECT Two nucleotide-state changes lack a defensible medicinal objective; the phosphate and sugar contacts still describe the trade.
3589 B ADOPT Both purine halogen exchange and deletion of the unmodelled benzamide are included.
3590 B ADOPT NH-for-O replacement and two configured methyl additions are independent variables; the LEU218 row is a kept growth boundary.
3591 A ADOPT Glutamyl truncation and thiophene-to-phenyl replacement reduce acidic/polar burden; PHE317 is usable whereas PHE105 is unverified.
3592 A REJECT Sugar expansion plus two explicit phosphorus inversions is a substrate comparison with incorrect growth-site mapping.
3593 B ADOPT Bromine is only an aim from the ASP251-facing aryl carbon; B avoids extending the target to a less local residue.
3594 B ADOPT Methoxy-to-chlorine plausibly removes O-demethylation liability at the cost of the TYR39 polar opportunity.
3595 A ADOPT Stereomethylation can bias macrocycle conformation; the methylene's TYR113 packing is the correct A-side constraint.
3596 A ADOPT Both methoxy additions are named and anchored at an actual TYR98-facing aryl boundary.
3597 A ADOPT Methoxy homologation and seven-to-six ring contraction are both real; neither is concealed by the unchanged formula.
3598 B REJECT RDKit confirms loss of the central aromatic ring into large conjugated diazene rings; this looks generated rather than a credible medicinal analogue.
3599 A ADOPT Cyclohexyl-to-hydroxyl truncation removes several real packing contributions and plausibly favours solubility.
3600 A ADOPT Both substitutions on the pyridine head are named; the deleted amino group owns the GLU435 contact.
3601 B ADOPT Methyl relocation is a positional-isomer test; the old PHE268 contact and destination-side PHE319 aim remain distinct.
3602 B ADOPT Isopropyl-to-naphthylmethyl substitutes a larger aromatic side chain for compact HIS208-facing packing.
3603 B ADOPT Thiophene fusion reversal moves sulfur without growth; the ALA315 oxygen approach is polar, not a hydrogen bond.
3604 B ADOPT Tetrazole is an acidic bioisostere; avoiding carboxylate conjugation is a concrete tentative aim, while ARG483/SER508 recognition must be re-established.
3605 B ADOPT Ester amidation and piperidine-to-piperazine conversion are separate changes; ethoxy packing is genuinely spent.
3606 B ADOPT Meta-amide to para-acid relocation changes ionisation and direction; the deleted amide nitrogen provides a direct edited-group anchor.
3607 B ADOPT Phenyl saturation accompanies CF3 removal; both must be described, and the ILE22/ALA9 contacts belong to departing fluorines.
3608 A ADOPT Both distal heteroatom changes are specified; no usable nonterminal changed-site row exists, justifying the conditional retained CYS38 anchor.
3609 B ADOPT N-methylation removes a donor but its A row is TRP491 packing; new methyl contacts remain unknown.
3610 A ADOPT Methyl-to-chlorine blocks a specific benzylic oxidation site while trading PHE70 packing.
3611 A ADOPT Methyl-to-phenol changes local polarity and aldehyde electronics; B's LYS122 pocket target adds mechanistic specificity the edit does not establish.
3612 B ADOPT Both new methyl vectors arise from PHE268-facing carbons, with no measured contacts assigned to the additions.
3613 A ADOPT Acrylamide saturation and tail truncation both occur; suspect CYS80 rows cannot establish covalency.
3614 B ADOPT Removing NH and methylene shortens the diamine tether; cofactor-only site rows require a conditional retained protein-packing constraint.
3615 A ADOPT Linker methylation creates configured geometry near ILE165 rather than demonstrating new packing.
3616 B ADOPT The contiguous thioethyl-guanidine extension can seek GLY28 recognition; its size and cyclohexyl group make a simple solubility assertion less compelling.
3617 B ADOPT Adamantane-to-leucine reduces rigid hydrophobic burden and introduces a defined centre; cage packing is real.
3618 B REWRITE Three edits are real, but the legal ASP175 neighbor citation should also be expressed in prose beside the chemically destroyed LYS68 charge pair.
3619 B ADOPT Acid-to-ethyl reduces charge at the explicit cost of two ARG214 salt-bridge rows.
3620 A ADOPT The deleted isoxazole nitrogen owns the ASN1823 backbone contact; piperazine stereochemistry is also removed.
3621 B ADOPT Para-CF3 to meta-methoxy changes vector and polarity; the old fluorine/TRP24 row is packing only.
3622 B REWRITE Acidic acylsulfonamide bioisosterism is plausible; add the real LYS68 citation with an honest fate-gap note rather than imply same-oxygen retention.
3623 A ADOPT Gem-dimethylation can bias the fused ring; its sole attachment carbon is uncontacted, so the nitrile/GLU63 constraint is justified.
3624 B ADOPT Adjacent chlorine relocation changes the ALA168 packing vector toward a plausible ILE149-facing region.
3625 B REJECT Nucleobase and phosphate-bridge exchange plus anomeric stereochemical difference cannot be assigned a medicinal design objective from this packet.
3626 A ADOPT Cap simplification and alpha stereoinversion are both recorded; no specific coherent aim is asserted for their combination.
3627 A ADOPT Adamantyl replacement and ethyl growth are distinct changes despite attachment-only mapping; the LEU94 boundary supports a shape-testing aim.
3628 A ADOPT Ring contraction plus NH-to-O replacement removes basic/donor functionality; no local changed-site protein row supports more than the retained covalent constraint.
3629 B ADOPT Iodine-to-methyl reduces heavy-halogen mass and trades the iodine's LEU124 packing without a guaranteed replacement contact.
3630 B ADOPT Fused benzene saturation is omitted by the mapper but correctly disclosed; the property interpretation is more coherent than a single-site pocket-growth story.
3631 B ADOPT Linker stereomethylation and pyridyl bromination both have their own measured boundaries.
3632 A ADOPT Isopentyl-to-ethyl spends VAL1827 packing while reducing flexible hydrophobic chain burden.
3633 B ADOPT Benzamide-to-sulfonamide and nitrile-to-fluorine redesign changes geometry and a measured LEU287/PHE377 recognition pattern.
3634 B REJECT Sugar hydroxylation, anomer inversion and phosphate extension constitute a nucleotide-state comparison, not a coherent medicinal optimisation.
3635 A ADOPT Hydroxyl replacement with methyl/carbamate and naphthol difluorination are both disclosed; GLY10 is usable, GLY12 is unverified.
3636 A ADOPT Sulfur-to-oxygen replacement removes an oxidation liability while the other arm independently loses an ether oxygen.
3637 B ADOPT Tether shortening and tetrahydropyran contraction both change scaffold presentation; PHE119/ILE168 are valid deleted tether anchors.
3638 A ADOPT Sulfur chemistry changes to acylated sulfonimidamide and the neighboring methyl disappears; THR266 contact is spent, with donor uncertainty respected.
3639 A ADOPT Indazole-to-benzodioxole removes a measured two-point polar motif; permeability is a plausible aim without claiming success.
3640 A ADOPT Fluorination has only a cofactor-facing growth row; a metabolic hypothesis and conditional ASN87 constraint avoid fabricated protein contacts.
3641 A REJECT Phosphoroselenoate nucleotide probe lacks a medicinal aim and edited metal geometry is unreliable; use the clean remote phosphate constraint.
3642 A ADOPT RDKit confirms fluorination alone; SER318 packing is the growth boundary and the room warning licenses no space assertion.
3643 B ADOPT Tail ring contraction, sulfonamide reconnection and sulfone introduction remodel the scaffold; specific solubility/conformation hypotheses remain conditional.
3644 B ADOPT Acid-bearing aryl deletion to methoxy spends both ARG476 charge contacts; the retained ether boundary does not preserve the whole arm.
3645 A ADOPT Fluorine-to-methoxy changes the TYR193-facing edge; the ether contact remains hypothetical.
3646 B ADOPT Aniline-to-azide plausibly installs a probe/synthetic handle; synthesis is the closest available taxonomy, with a clean retained THR198 anchor.
3647 B ADOPT Demethoxylation removes an O-demethylation liability while chlorine-to-methyl is a separate cap change.
3648 B ADOPT Para bromination is a packing aim toward GLU382 from the actual aryl boundary.
3649 A ADOPT Cyclohexanecarboxamide-to-acetamide removes ring packing against VAL113; no need to rely on distant retained contacts.
3650 B ADOPT N-linked triazole-to-C-linked thiazole removes two LYS68-facing nitrogens and changes attachment chemistry.
3651 A REJECT Different isoprenoid substrate skeleton and hydroxyl state lack a supported medicinal objective, though the HIS351 donor contact is citable.
3652 B REWRITE Esterification destroys charge and hydroxyl donation; both actual A-side polar rows should be cited with the chemical-fate exception explicit.
3653 B ADOPT Two truncations remove ethyl packing and poor-geometry methoxy proximity; neither is treated as a measured B improvement.
3654 B ADOPT Chlorine-to-nitrile and methoxy-to-tolyloxy both change the TYR193-facing edge and must be described together.
3655 B ADOPT Piperidinylmethyl-to-piperazinylethyl changes both ring heteroatoms and tether length; the departing carbon's ALA150 packing is correctly owned.
3656 A ADOPT Two-site methyl redistribution exchanges donor placement; A's property interpretation is preferable to claiming a LEU267-directed polar aim from packing.
3657 B REJECT Modified nucleotide-base chemistry can be described, but the packet does not establish a medicinal objective rather than substrate recognition.
3658 A ADOPT Graph reflection shows Br-to-F with Cl retained, not two independent halogen swaps; A correctly resolves the apparent traversal ambiguity.
3659 B ADOPT Difluorocarbon-to-N and anilino-to-phenoxy are independent chemistry changes; fluorine/LEU218 packing is genuinely spent.
3660 A ADOPT Methoxy addition and methyl relocation both occur; A names the positional shift and old uncontacted methyl explicitly.
3661 A REWRITE Physchem simplification is coherent, but an explicit ARG259 pocket aim must appear in intent_target and use pocket as a secondary kind.
3662 B ADOPT Chromone growth can seek HIS208-side reach; the existing aryl boundary contact does not belong to the new bicycle.
3663 A ADOPT Morpholine-to-substituted-piperazine changes basicity and spends ASN42 acceptor opportunity; the unrelated methyl/LYS122 covalent inconsistency is not rationalised.
3664 A ADOPT Dimethylphenyl branching creates unspecified chirality; the GLY664 boundary supports only an aim for the new aryl group.
3665 B REWRITE Homologation is correct, but call the measured region a junction rather than assigning uncertain mapped atom identity to an aryl carbon.
3666 A REJECT Substrate-like allyl truncation does not establish a specific medicinal objective; A's abstention is preferable to B's generic burden hypothesis.
3667 A ADOPT Dicyanopyridine-to-triazine replaces core carbons and deletes nitriles; ASN253 recognition is redistributed rather than retained.
3668 A ADOPT Both distal ring modifications are named; the departing chlorine's MET221 packing is a defensible anchor.
3669 A ADOPT New hydroxy-methylpiperidine has two new centres on a different scaffold; the inversion flag cannot establish atom-equivalent stereoinversion.
3670 B ADOPT Phenethyl homologation plus ortho fluorination changes two aspects of the tail, with GLY873 as the measured linker boundary.
3671 B ADOPT 2,3-to-2,6 fluorine redistribution changes the old PHE131 vector; THR200 is a destination aim rather than a measured new fluorine contact.
3672 A REJECT One-carbon isoprenoid substrate truncation provides a packing trade but no defensible specific medicinal objective.
3673 A REJECT Base oxidation is a nucleotide-state comparison with no medicinal aim; clean ARG323 phosphate contact avoids suspect/unverified manganese.
3674 A ADOPT Glycine-unit removal contracts the macrocycle by three ring atoms; untouched guanidine recognition is explicitly conditional on the new conformation.
3675 A ADOPT Quinazoline chlorination grows from the HIS905-facing aryl carbon; no measured chlorine interaction is asserted.
3676 B REWRITE Thiosemicarbazone-to-aldehyde may be precursor/probe chemistry; neither metabolic nor property benefit is specific enough to infer confidently.
3677 A ADOPT Pyridyl-to-chloro-sulfonamidophenyl replacement changes both ring identity and substitution; LEU380 packing is not upgraded to a pyridyl hydrogen bond.
3678 B ADOPT Pyrrolidine-to-N-methylpiperazine expands the ring and introduces nitrogen; GLU180 carbon packing is not a salt bridge.
3679 A ADOPT Deaza substitution removes an acceptor whose GLY55 geometry is poor; no supported hydrogen bond is claimed lost.
3680 A ADOPT Aromatic-to-tetrahydrofuranyl replacement spends TYR1189 polar contact and creates unspecified chirality, which A includes in prose.
3681 B ADOPT Alkoxy homologation and alcohol relocation with defined centres are both described and separately anchored.
3682 B ADOPT Fluorinated tail-to-isoxazole exchanges the LEU1826-facing surface for a new polar recognition hypothesis.
'''
D={}
for line in lines.strip().splitlines():
 n,l,v,why=line.split(' ',3); p='P00'+n; r=copy.deepcopy((A if l=='A' else B)[p]); r.update(verdict=v,why=why)
 r['intent']=r['reasoning'].split('. ')[0]+'.' if r['intent_source']=='inferred' else ''
 ta=set(re.findall(r'\b[A-Z]{2,3}\d+\b',A[p]['intent_target']));tb=set(re.findall(r'\b[A-Z]{2,3}\d+\b',B[p]['intent_target']))
 pa=set(re.findall(r'\b[A-Z]{2,3}\d+\b',A[p]['reasoning']));pb=set(re.findall(r'\b[A-Z]{2,3}\d+\b',B[p]['reasoning']))
 r['labellers_same_intent_target']=ta==tb;r['labellers_shared_prose_residue']=bool(pa&pb)
 r['disagreement']=f"Raw targets: A={', '.join(sorted(ta)) or 'empty'}; B={', '.join(sorted(tb)) or 'empty'}. "
 if A[p]['intent_source']!=B[p]['intent_source'] or A[p]['intent_kind']!=B[p]['intent_kind']: r['disagreement']+=f"A records {A[p]['intent_source']}/{A[p]['intent_kind'] or 'empty'}; B records {B[p]['intent_source']}/{B[p]['intent_kind'] or 'empty'}. "
 r['disagreement']+=f"{'Shared prose residues: '+', '.join(sorted(pa&pb)) if pa&pb else 'No shared named prose residue'}. Chair {'uses' if v=='ADOPT' else 'starts from'} {l}: {why}"
 # Own numerical graph audit; preserve only chemistry caveats after checking against page.
 r['notes']=r.get('notes','')+' Chair independent RDKit formula/rings/stereo/MCS audit: '+json.dumps(G[p],separators=(',',':'))+'.'
 D[p]=r
assert set(D)==set(ids)
D[ids[0]]['notes']='Chair contract v10; body sha256 ef1dc3588630 (separator blank line excluded). Kept MOVED atoms use at_edit_site; removed CHANGED atoms use spent, including mapper-labelled old atoms of relocation. '+D[ids[0]]['notes']
# Corrections and merged sentences, decided against the packets above.
r=D['P003618'];r['reasoning']="Three sites change: acid becomes amide, the core ether becomes amine, and distal chlorine and trifluoromethoxy exchange positions, plausibly balancing charge and polar recognition. Amidation spends the acid head's 2.72 Å LYS68 salt bridge and replaces the hydroxyl responsible for A's 2.84 Å ASP175 contact, while the other edits add independent geometric variables."
r['notes']+=' O1 charge-pair chemistry is destroyed despite omission from site_of_change; legal neighboring O citation anchors the headgroup, as allowed by Known Defect 2.'
r=D['P003622'];r['contacts_cited'].append({'ligand_atom':'O1','partner':'LYS68.NZ','distance_A':2.87,'fate':'spent'});r['notes']+=' Chemical-fate exception: O1 is not mapped in site_of_change, but its original carboxylate charge chemistry is replaced; spent reports this rather than falsely claiming retained same-oxygen ion pairing. Expect checker site-membership finding.'
r=D['P003652'];r['contacts_cited'].append({'ligand_atom':'O25','partner':'ARG483.NH1','distance_A':2.75,'fate':'spent'});r['notes']+=' Chemical-fate exception: O25 is kept outside site_of_change but esterification destroys its carboxylate charge pair. Expect checker site-membership finding; retained would be chemically false.'
r=D['P003661'];r['intent_kind_secondary']='pocket';r['intent_target']='ARG259';r['notes']+=' Prose ARG259 aim recorded explicitly in target; primary aim remains polar-arm simplification.'
r=D['P003665'];r['reasoning']="Inserting methylene between the central aryl ring and benzylamide could decouple the carbonyl from the ring and redirect the dimethoxybenzyl arm toward PHE202. A's mapped junction packs against GLY200, so homologation changes a measured connecting surface and flexibility; preservation of the amide's recognition geometry remains a constraint."
r=D['P003676'];r.update(intent_source='none',intent_kind='',intent_target='',intent='');r['reasoning']="Replacing the thiosemicarbazone with aldehyde and adding aryl fluorine changes two recognition elements, but the chemistry does not identify a specific medicinal objective rather than a precursor or probe comparison. The removed hydrazinic NH hydrogen-bonds to MET98 at 2.94 Å in A, so the carbonyl replacement trades a measured donor anchor."
r['disagreement']+=' Neither proposed objective is sufficiently specific; chair abstains from intent while preserving the supported structural trade.'
# Remove stale or contradictory raw notes, and keep only evidence-audited clarifications.
r=D['P003658'];r['notes']='Graph symmetry permits Br-to-F with original chlorine conserved; no independent chlorine relocation is established. A is right; B prose agrees, but its note incorrectly claims an omitted Cl-to-F change. '+json.dumps(G['P003658'])
# Derived intent text must match final prose on rewrites.
for p,r in D.items():
 if r['verdict']=='REWRITE' and r['intent_source']=='inferred':r['intent']=r['reasoning'].split('. ')[0]+'.'
 if p=='P003598':r['notes']+=' Chair REJECT: generated non-aromatic central ring topology, not a medicinal explanation of impossible rings.'
 assert len(r['reasoning'].split())<=70,(p,len(r['reasoning'].split()))
pathlib.Path('diagnostic/chair_draft.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
print('Draft',len(D))
# Both raw readings mis-pair the two terminal aryl substitutions here.
r=D['P003654'];r['verdict']='REWRITE';r['changed_group']='Para methoxy to nitrile and meta chlorine to ortho-tolyloxy on the uracil-linked phenyl';r['reasoning']="Replacing the para methoxy with nitrile and the meta chlorine with ortho-tolyloxy redesigns two vectors on the uracil-linked phenyl, plausibly seeking polar recognition and broader packing near TYR193. A's chlorine and departing methoxy methyl pack against TYR193, so both measured surfaces are exchanged; neither new substituent has a measured contact."
r['why']='Both raw readers identify the added groups but pair them with the wrong departing substituents; positions relative to the uracil attachment establish para OMe-to-CN and meta Cl-to-O-tolyl.'
r['disagreement']+=' Both raw change descriptions are wrong in the same way: chlorine is replaced by tolyloxy, and para methoxy by nitrile, as established by the substituted-ring graph.'
r['notes']='Independent substituted-ring graph comparison anchored at the uracil bond corrects both raw interpretations; ortho methoxy is preserved, para methoxy becomes nitrile, meta chlorine becomes tolyloxy. The two departing-group TYR193 rows remain valid. '+json.dumps(G['P003654'])
r=D['P003661'];r.update(intent_kind='pocket',intent_kind_secondary='physchem');r['reasoning']="Replacing the aminomethyltriazole terminus with methylamine simplifies one polar arm, while para bromination of the benzyl ring plausibly tests packing toward ARG259. The deleted triazole carbon packs against HIS119 in A, so the two-site redesign trades a measured terminal surface while exploring a separate aryl vector whose added bromine has no measured contact."
r['why']='Two sites are changed; ARG259-facing bromination supports a pocket aim, while polar-arm simplification alone does not establish a specific solubility benefit.'
for p,r in D.items():
 if r['verdict']=='REWRITE' and r['intent_source']=='inferred':r['intent']=r['reasoning'].split('. ')[0]+'.'
 assert len(r['reasoning'].split())<=70
pathlib.Path('diagnostic/chair_draft.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
# Preserve honest neighboring-anchor handling of the known fate gap rather than
# introduce an unnecessary site-membership failure or overstate acylsulfonamide charge loss.
for p in ['P003622','P003652']:
 old=B[p]
 for field in ['reasoning','changed_group','intent_source','intent_kind','intent_target','contacts_cited']:
  D[p][field]=copy.deepcopy(old[field])
 D[p]['verdict']='ADOPT'
 D[p]['intent']=old['reasoning'].split('. ')[0]+'.'
 D[p]['notes']=old['notes']+' Chair independently confirms the neighboring headgroup citation and the known chemical-fate gap; the original ionic geometry is described without falsely labelling its atom retained. '+json.dumps(G[p])
D['P003622']['why']='The acylsulfonamide is an acidic bioisostere, not simple neutralisation; B gives a specific conjugation-metabolism hypothesis and correctly uses the legal neighboring ASP175 anchor.'
D['P003652']['why']='Methyl esterification destroys hydroxyl donation and carboxylate charge pairing; B correctly reports both in prose and cites the legal edited hydroxyl oxygen, explaining the unmapped charge-contact gap.'
for p in ['P003622','P003652']:
 D[p]['disagreement']+=' Final chair adopts B as written; the neighboring citation is appropriate for the known audit-vocabulary gap.'
pathlib.Path('diagnostic/chair_draft.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
