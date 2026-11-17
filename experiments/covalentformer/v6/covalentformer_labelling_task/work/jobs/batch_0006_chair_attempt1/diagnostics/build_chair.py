import json,re,pathlib,copy
ids=json.load(open('pair_ids.json')); A=json.load(open('label_out/raw/batch_0006_labA.json')); B=json.load(open('label_out/raw/batch_0006_labB.json')); rd=json.load(open('diagnostics/rdkit.json'))
# Each choice follows independent review of the packet and molecular graph.
choices='''
578 B Local HIS905 packing is the firmer aim; A's oxidation hypothesis is possible but less specifically motivated.
579 B Both correctly identify the heterocycle exchange and permissive lysine-donor contact; B distinguishes the new geometry more clearly.
580 A Both identify both methylations; A correctly treats the incompatible ARG356 approach as an edit-site contact rather than a destroyed hydrogen bond.
581 B Both identify linker contraction and distal growth; B states the solubility objective more clearly without implying atom migration is measured.
582 B Both correctly describe the two independent linker replacements and the sulfur-owned ILE38 packing trade.
583 B Both identify the fused cyclopropane and methyl; B gives a defensible conformational objective tied to both edited carbons.
584 A Both identify the terminal ring exchange; A avoids overinterpreting the second-chain contact as a biological feature.
585 B Both correctly identify selenium-to-oxygen exchange and use only the reliable GLN115 packing row.
586 A Both identify removal of two methyls and addition of bromine; A covers both local packing sites without an unnecessary remote anchor.
587 B Both identify linker demethylation, stereocentre loss and bromopyridyl replacement; B correctly avoids assigning new nitrogen contacts.
588 B Both correctly use the N-methyl carbon as a growth boundary rather than attributing its VAL27 contact to new methyls.
589 A A offers a plausible donor/acceptor aim toward nearby polar residues; B's polar-recognition aim is less well motivated by PRO417 alone.
590 A Both identify donor deletion; A uses the neighboring protein boundary and avoids relying on the cofactor row.
591 A Both identify saturation and aromatic redesign; A's reduced electrophilic reactivity objective is better motivated than a compulsory packing aim.
592 B Both correctly identify removal of a benzylic oxidation site and the methyl-owned PHE268 trade.
593 A A appropriately abstains from a common aim; B's added-donation description does not identify a clear property objective and misattributes the morpholine oxygen to phenol.
594 A Both recognize hydroxypyridine tautomerism; hydration is more defensible than assigning a biological role to the second-chain glutamate.
595 A A's metabolic/torsional hypothesis and predicted core anchor survive; B relies on a cofactor-facing boundary that need not carry the rationale.
596 A Both correctly identify ethyl-to-propyl growth at the TYR125-contacted alkyl carbon; the shorter reading covers the essential local trade.
597 A Both describe gem-dimethylation; removal of one stereochemical distinction gives A a specific synthesis objective beyond B's packing tolerance test.
598 B Both correctly infer an ionizable solubility handle and use a retained anchor because the terminal growth carbon is uncontacted.
599 A Both correctly describe morpholine contraction and removal of its ether; both protein packing anchors belong to the changed appendage.
600 A Both identify guanidine-to-methylene-piperazine exchange; A appropriately qualifies ionization rather than treating guanidinium charge as measured.
601 A Both correctly identify ortho methoxy addition and distinguish GLN15 attachment-site packing from new oxygen recognition.
602 B Both identify the saturated ether-ring replacement; B explicitly includes the newly unspecified stereocentre and qualifies the rotatable tyrosine donor.
603 B Both recognize meta-to-para CF3 relocation; both correctly use legal neighboring ring anchors because the actual CF3 is omitted by the mapper.
604 B Both support methoxy growth from the PRO85-contacted phenyl carbon; neither establishes a new ether hydrogen bond.
605 A Both identify N-methylation; A correctly keeps the incompatible approach as an edit-site contact rather than claiming a spent validated interaction.
606 B Both identify alpha methylation and unspecified stereochemistry; the PHE268 row belongs to the parent methylene.
607 A Both identify OH-to-SH exchange; A's polar wording handles histidine-state uncertainty without assuming an epimerization from CIP changes.
608 B Both identify chlorobenzyl-to-cyclopentylmethyl replacement; B includes changed ring packing as well as the deleted chlorine contact.
609 A Both correctly describe hydroxyl-to-pyrazolyl replacement and the original phenol-owned GLU26 trade.
610 A Both infer local complementarity along VAL295 and correctly distinguish the parent aryl carbon from added methoxy.
611 B Both identify ring contraction plus methylene spacing; B's TYR580 target is more directly supported than adding ARG489 to the aim.
612 A Both identify demethylation at an uncontacted methyl; A avoids overstating a solubility outcome or a fixed ASN donor orientation.
613 A Both correctly identify terminal phenyl methoxy growth and the GLY132 boundary, without asserting a canonical metal binding site.
614 B Both identify hydroxyethylation at uncontacted ring NH; B appropriately qualifies the rotatable ARG313 donor.
615 A Both identify methyl-to-methoxy exchange; A frames complementarity rather than suggesting acceptor-to-carboxylate hydrogen bonding.
616 B Both correctly identify acid amidation and the polar extension while preserving boron chemistry only as a constraint.
617 B Both identify spirocyclobutane opening and the ASN42 packing trade; both retain the unchanged warhead chemistry without reversing direction.
618 B Both recognize a scaffold/attachment redesign; B more directly ties the acceptor redistribution to the existing ASN367/ASN363 recognition edge.
619 B Both identify stereodefined alpha methylation; B uses the acid-region LEU110 packing rather than A's more distant fluorene anchor.
620 B B correctly locates the substituted hydroxyl on the second sugar; A incorrectly uses ribose O2-prime. Neither fully resolves the stereo flag against the graph.
621 A Both identify sulfonylation; A describes the original amino contact as polar and does not assume added sulfonyl acceptors favor a carboxylate.
622 B Both identify linker homologation and the unchanged CYS38-directed chemistry; B's target captures the electrophile-positioning objective directly.
623 B Both identify both remote edits; B ties the conformational objective to the indanyl carbon actually contacting TYR24.
624 B Both identify functional-group replacement plus relocation; B supplies a specific exploratory polar-vector aim rather than an unspecified hydration claim.
625 B Both recognize annulation and acceptor relocation; both anchor only on A's original pyridyl edge against TRP128.
626 B Both correctly identify the positional and functional-group exchange and its sulfonyl-oxygen-owned backbone hydrogen bond.
627 A Both identify dimethylamino-to-piperidino; A avoids B's incorrect donor-incompatible description of an acceptor/acceptor row.
628 B Both identify the new vicinal diol and stereocentre; B avoids marking the locally reoriented original alcohol as an undisturbed retained anchor.
629 B Both identify methyl relocation rather than deletion; B does not imply unchanged ring placement after a torsional edit.
630 B Both identify stereodefined ring methylation; the GLN73 contact belongs to the original ring carbon, not the added methyl.
631 A Both identify alkoxy contraction; A's reduced hydrophobic burden is more direct than B's speculative cyclopropyl metabolic liability.
632 A A correctly notices altered acceptor chemistry at mapped N4; B's edit-site fate understates the replacement of that acceptor environment.
633 B Both identify two remote replacements and the additional stereocentre; both use real removed-group packing anchors.
634 A Both identify ortho chlorination; A gives a non-pocket aim and an expected protein anchor without building on the cofactor row.
635 A Both infer a solubility handle; A explicitly allows perturbation of the adjacent amino hydrogen bond rather than treating its geometry as fixed.
636 B Both identify both fluorination sites; B correctly states that the new cyclohexyl site is uncontacted and respects the room caveat.
637 B Both identify a coherent adamantane cage substitution; both correctly keep expanded packing prospective and cite the removed tert-butyl carbons.
638 B Both identify flexible polar-tail replacement and removed indanyl packing; neither relies on the suspect metal rows.
639 B Both identify aza substitution and linker contraction; B explicitly cites the affected terminal-carbonyl contact and qualifies its geometry.
640 B Both correctly identify removal of the phenylene linker and the resulting basicity change; B's named ring contacts belong to the deleted phenyl.
641 B Both correctly identify deamination and absence of a typed amino hydrogen bond; permeability is a plausible non-pocket objective.
642 B Both identify fluorosulfate relocation and pyridyl replacement; B correctly treats the old sulfur-link geometry as spent, despite the mapper attachment role.
643 B Both identify pyrazole N-methylation; B explicitly explains why the packet's acceptor typing cannot securely characterize the edited NH.
644 B Both infer a polar ether-tail objective; B uses reliable ring packing instead of relying on the chemically questionable indole-acceptor typing.
645 B Both identify pyridyl-nitrogen relocation and the mapper omission; both avoid claiming loss or gain of a pyridine hydrogen bond.
646 B B addresses the stereo-dependent amino contact directly; A's remote retained anchor is legal but omits the strongest relevant citation.
647 B Both identify hydroxyl and cyclopropyl growth with a new stereocentre; B links the better-supported local shape experiment to the azetidine boundary.
648 A Both identify NH deletion and ring contraction; A provides the relevant interchain hydrogen-bond trade without an unnecessary remote covalent citation.
649 B Both identify alcohol deletion and the SER232 opportunity; metabolism and permeability are both plausible objectives rather than incompatible readings.
650 A Both correctly identify the covalent-row/SMILES inconsistency and flag a genuine direction conflict; neither supports a secure design sequence.
651 B Both correctly withhold intent for a nucleotide base comparison; B notices multiple sugar changes, but the final account should identify their positions.
652 B Both infer an ionizable solubility appendage at an uncontacted carbon; the retained GLU26 opportunity is appropriately prospective.
653 B Both identify the topology rearrangement, but neither establishes a sufficiently specific purpose beyond changing amide presentation.
654 A Both identify the multi-site fluorination and arm relocation; A supplies a protein anchor while B's only changed-site anchor is cofactor-owned.
655 B Both correctly identify N-allyl growth from the PHE45-contacted methyl and keep new-alkene packing hypothetical.
656 A Both identify the ring redesign and linkage exchange; A groups the scaffold replacement coherently and includes the unchanged covalent chemistry only as a constraint.
657 B Both correctly identify the methoxyacetyl cap and hydration objective; the ARG415 packing belongs to the parent acetyl carbon.
658 B Both infer a terminal solubility handle at uncontacted atoms; the structures preserve sugar configurations despite reordered stereo labels.
659 B Both correctly withhold medicinal intent for the cofactor-linked substrate species and identify oxidation plus stereochemical inversion.
660 B Both identify cyclic basic-head replacement; B's charge-recognition aim toward GLU1820 is directly anchored by the original salt bridge.
661 A A appropriately abstains from a common aim for three simultaneous changes; B's preorganization hypothesis is plausible but not established by these tables.
662 A Both identify ester-to-ether reduction; A acknowledges ambiguous oxygen ownership instead of asserting the atom name itself proves carbonyl ownership.
663 A A's hydration objective is plausible; B's retained ARG126 anchor does not itself establish a purpose for remote methoxy addition.
664 B Both identify cyclohexyl contraction; B names genuine removed-ring contacts and excludes the terminal peptide as an anchor.
665 A A's permeability hypothesis is plausible; B's reduced amine metabolism is less directly inferable since N-methylation also introduces an oxidation site.
666 A Both identify phenethoxy growth; A keeps the target local to the actual PRO83 attachment-site row.
667 A Both correctly avoid using the uncertain growth-site row and use a separate reliable core anchor for the metabolic aim.
668 B B offers the specific biochemical objective of preventing 5-prime phosphorylation; both correctly state the hydroxyl-owned TYR6930 trade.
669 B Both correctly describe cyclopropyl growth from the ALA126-contacted phenyl carbon without assigning the parent contact to new atoms.
670 B Both correctly infer an exploratory nitrile acceptor vector toward GLN589 while keeping A's carbon packing distinct.
671 A Both identify aromatic fluorination and a plausible oxidation-blocking objective at the ILE146-contacted boundary.
672 B Both identify basic diazepane replacement; both correctly avoid converting parent amino packing into a new diamine ionic interaction.
673 B Both identify amination and chiral fluorinated-arm replacement; B's SER578 donor aim is supported as an aim, not an observation.
674 B Both identify both substituent and positional change; both correctly use a neighboring aryl anchor because the deleted methyl has no row.
675 B Both identify ring expansion and fluorination; B makes clear that metabolic blocking concerns the newly inserted aliphatic position.
676 B Both identify hydroxylation and two new stereocentres; B's polar-vector aim is supported prospectively by the ARG481 neighborhood.
677 A Both correctly identify phenol methylation and conjugation blocking; packing remains an edit-site anchor despite donor removal.
678 B Both correctly identify linker homologation; B distinguishes spacing as the objective and MET163 as the measured boundary constraint.
679 A Both identify tosyl contraction and a plausible solubility objective; their different GLN189 ring anchors are independently valid.
680 B Both correctly identify amino growth and the prospective ASP422 donor-recognition aim from a carbon packing boundary.
681 B Both identify sulfonamide-to-carbamate exchange; B connects the NH geometry constraint to the correctly owned GLU199 contact.
682 A Both identify substituent relocation and inversion; A offers a specific local-presentation aim and excludes suspect LYS12 entirely.
683 A Both identify CF3-to-OH exchange; hydration is a specific non-pocket objective and the original fluorine contacts remain packing only.
684 B Both identify linker homologation and preserved polyol configuration; B treats altered phenyl reach as an aim rather than a measured outcome.
685 A Both identify ortho chlorine removal and para methyl addition; A names the ARG188-side redesign without crediting the new methyl with the old chlorine contact.
686 A Both correctly identify chalcogen exchange; A anchors solely on reliable selenium packing and does not build on suspect ILE158.
687 A Both identify hydroxyethyl-to-propyl exchange; permeability is more directly motivated than choosing a particular alcohol-conjugation liability.
688 B Both correctly withhold an aim, but substrate identity is not established merely by FAD proximity; the topology comparison can still be described with the alcohol constraint.
689 A Both identify bridge replacement without reversing order; A correctly cautions that phosphate stereo notation alone does not prove a stable new centre.
690 B Both identify deletion of an entirely uncontacted arm; both use the retained pyrrole anchor for a plausible permeability objective.
691 B B correctly includes pyrazole attachment relocation as well as NH insertion and methyl growth; A omits that positional change.
692 B Both identify functional-group relocation and the absence of an inherited salt bridge; the oxygen citation reports A's old packing only.
'''
sel={}; reviews={}
for line in choices.strip().splitlines():
 n,s,why=line.split(' ',2);k='P'+n.zfill(6);sel[k]=s;reviews[k]=why
assert set(sel)==set(ids)
result={}
res=lambda s:set(re.findall(r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+',s))
for k in ids:
 d=copy.deepcopy((A if sel[k]=='A' else B)[k]);data=rd[k];packet=pathlib.Path('packets',k+'.txt').read_text()
 d['pair_id']=k;d['analogue_smiles']=re.search(r'^analogue SMILES: (.+)$',packet,re.M).group(1)
 d['verdict']='ADOPT';d['why']='The selected reading correctly describes the molecular edit and an A-side pocket constraint. '+reviews[k]
 fields=[]
 for f in ['intent_source','intent_kind','intent_target']:
  if A[k].get(f,'')!=B[k].get(f,''):fields.append(f+': A='+str(A[k].get(f,''))+'; B='+str(B[k].get(f,'')))
 d['disagreement']=('Raw fields differ ('+' | '.join(fields)+'). ' if fields else 'Raw intent fields agree. ')+reviews[k]
 d['labellers_same_intent_target']=res(A[k].get('intent_target',''))==res(B[k].get('intent_target',''))
 d['labellers_shared_prose_residue']=bool(res(A[k]['reasoning'])&res(B[k]['reasoning']))
 d['intent']=d['reasoning'].split('. ')[0]+'.' if d['intent_source']=='inferred' else ''
 d['notes']='Independent chair RDKit graph/MCS review: '+ ' -> '.join(data['formula'])+'; ring sizes '+str([[len(r) for r in rings] for rings in data['rings']])+'; stereocentres '+str(data['stereo'])+'; ring-constrained exact-bond MCS '+str(data['mcs_atoms'])+' atoms'+(' (time-limited)' if data['timeout'] else '')+'. '
 result[k]=d
# Diagnostic draft only. Final output is saved after all substantive review.
pathlib.Path('diagnostics/chair_draft.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
