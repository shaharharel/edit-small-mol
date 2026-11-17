import copy,json,re,hashlib
from pathlib import Path
A=json.loads(Path('label_out/raw/batch_0007_labA.json').read_text())
B=json.loads(Path('label_out/raw/batch_0007_labB.json').read_text())
ids=json.loads(Path('pair_ids.json').read_text())
diag=json.loads(Path('rdkit_diagnostics.json').read_text())
# Each choice is an independent page-level adjudication; R marks a pair rejection.
choices='''
693 B R Natural nucleotide identity comparison; both correctly abstain from medicinal intent and cite the departing amino packing.
694 B A Both identify the two core changes; B gives the specific permeability objective supported by donor removal.
695 B A Both identify ring contraction and cyclopropane fusion; B names ASN107 as the preorganisation target and avoids treating rotatable donor geometry as fixed.
696 B A Both correctly anchor chlorine replacement on chain-P TRP73; B states the packing aim directly.
697 A A Both recognise the ester-to-lactam redesign; A more clearly presents ester stability as an inference rather than an established outcome.
698 B A A suggests a local size probe; B's removal of a benzylic oxidation site is a plausible distinct metabolic objective, with the same HIS905 cost.
699 B A Both identify the lost amino donor; B supplies a specific permeability objective rather than merely testing methyl substitution.
700 A A Both correctly describe cyano-to-methoxy and LEU218 packing; A keeps the new ether geometry explicitly unmeasured.
701 B A Both correctly distinguish the measured N-methyl growth point from prospective ethyl reach toward GLU203.
702 B A Both recognise the ether regioisomer and mapper's carbon-only MOVED set; B supplies an ARG367-directed aim, not a measured ether interaction.
703 B A Both recognise morpholine expansion and the lost ASN42 oxygen contact; solubility is a plausible aim for the added basic centre.
704 B A A proposes a dispensability test; B identifies donor restoration and simplification, but the objective needs a specific physical-property referent.
705 B R Both correctly abstain on medicinal intent; B more precisely identifies alkyne reduction, ring unsaturation relocation and new ring stereochemistry.
706 B A Both use LEU698 as an aim and cite the actual terminal alkyne carbon, without assigning its row to chlorine.
707 B A Both correctly infer a solubility objective and distinguish the aromatic attachment carbon from the newly added polar ring.
708 B A Both identify ketone-to-phenethylbenzamide connectivity; the GLN277 contact belongs to the original aryl boundary, not the new linker.
709 B A Both identify position, amide reversal and defluorination; B's physical-property objective needs to specify the intended property rather than burden alone.
710 B A Both correctly identify guanidine-to-piperazine and the TRP1816 packing cost; ionisation and permeability are plausible aims.
711 B A Both correctly describe CF3-to-chlorine; B captures the distributed PHE268/ILE291 packing surface with two actual fluorine rows.
712 B A Both correctly describe ortho chlorination as a torsion and packing probe; ALA213 contacts the kept aryl carbon.
713 B A Both correctly identify 23-to-22-member macrocycle contraction and no contact at C26; B names the ASP129 recognition that preorganisation must preserve.
714 A A A favours solubility and B benzylic metabolic stability; both are plausible, and A makes the oxygen-for-carbon property trade clearer.
715 B A Both correctly identify hydroxylation on the carboxylate-side benzyl arm and prospective ASP323 recognition.
716 B A Both describe ring expansion and tether extension; the ASP108 row belongs to A's ring carbon, not B's new basic nitrogen.
717 B A Both identify imide expansion and aromatic-to-basic ring replacement; B correctly treats them as two changes and gives a solubility aim.
718 B A A proposes an acidic-face polar probe; B's aromatic oxidation-blocking objective avoids suggesting favourable nitrile-ASP recognition.
719 B A A proposes conformational bias toward HIS41; B additionally identifies a plausible N-debenzylation soft spot and the unassigned new centre.
720 B A Both find two changes despite the incomplete map; B gives the alcohol-vector aim against ASP30 while citing the removed indane methylene.
721 A A Both identify meta ethoxy-to-para phenol, not simple deethylation; the physical-property objective needs a specific solubility referent.
722 B A Both identify the uncontacted proline methylene and conditional retained anchor; B names SER602 as the geometry the contracted appendage must preserve.
723 B A Both identify ring contraction and O-to-NH replacement; B correctly foregrounds loss of the basic piperidine nitrogen and uses the legal retained ASN42 anchor.
724 B A Both identify tether and ring expansion; B's aqueous-handling objective is appropriate, without borrowing heme contacts for new atoms.
725 B A Both correctly use ALA255 as an aromatic chlorination aim and the kept carbon as the anchor.
726 B A Both correctly identify two distant changes and the LYS134 salt-bridge cost of amidation; suspect manganese rows are unnecessary.
727 A R A correctly abstains on deliberate intent; B describes conjugative metabolism but that process is not evidence of a design aim for this acyl glucuronide.
728 B A Both recognise annulation rather than literal two-carbon deletion; B names the ketone's ASN1873 recognition as the preorganisation aim.
729 B R Both abstain on a medicinal aim in this substrate-like comparison; flavin adjacency supplies no amino-acid target for iodine.
730 B A Both identify phenol-to-pyridyl and the represented core tautomer change; B's phenolic-conjugation objective is specific and plausible.
731 B A Both correctly distinguish the original ALA160 amine placement from the longer-chain amine's prospective geometry.
732 B A Both correctly identify CF3 growth at a clean LEU145-facing pyrrole carbon; neither uses the uncertain iodine row.
733 B A Both correctly describe chlorine as a packing/torsion probe against ARG647's aliphatic surface, using the clean row.
734 B A Both correctly describe fluorine deletion plus benzene annulation; B's additional PHE49 aim is nameable but remains prospective.
735 A A Both identify two peripheral changes; A avoids B's unnecessary atom-to-end attribution, but needs a specific property objective.
736 B A Both recognise para chlorine-to-meta methylthio, including the changed position; PHE320 is an aim, not a measured B contact.
737 A A A's oxidative-soft-spot objective is chemically plausible; B's PHE16 aim is also nameable but less directly supported at the uncontacted growth carbon.
738 B A Both identify deaza substitution as well as phenyl growth; B includes TYR167 in prose and correctly spends the ARG238 ring-N contact.
739 A A A is right that phenol remains; B incorrectly calls the phenol's THR150 row a removed-acid contact, despite its valid distance.
740 B A Both identify the combined redesign; A additionally identifies the LYS68 ionic loss omitted by B, so the final reasoning should retain that chemistry.
741 B A Both correctly identify new unassigned stereochemistry and a PRO287 packing aim at the kept carbon.
742 B A Both identify amide-to-acid and dechlorination; B cites measured costs at both arms without using suspect manganese.
743 B A Both identify deamination and side-chain phenyl growth; the pyridine linkage also changes position and must be disclosed.
744 B A B is right on substitution positions: ortho methyl becomes fluorine, with another ortho fluorine and separate methoxy addition; A incorrectly places methoxy at the old methyl site.
745 B A Both identify piperidine-to-ethoxy; B describes basicity removal but the objective needs a specific permeability referent.
746 B A Both find Br-to-CF3 relocation and core inversion; B's TYR106 presentation aim is supported by the clean aryl rows.
747 B A Both exclude terminal VAL595 and use retained ASN42; A's synthetic simplification is the specific inferable objective, while lower burden alone is underspecified.
748 B A Both identify alpha ethyl branching and the new unassigned centre; B correctly calls the resulting group hexan-3-yl.
749 A A Both identify both arm changes; A avoids B's extra assertion about which removed carbon belongs to which arm and should specify aqueous solubility as the objective.
750 B A B is right that one amide donor remains; A's reduction in donor count is incorrect for primary-to-secondary amide N-methylation.
751 B A B correctly places added bromine para to the benzyl linker; A calls it meta, which disagrees with B's SMILES.
752 B A Both identify acidic tetrazole-to-neutral N-methylamide and the LEU380 surface cost without claiming a tetrazole ion pair.
753 B A Both infer solubility; A's GLU902 ion-pair possibility is an additional pocket aim and should not be silently mixed into an empty target field.
754 B A Both identify valine/alanine-to-leucine/leucine; B includes real boundaries at both sites and distinguishes existing carbon packing from added-carbon aims.
755 B R Both correctly abstain for this hydroxytryptophan comparison; heme-facing growth supplies no measured new protein contact or clear medicinal aim.
756 A A Both identify terminal amide replacement and OCF3 relocation; A specifies permeability and keeps the MET225 polar cost separate from new chlorine.
757 B A A suggests a dispensability test; B gives the specific O-dealkylation objective and the measured packing costs of both methoxy atoms.
758 B A Both identify the linker redesign but their attribution of the N2 row to the departing amide is unsupported; the nitrile is chemically retained and the map needs caution.
759 A A Both recognise C-aryl thiazole-to-N-aryl pyrazoline and incompatible sulfur/oxygen proximity; B's sulfur-oxidation objective is less compelling for aromatic thiazole.
760 B A Both correctly identify catechol-to-quinoline and a plausible catechol metabolic liability; B captures both departing oxygen surfaces.
761 A A Both identify methyl fluorination and thioether annulation; A keeps the sulfur attribution clear and the metabolic aims conditional.
762 B A Both correctly identify coupled gem-difluorocarbon removal and cyclohexane-to-cyclopentane contraction; B cites both LEU218-facing fluorines.
763 B A Both identify tether contraction and NH-to-O exchange; B explicitly avoids assuming unchanged cysteine geometry after tether movement.
764 A A Both describe the same methyl addition; A's PHE202 packing/torsion aim is more immediate than B's speculative aromatic oxidation objective.
765 B A Both justify a retained covalent anchor because the N-methyl growth point has no contact; ether addition plausibly changes aqueous handling.
766 B A Both identify alkyl homologation plus indane opening and opposite alcohol presentation; B gives the ASP30-directed aim missing from A's target field.
767 A A Both identify core ring removal and lost LEU218 methyl packing; A supplies the specific synthetic-simplification objective.
768 B A Both identify cyclisation and amide NH removal; B uses the strongest real edited hydroxyl anchor to GLU444 rather than a weaker remote chain row.
769 B A Both identify all three changed regions; B gives an ASP86-directed polar-vector objective while preserving the multi-site qualification.
770 A A Both identify N-methyl-to-cyclopropyl; A's local TYR1189 shape probe is more immediate than B's speculative metabolic benefit.
771 A A Both justify a retained anchor because the whole edited sulfone is uncontacted; A uses the measured sugar polar contact and a specific permeability aim.
772 B A Both identify silyl-cap contraction; B describes packing at LEU440 and VAL262 without assuming the cap is merely a protecting group.
773 B A Both correctly identify ortho methoxy-to-meta chlorine; B records both measured methoxy packing contributions without calling either a hydrogen bond.
774 B A Both identify tether contraction, ether redistribution and alkene geometry change; B names LYS121 as the recognition the macrocycle must re-present.
775 B A Both correctly identify nitrile-to-methylsulfone at the same aligned aryl position; B states a specific solubility aim.
776 A A Both identify bromophenyl-to-thienyl; A's GLN15-directed shape test is anchored directly on the departing bromine.
777 B R B correctly abstains for a natural nucleoside/nucleotide comparison; A's ARG425 aim is possible but not a defensible medicinal intent from this page.
778 B R Both abstain on this nucleotide/cofactor comparison; phosphate stereodescriptors do not independently establish a physical inversion at equivalent oxygens.
779 B A Both identify NH-to-O and tether homologation; B carefully assigns ASN42 packing to the original boundary carbon rather than the inserted methylene.
780 B A Both correctly identify bromination of the piperidine-linked indole and distinguish GLU902-facing carbon packing from a new-halogen aim.
781 B A Both identify aromatic contraction and methoxy removal; B's O-dealkylation objective is specific and the LYS160 oxygen contact is a genuine cost.
782 B A Both identify ring C-to-NH and tether homologation; solubility is plausible and ILE168 belongs to A's tether carbon.
783 B A Both correctly identify indazole-to-difluorophenyl and spend the fixed-donor ARG1227 contact on the removed ring acceptor.
784 B A Both identify ring opening to stereodefined sec-butyl; B gives the distributed ILE146/TRP81 packing aim and costs.
785 A A Both correctly use retained anchors because all mapped sites are uncontacted; A uses the measured covalent row without assigning it to the new ether.
786 B A Both correctly distinguish the N-regioisomer from the other piperazine analogue; B uses the edited triazole's actual ARG144 polar anchor.
787 B A Both identify exocyclic deamination; B gives a specific permeability objective and conservatively describes the rotatable-donor contact.
788 B A Both identify two distant changes; B anchors each with a real departed atom and does not promise improved accommodation.
789 B A Both identify side-chain acid amidation and conservatively describe the SER83 polar cost; the pyrimidine tautomer representation also needs explicit mention.
790 B A Both identify aromatic spacer insertion; B supplies a CYS186-directed shape aim, though terminal-amine MET190 geometry remains a separate reorganisation risk.
791 A A Both identify methoxy removal, diortho halogenation and core inversion; A's O-dealkylation objective is specific and does not treat the core pose as retained.
792 B A Both identify carbonyl/amide insertion and tether extension; B supplies a THR77-directed imidazole aim and cites the moved nitrogen legally.
793 B A Both identify two arm redesigns; B is right that C17 is on the removed amide arm, while A incorrectly implies its contact belongs to the methylene replaced by sulfur.
794 A A Both identify two changes; A's O-demethylation objective is specific, whereas B's new aromatic reach is only a possible pocket aim.
795 B A Both identify two aryl-position changes and avoid terminal VAL263; B retains the clean ILE219/LEU218/PRO167 fluorine anchors.
796 B A Both identify three separate changes despite mapper complexity; B gives a named LYS122 packing aim with both real attachment-point anchors.
797 A A Both identify dioxane-to-lactam; B's acetal-hydrolysis claim is wrong for this 1,4-dioxane ring, so the physical-property aim should remain modest.
798 B A Both identify cyclisation and ether deletion; B's GLU444 preorganisation aim is the better direct pocket inference, with an independent distal packing cost.
799 B A Both identify methyl-to-pyridyl and no contacts at the mapped sites; B supplies a nameable THR301 aim while conditioning retained ASP164 recognition.
800 B A B correctly avoids a certain hydrazide protonation assignment, but the pair can support a donor-burden simplification aim rather than rejection merely because B is glutamine.
801 B A Both correctly identify hydroxylation on the amine-side phenethyl arm and make GLN115 recognition prospective.
802 B A Both correctly identify ethyl-to-fluorine and a plausible alkyl oxidation-blocking aim, with the actual PHE131 packing cost.
803 B A Both identify pyrazolylmethyl-to-amide; B captures the polar and aromatic costs but needs a specific physical-property objective rather than lower burden alone.
804 B A Both correctly identify piperazine-to-methoxypiperidine and the new specified centre; ASN42 belongs to the kept ring carbon.
805 B A Both identify propyl-to-ethyl tether shortening; B's CYS38-directed electrophile positioning is the mechanistically relevant aim, while ILE168 is the measured cost.
806 B A Both identify ring expansion and ether-to-anilino replacement; B explicitly discloses both changes and correctly assigns ILE219 packing to the departing ether.
807 B R Both correctly reject a simple analogue interpretation; B is right that most of the changed second nucleoside is unmodelled and the mapped modelled adenine should not be treated as removed.
'''
records={}
for line in choices.strip().splitlines():
 num,src,v,assessment=line.split(' ',3); pid=f'P{int(num):06d}'
 r=copy.deepcopy((A if src=='A' else B)[pid]);r['verdict']='REJECT' if v=='R' else 'ADOPT'
 r['why']=assessment
 r['disagreement']=f"Labeller A intent: {A[pid]['intent_kind'] or 'none'} [{A[pid]['intent_target']}]; labeller B intent: {B[pid]['intent_kind'] or 'none'} [{B[pid]['intent_target']}]. "+assessment
 rs=lambda s:set(re.findall(r'\b[A-Z]{3}\d+\b',s or ''))
 r['labellers_same_intent_target']=rs(A[pid]['intent_target'])==rs(B[pid]['intent_target'])
 r['labellers_shared_prose_residue']=bool(rs(A[pid]['reasoning'])&rs(B[pid]['reasoning']))
 d=diag[pid]
 r['notes']=(r.get('notes','')+' Chair independently checked both SMILES with RDKit graph/MCS, formula, ring and stereo analysis: '+ ' -> '.join(d['formula'])+'; ring sizes '+str(d['rings'][0])+' -> '+str(d['rings'][1])+'.').strip()
 records[pid]=r
assert list(records)==ids
# intent is an audit summary, independent of the chosen training sentence.
aims={
693:'',694:'Remove donor functionality and simplify the core to favour permeability.',695:'Preorganise the polar vectors toward ASN107 through two ring redesigns.',696:'Test methyl as a replacement packing surface at chain-P TRP73.',697:'Replace the hydrolysable ester with a constrained lactam.',698:'Remove a benzylic methyl oxidation site.',699:'Reduce hydrogen bond donation to favour permeability.',700:'Test a flexible ether in place of the LEU218-facing nitrile.',701:'Extend nonpolar reach toward GLU203.',702:'Redirect the fused ether acceptor toward ARG367.',703:'Introduce a basic centre to favour aqueous solubility.',704:'Reduce hydrocarbon burden to favour aqueous solubility.',705:'',706:'Probe terminal alkyne substituent packing toward LEU698.',707:'Add basic and hydroxyl functionality to favour aqueous solubility.',708:'Probe greater linker reach and donor presentation toward GLN277.',709:'Reduce fluorinated hydrocarbon content and test aqueous solubility.',710:'Tune basicity and the solubility/permeability balance by replacing guanidine.',711:'Test a smaller packing substituent along PHE268 and ILE291.',712:'Bias aniline torsion and probe packing toward ALA213.',713:'Preorganise the contracted macrocycle while preserving ASP129 recognition.',714:'Introduce ether polarity to favour solubility.',715:'Seek prospective phenol donation toward ASP323.',716:'Introduce ionisable basicity to favour aqueous solubility.',717:'Introduce a basic ring to favour solubility while changing imide geometry.',718:'Block oxidation at the substituted heteroaryl carbon.',719:'Hinder oxidative N-debenzylation and bias aryl orientation.',720:'Retune alkyl reach and alcohol presentation toward ASP30.',721:'Reduce ethoxy hydrocarbon burden and add a donor to test aqueous solubility.',722:'Preorganise the appendage while preserving SER602 recognition.',723:'Reduce basic ionisation and conformational freedom through core contraction.',724:'Tune basicity and aqueous handling with a longer cyclic diamine arm.',725:'Probe additional polarizable packing surface toward ALA255.',726:'Neutralise the acid to favour permeability while trimming aromatic bulk.',727:'',728:'Preorganise the ketone vector toward ASN1873.',729:'',730:'Remove the phenolic conjugation site.',731:'Adjust terminal-amine reach toward ALA160.',732:'Probe broader packing toward LEU145.',733:'Tune thioaryl torsion and packing toward the aliphatic ARG647 face.',734:'Broaden aromatic packing toward TYR193 and PHE49.',735:'Reduce aromatic hydrocarbon burden to test aqueous solubility.',736:'Redirect a polarizable substituent around PHE320.',737:'Block an aromatic oxidation site while biasing biaryl torsion.',738:'Extend aromatic packing toward TYR167 through phenyl deaza substitution.',739:'Reverse acid/base character to tune ionisation and aqueous behaviour.',740:'Neutralise the core acid and redistribute donor/acceptor functionality.',741:'Bias indoline conformation and probe PRO287 packing.',742:'Restore an ionisable acid while reducing distal aromatic burden.',743:'Test aromatic reach toward TYR60/TRP60 at the cost of amino recognition.',744:'Block benzylic/aromatic oxidation sites through three-position substitution.',745:'Remove a basic nitrogen to favour permeability.',746:'Test aryl presentation toward TYR106 after relocation and stereoinversion.',747:'Simplify synthesis and test the need for a cyclic core.',748:'Test branched alkyl packing toward PRO201.',749:'Introduce acid ionisation and reduce aromatic burden to favour aqueous solubility.',750:'Tune permeability and donor presentation by secondary-amide formation.',751:'Redistribute packing toward MET165 and HIS41.',752:'Remove an acidic tetrazole to favour permeability.',753:'Introduce another ionisable ring to favour aqueous solubility.',754:'Extend two amino-acid side chains toward HIS208/PHE211.',755:'',756:'Reduce amide donor burden to favour permeability while relocating OCF3.',757:'Remove an O-dealkylation soft spot.',758:'Constrain electrophile presentation and probe aromatic reach toward PHE227.',759:'Reduce aromaticity and polarizable sulfur content to test solubility.',760:'Remove catechol conjugation/oxidation sites.',761:'Block benzylic and thioether oxidation through fluorination and annulation.',762:'Test a smaller less fluorinated ring scaffold around LEU218.',763:'Retune the electrophile tether position while reducing NH donation.',764:'Bias the terminal pyridyl arm and probe PHE202 packing.',765:'Add ether functionality to tune aqueous handling.',766:'Retune alcohol presentation toward ASP30 with ring opening and stereochemical change.',767:'Simplify the bulky cyclic core for synthesis.',768:'Preorganise the alcohol vector toward GLU444 by linker cyclisation.',769:'Retune aminoalcohol recognition around ASP86 in a three-site redesign.',770:'Test a constrained hydrophobic cap along TYR1189.',771:'Remove sulfone acceptors to favour permeability.',772:'Test a smaller silyl cap along LEU440/VAL262.',773:'Remove the methoxy O-dealkylation site.',774:'Preorganise the macrocycle and re-present its LYS121 polar recognition.',775:'Add sulfone polarity to favour aqueous solubility.',776:'Test a smaller heteroaryl packing surface at the GLN15-facing arm.',777:'',778:'',779:'Retune electrophile reach while removing an anilino donor.',780:'Probe polarizable substituent packing toward GLU902.',781:'Remove an O-dealkylation site while changing aryl shape.',782:'Add ionisable basicity for solubility and retune electrophile placement.',783:'Reduce donor and ring-nitrogen burden to favour permeability.',784:'Test less constrained chiral alkyl presentation toward ILE146/TRP81.',785:'Remove an NH donor to favour permeability.',786:'Redirect the basic arm while re-presenting ARG144 recognition.',787:'Remove exocyclic donation to favour permeability.',788:'Remove an O-dealkylation site and tune distal cycloalkyl size.',789:'Neutralise the side-chain acid to favour permeability.',790:'Preorganise the amine vector and broaden packing near CYS186.',791:'Remove an O-dealkylation site while testing a different aryl presentation.',792:'Redirect imidazole recognition around THR77.',793:'Preorganise the amide arm around LYS34 and retune the other linker.',794:'Remove an O-dealkylation site while enlarging a separate fluorinated substituent.',795:'Simplify the halogenated packing surface toward ILE219/LEU218.',796:'Probe aryl packing toward LYS122 while retuning tether and ring polarity.',797:'Exchange two ether acceptors for a lactam donor/acceptor arrangement to test aqueous solubility.',798:'Preorganise the alcohol vector toward GLU444 while deleting a distal ether.',799:'Probe new pyridyl reach toward THR301.',800:'Remove the terminal hydrazide donor to favour permeability.',801:'Seek prospective phenol recognition toward GLN115.',802:'Remove the ethyl oxidation site.',803:'Reduce aromatic hydrocarbon burden to test aqueous solubility with a compact amide.',804:'Remove basic ring ionisation to favour permeability.',805:'Retune chloroacetamide reach toward CYS38.',806:'Introduce a basic ring and donor functionality to favour solubility.',807:''}
for pid,r in records.items():r['intent']=aims[int(pid[1:])]
def fix(n,reason,**kw):
 r=records[f'P{n:06d}'];r['reasoning']=reason
 if r['verdict']!='REJECT':r['verdict']='REWRITE'
 r.update(kw)
fix(704,"Removing the stereogenic tetrahydrothiophenyl group from the pyrimidinone nitrogen plausibly reduces hydrocarbon burden to favour aqueous solubility and restores an NH donor. The deleted ring packs against PHE185 and its sulfur has a 3.37 Å polar contact to THR181, so this simplification spends both packing and a possible hydroxyl-mediated anchor.")
fix(709,"Replacing ortho trifluoroacetamido with meta N-methylcarboxamide changes both position and amide direction, plausibly reducing fluorinated hydrocarbon burden to test aqueous solubility. A's trifluoromethyl group packs against ASP476, so its removal spends that local complementarity; no measurement establishes replacement recognition by the relocated amide.")
fix(721,"Replacing meta ethoxy with para phenol removes two carbons and relocates the oxygen vector, plausibly reducing hydrocarbon burden and adding a donor to test aqueous solubility. A's departing ethoxy carbon packs against VAL559, so the new phenol trades that packing surface for prospective polar recognition at a different ring position.")
fix(735,"Two distal edits replace the trifluorophenyl extension with bromine and delete one aniline fluorine, plausibly reducing aromatic hydrocarbon burden to test aqueous solubility. A departing fluorine packs against GLU572; that contribution is spent, while the hydroxamate remains chemically unchanged without establishing that its original geometry survives.")
fix(739,"Replacing the benzoic acid with dimethylaminomethyl switches an acidic head to a basic one, plausibly tuning ionisation and aqueous behaviour. A's departing carboxyl oxygen packs against PRO223, so that local geometry is spent; the phenol remains chemically present, and its THR150 contact must not be attributed to the removed acid.")
fix(740,"Three regions change: core acid becomes amide, the aryl ether linkage becomes NH, and terminal aryl fluorine becomes a repositioned carboxamide, plausibly reducing acid ionisation while redistributing polarity. Amidation spends A's LYS68 salt bridge at 2.73 Å and the departing acid oxygen's ASP175 polar contact at 2.86 Å; compensating analogue contacts are unmeasured.",contacts_cited=[{'ligand_atom':'O1','partner':'ASP175.N','distance_A':2.86,'fate':'spent'}])
records['P000740']['notes']+=' LYS68 salt bridge is on O, absent from site_of_change; chemical loss stated in prose and legally neighbouring O1 cited, per known defect 2.'
fix(743,"Two regions change: 2,6-diaminopyridin-4-yl becomes pyridin-4-yl, and benzyl becomes diphenylmethyl, plausibly exchanging amino recognition for broader aromatic packing toward TYR60 and TRP60. The deleted donors have 2.86 Å and 3.46 Å polar contacts to GLY219 and TRP215, respectively, so both polar placements are spent without measured compensation by the new phenyl.")
# The pyridine remains 4-linked: explicit graph distances to N are three bonds in both.
records['P000743']['why']='Both correctly identify deamination and second phenyl growth; B gives the named aromatic aim and both donor costs. Direct graph distances confirm that the pyridine remains 4-linked; the apparent SMILES orientation is not a regioisomer.'
records['P000743']['disagreement']='A leaves the pocket target empty; B targets TYR60/TRP60 and cites both removed amino contacts. B is more complete; both correctly preserve the pyridine linkage, confirmed directly from the molecular graphs.'
fix(745,"Replacing aryl piperidine with ethoxy removes a basic nitrogen and a saturated ring, plausibly reducing ionisation to favour permeability. A's deleted piperidine carbon packs against HIS66, so the simplification trades that surface for a short ether while leaving the primary sulfonamide and hydroxypropyl sulfone chemically intact.")
fix(747,"Opening the anilinocyclohexane into a gem-dimethyl centre removes three carbons and a ring, plausibly simplifying synthesis and testing the need for a cyclic constraint. The deleted ring's usable contacts are confined to terminal VAL595; the unchanged chloroacetamide NH should preserve its 2.79 Å hydrogen bond to ASN42 if the core pose survives.",intent_kind='synthesis',intent_kind_secondary='physchem')
fix(749,"Two arms change: phenoxyethylamide becomes carboxylic acid, while chlorophenylpropionyl becomes phenoxyacetyl with chlorine removed, plausibly introducing ionisation and reducing aromatic hydrocarbon burden to favour aqueous solubility. A's departing chlorine packs against ILE38; that contribution is spent, while the acid and ether need not preserve the original substituent geometry.")
fix(754,"Changing valine-alanine to leucine-leucine enlarges both peptide side chains, plausibly extending hydrophobic reach toward HIS208 and PHE211. A's edited alkyl carbons pack against those residues, so both interfaces may shift; the peptide stereocentres remain specified, but the extra carbons have no measured contacts.",intent_target='HIS208, PHE211')
fix(758,"Replacing the N-methylacrylamide connection with an N-acryloylbenzimidazolone could constrain electrophile presentation while extending aromatic surface toward PHE227. This redesign must preserve the diaryl ether region's packing against VAL106; the mapper flags atoms there, but those rows cannot establish contacts made by the new bicyclic urea.",intent_target='PHE227',contacts_cited=[{'ligand_atom':'C16','partner':'VAL106.CG2','distance_A':3.86,'fate':'at_edit_site'}])
records['P000758']['notes']+=' N2 is consistent with the retained nitrile, not the departing amide nitrogen; site mapping and chemical edit disagree. C16 is used only as a mapped aryl boundary packing anchor, not as a deleted methyl or new urea atom.'
fix(759,"Replacing C-aryl thiazole with N-aryl pyrazoline reduces aromaticity and exchanges sulfur for nitrogen, plausibly changing polarity to test aqueous solubility. A's departing thiazole sulfur has a 3.27 Å polar contact to GLY482 with incompatible acceptors; the replacement spends that geometry rather than sacrificing a demonstrated sulfur hydrogen bond.")
fix(789,"Amidating the glutamate side-chain acid plausibly reduces ionisation to favour permeability; the pyrimidinone also changes its written tautomer. A's departing hydroxyl oxygen has a 3.07 Å polar contact to SER83, so the amide trades that donor placement for different recognition chemistry while leaving the alpha carboxylate chemically intact.",changed_group='Glutamate side-chain acid to amide; pyrimidinone tautomer representation')
fix(797,"Replacing the dioxane side chain with pyrrolidinone contracts the ring and exchanges two ether oxygens for a lactam, plausibly testing aqueous solubility through a different donor/acceptor balance. A's departing ring oxygen packs against ARG392; the lactam cannot inherit that contact, and the changed side-chain stereochemistry is not directly comparable.")
records['P000797']['notes']+=' The starting ring is 1,4-dioxane, not an acetal; no acetal hydrolysis liability is inferred.'
fix(800,"Removing the terminal hydrazide nitrogen gives a primary amide, plausibly reducing donor burden to favour permeability. A's departing nitrogen coordinates zinc at 2.15 Å and has a 2.51 Å polar contact to ASP159; the remaining amide cannot inherit either placement, and the hydrazide's assumed charge state makes a definite salt-bridge interpretation uncertain.",intent_source='inferred',intent_kind='physchem',intent_target='',contacts_cited=[{'ligand_atom':'N2','partner':'ZN402.ZN','distance_A':2.15,'fate':'spent'},{'ligand_atom':'N2','partner':'ASP159.OD1','distance_A':2.51,'fate':'spent'}])
fix(803,"Replacing the pyrazolylmethyl branch with primary carboxamide removes an aromatic ring and flexible methylene, plausibly reducing hydrocarbon burden to test aqueous solubility while preserving donor/acceptor capacity. A's departing pyrazole NH hydrogen-bonds to GLU230 at 3.07 Å and its ring packs against MET225, so the compact amide must establish a different recognition pattern.")
# First record fixes the contractual audit baseline explicitly.
records[ids[0]]['notes']='Chair contract: REVIEWER v10, body SHA256 ef1dc358863091b5d98b3dc7c086aaf75150e64ee418be28bbdc6e192751dedb; CHAIR_FULL.md also read in full before evidence. '+records[ids[0]]['notes']
records['P000702']['notes']+=' Chair MOVED convention: at_edit_site throughout for kept relocated atoms, rather than spent; chemical destruction is spent.'
# Remove inherited claims of a direction conflict unless independently demonstrated; none of these pages is an adduct/warhead reversal.
for pid,r in records.items():
 if r['intent_source']=='none':r['intent']='';r['intent_kind']='';r['intent_target']='';r.pop('intent_kind_secondary',None)
 assert r['pair_id']==pid
 assert r['analogue_smiles']==re.search(r'analogue SMILES: (.+)',Path('packets',pid+'.txt').read_text()).group(1)
 assert type(r['labellers_same_intent_target']) is bool and type(r['labellers_shared_prose_residue']) is bool
Path('chair_draft.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
print('Draft records:',len(records))
