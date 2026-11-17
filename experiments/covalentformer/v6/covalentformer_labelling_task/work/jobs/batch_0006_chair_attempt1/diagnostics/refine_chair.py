import json,pathlib,re
p=pathlib.Path('diagnostics/chair_draft.json');x=json.loads(p.read_text())
def edit(n,reason,why,**kw):
 d=x['P'+str(n).zfill(6)];d.update(reasoning=reason,verdict='REWRITE',why=why);d.update(kw)
def cite(atom,partner,dist,fate):return dict(ligand_atom=atom,partner=partner,distance_A=dist,fate=fate)
x['P000578']['notes']+='Contract read before evidence: REVIEWER v10, body sha256 ef1dc3588630; CHAIR_FULL and KNOWN_DEFECTS read in full. '
x['P000579']['notes']+='Convention: MOVED atoms use at_edit_site for their original measured positions throughout; an atom whose contact chemistry is destroyed is spent. '
edit(593,"Demethylating the anisole and replacing the morpholine sulfonamide with N,N-diethylsulfonamide changes two property handles, without a clear common design objective. A’s morpholine region packs against LEU92 and its ether oxygen against LYS91, so ring opening and ether removal may redistribute those contacts while phenol formation separately changes hydrogen-bond donation.","Both edits are real, but no single purpose is sufficiently supported; rewrite avoids calling an N,N-diethylsulfonamide a diethylamine and keeps morpholine contacts with that group.",changed_group='anisole O-demethylation; morpholine sulfonamide to N,N-diethylsulfonamide',intent_source='none',intent_kind='',intent_target='',intent='')
edit(620,"Replacing the second sugar’s 2-hydroxyl with acetamido also inverts its 3- and 4-configurations, altering several substrate-recognition features without a secure medicinal-design aim. The original sugar hydroxyl has a 2.56 Å polar contact to GLU289, so neither the amide substitution nor the epimerizations can be assumed to preserve that recognition geometry.","REJECT: a multiply altered nucleotide-sugar substrate comparison, with a misleading site map and stereo flag, cannot support a reliable medicinal-design positive; the best supported local trade is nevertheless recorded.",verdict='REJECT',changed_group='second-sugar 2-OH to NHAc; second-sugar C3 and C4 epimerization',intent_source='none',intent_kind='',intent_target='',intent='',contacts_cited=[cite('O2C','GLU289.OE1',2.56,'spent')])
x['P000620']['notes']+='SMILES/MCS atom correspondence places the substitution on the second sugar, not ribose O2-prime: A index27 to B index4; A25(S) to B37(R) and A23(S) to B35(R) establish second-sugar C3/C4 inversions. Ribose stereocentres match; the printed C4-prime inversion and site atom O2-prime are misleading. O2C is the chemically relevant contact despite being absent from site_of_change; this is an intentional audit exception. '
edit(632,"Replacing the fused azaheteroaryl terminus with amino-N-phenylpyrazole reorganizes the donor–acceptor edge, plausibly to test alternative MET704 recognition. A’s ring nitrogen accepts a 3.08 Å backbone hydrogen bond from MET704, but the corresponding N-phenyl pyrazole nitrogen is not an equivalent acceptor, so this exchange spends that anchor while also replacing the surrounding aromatic surface.","The fused-ring exchange is legitimate, but the mapped nitrogen changes its acceptor chemistry; retain the measured backbone anchor and explicitly identify why it is spent.",intent='Test an alternative donor–acceptor presentation toward MET704.',contacts_cited=[cite('N4','MET704.N',3.08,'spent'),cite('C31','MET704.O',3.2,'spent')])
x['P000632']['notes']+='N4 is marked ATTACHMENT POINT but the mapped N-phenyl pyrazole environment cannot retain the original pyridine-like acceptor chemistry; spent reflects this chemical change. '
# Favor the actual affected donor geometry while exposing the incomplete mapper.
x['P000646']['notes']+='The growth point C8 is explicitly uncontacted; amino-centre inversion is independently confirmed. N5 is outside site_of_change but its 2.75 Å amino contact is the relevant geometry at risk, so spent is an intentional audit exception and does not assert nitrogen deletion. '
edit(650,"The aryl methyl becomes aldehyde and trifluoromethyl becomes methoxy, but A’s methyl carbon is already reported covalently linked to LYS122 at 1.43 Å. This conflicts with the nonreactive methyl SMILES and suggests an extraction/adduct-state problem; the separate fluorinated group’s PHE119 packing is also replaced, without a defensible design sequence.","REJECT: A's covalent carbon–lysine row contradicts its supplied methyl chemistry, while B contains an aldehyde compatible with precursor chemistry; the order is flagged rather than reversed.",verdict='REJECT',intent_source='none',intent_kind='',intent_target='',intent='')
x['P000650']['notes']+='Genuine adduct-versus-reactive-precursor concern: keep stated A-to-B order, but do not construct an optimization rationale from it. '
edit(651,"Adenine is replaced by thymine while the sugar’s anomeric and 3′ configurations invert, retaining the halomethylene triphosphate mimic. A’s removed purine atoms pack against ASP276, but the missing base-selection context and simultaneous configurational changes prevent a defensible medicinal-design aim or a prediction that the analogue preserves substrate recognition.","REJECT: this nucleotide base/stereochemistry comparison lacks the recognition context needed for a medicinal analogue rationale; reject the pair rather than merely its wording.",verdict='REJECT',changed_group='adenine to thymine; anomeric and 3-prime sugar inversions',intent_source='none',intent_kind='',intent_target='',intent='')
x['P000651']['notes']+='Independent MCS correspondence: A10(S) to B4(R) is anomeric inversion and A12(R) to B6(S) is 3-prime inversion; A14(R) to B8(R) retains the 4-prime configuration. The printed flag understates two real inversions. '
edit(653,"Reorganizing N-acetylindoline into N-phenylpyrrolidinone embeds the carbonyl in the saturated ring and frees the phenyl–nitrogen bond, without a sufficiently specific design aim inferable here. A’s acetyl methyl packs against TRP128 and its carbonyl region against ALA233, so the topology change trades both local presentation and conformational restriction despite preserving formula.","The topology change is chemically coherent and has expressible pocket consequences, so lack of a specific aim calls for none rather than rejection; both raw aims largely restate the rearrangement.",intent_source='none',intent_kind='',intent_target='',intent='')
x['P000659']['verdict']='REJECT';x['P000659']['why']="REJECT: these are cofactor-linked amino-acid catalytic species with oxidation, new stereochemistry and inversion; a substrate-mechanism comparison cannot be treated as a medicinal-design analogue positive. Both raw reviews appropriately withhold intent."
x['P000659']['notes']+='A amino-acid centre index14(R) becomes B14(S); B16(S) is newly stereogenic. No room assertion follows from the caveat. '
# Supply a specific physchem objective rather than the vague hydration wording of A.
edit(663,"Adding methoxy to the central diarylamine ring plausibly introduces an ether acceptor to increase hydration while changing the biaryl torsional preference. The attachment carbon has no contact within 4.0 Å in A’s crystal, so the carboxylate’s 2.65 Å ARG126 salt bridge is the recognition anchor the analogue should preserve, rather than a contact made by methoxy.","The solubility-related hydration aim is plausible but the remote ARG126 contact is a preservation constraint, not evidence that methoxy targets that residue.",intent='Increase hydration through an added ether acceptor while preserving the acid recognition anchor.',intent_kind='physchem',intent_target='')
# The fluorination sentence should not imply a group-level directed interaction.
edit(683,"Replacing para trifluoromethyl with hydroxyl plausibly increases hydration and reduces the fluorinated hydrophobic burden while introducing a hydrogen-bond donor. A’s CF3 fluorines pack against VAL57 and GLU127, so the phenol exchanges that distributed contact surface for an unmeasured polar opportunity, without evidence that it inherits either packing or a directed interaction.","Both identify the actual exchange; clarify the specific non-pocket hydration objective and retain only the two packing residues with structured citations.",intent='Increase hydration and reduce fluorinated hydrophobic burden.',intent_kind='physchem',intent_target='')
edit(688,"Replacing para methoxybenzyl alcohol with a methylenedioxybenzyl alcohol closes an additional ring and redistributes the aryl oxygens, without a secure design aim inferable here. The edited region contacts FAD, while the alcohol has a separate 2.79 Å polar contact to TYR373 that the new topology should seek to preserve.","The molecules are coherent analogues and a reliable protein constraint survives; FAD proximity alone does not establish that this is a non-medicinal substrate pair, so abstain on intent without rejecting it.",intent_source='none',intent_kind='',intent_target='',intent='',contacts_cited=[cite('O08','TYR373.OH',2.79,'retained')])
x['P000688']['notes']+='All edit-site rows are cofactor-facing; no cofactor-directed aim is assigned, and the independent alcohol contact is used instead. Substrate identity is not supplied. '
edit(689,"Replacing the dichloromethylene bisphosphonate bridge with oxygen restores a hydrolysable diphosphate linkage, but no medicinal-design purpose is secure in the supplied order. The deleted bridge atoms have no contact within 4.0 Å in A, while the neighboring phosphorus region packs against TRP391, so the bridge change may perturb the phosphate-recognition geometry.","REJECT: the evidence presents a substrate/diphosphate-mimic comparison without a defensible design objective or a measured bridge contact; the neighboring phosphate constraint is still expressible and retained in the reasoning.",verdict='REJECT',changed_group='dichloromethylene bisphosphonate bridge to oxygen-linked diphosphate; specified phosphorus notation',intent_source='none',intent_kind='',intent_target='',intent='')
x['P000689']['notes']+='Phosphorus stereo notation is specified in B; equivalent protonatable phosphate oxygens prevent treating that notation alone as proof of a new stable stereochemical design. No direction reversal. '
# Restore site-specific caveats, including legal use of remote retained anchors.
notes={
581:'Linker contraction and distal growth are separate graph changes; the supplied map incompletely tracks them. Three-day deposition order is weak.',
584:'Second-chain TRP311 role is unresolved; no biological interpretation is assumed. The uncertain GLU597 row is not used.',
585:'ILE158 is suspect throughout and excluded. Sulfonamide metal recognition is not used as an intent target.',
593:'Morpholine oxygen packing is not a measurement for the newly formed phenol; the two edits require separate interpretation.',
594:'Hydroxypyridine/pyridone state is unresolved; the GLU180 contact belongs to a second chain with unestablished biological role.',
595:'Only site atom C6B faces NAD; no cofactor aim is assigned. A protein recognition contact is used for the non-pocket aim.',
598:'Attachment carbon C01 is explicitly uncontacted; imidazole tautomer uncertainty means its donor assignment is conditional.',
602:'A new unspecified tetrahydropyran stereocentre exists despite no printed stereo flag.',
603:'Actual relocated CF3 is omitted from site_of_change; neighboring MOVED ring contacts provide legal local anchors.',
605:'Tautomer-dependent donor/acceptor incompatibility prevents a hydrogen-bond claim. Contact remains an edit-site approach, not a spent validated bond.',
606:'Alpha methylation creates an unspecified stereocentre, omitted by the printed stereo flags.',
607:'O-to-S changes CIP priorities; graph comparison shows no configuration inversion. Histidine state is not established.',
612:'Deleted C8-prime and corresponding ether region have no measured contact, so a retained core anchor is necessary; ASN donor is rotatable.',
613:'No metal is present in the supplied pocket tables despite a sulfonamide head; no canonical binding-site geometry is inferred.',
614:'The attachment nitrogen is explicitly uncontacted; the retained ARG313 donor is rotatable.',
616:'Suspect SER349 rows are excluded. Both structures retain boronic-acid chemistry; this is not a B-only warhead direction conflict.',
617:'Terminal VAL595 contacts are excluded. Both SMILES contain chloroacetamide; no direction conflict follows merely from its A-side adduct.',
618:'The chlorine survives in the actual molecules despite a CHANGED atom assignment; the edit is a substantial core/attachment rearrangement, not simple dechlorination.',
619:'Growth atom C17 is uncontacted; nearby acid-region packing is a preservation constraint, without an acid salt bridge.',
622:'Chain-terminal VAL595 is excluded; the CYS38 linkage is measured in A while preserving warhead reach in B is prospective.',
623:'Both metal sites have suspect/short rows; these are not used, and both remote changes are described.',
624:'Uncertain chlorine approach is excluded. The edit combines positional relocation and group replacement.',
627:'ASP366 row is acceptor/acceptor under the assumed state, not donor/donor; neither licenses a hydrogen bond. Multi-chain identity is retained as supplied.',
628:'Original alcohol remains chemically present but its neighboring new stereocentre may change geometry; no undisturbed retained alcohol claim is made.',
629:'The molecule undergoes methyl relocation although the mapper calls the old position CHANGED; fate spent applies to the original location.',
633:'Two separate tail replacements and a new defined stereocentre are present; suspect manganese geometry is excluded.',
634:'Only attachment-site row faces NAP; no cofactor target is assigned. One-day deposition order is weak.',
635:'The adjacent amino hydrogen bond may shift with substituent growth; retained is a constraint/prediction, not a B measurement.',
636:'Both aryl defluorination and cyclohexyl difluorination are described. ROOM PROBE flag licenses no space assertion.',
638:'Metal-centred head is unchanged chemically; suspect/short metal rows are excluded from the rationale.',
639:'The terminal carbonyl survives chemically but changes position after contraction; mapper calls O2 CHANGED, and spent describes the original geometry rather than oxygen deletion. Covalent CYS255 chemistry is not a new B-only warhead.',
642:'Sulfur is chemically relocated despite mapper ATTACHMENT POINT. Its old covalent geometry is spent; both molecules contain fluorosulfate, so this is not an adduct-versus-warhead direction reversal.',
643:'Edited NH assignment conflicts with acceptor-based typing, possibly from tautomer/mapping ambiguity; the row is discussed only as a tentative polar approach. Terminal LEU410 is excluded.',
644:'Modified tail atoms are explicitly uncontacted; indole NH is not an ordinary acceptor despite the table typing, so a reliable retained carbon packing anchor is preferred.',
645:'Moving pyridyl N12 is missing from the map; the legal neighboring MOVED carbon anchors the original ring position.',
647:'Two growth sites and a new azetidine stereocentre are real; attachment-site rows are not assigned to the new hydroxyl or cyclopropyl.',
648:'PRO47 is on chain P and not flagged terminal; its biological role is unknown. Aldehyde chemistry is unchanged on both sides.',
649:'Alcohol deletion can target both oxidative/conjugative metabolism and permeability; the SER donor is rotatable.',
652:'Growth carbon C1 is explicitly uncontacted; no solvent exposure or new amine contact inferred. Metal recognition is not used as intent.',
654:'Three changed features are phenol replacement, additional aryl fluorination and aminoethyl relocation; edit-site rows face heme, so a protein anchor supports the non-pocket rationale.',
656:'Ring scaffold replacement includes removal of four methyls and addition of amino; anilino also becomes phenoxy. Terminal VAL595 contacts are excluded.',
658:'MCS atom correspondence preserves all eight sugar configurations; reordered CIP lists do not demonstrate inversion. Edited C5-prime/O5-prime are explicitly uncontacted.',
661:'Graph diff shows three changes despite the two-group flag: aza deletion, specified imine formation, and lactam contraction; no common aim is forced.',
662:'Carbonyl reduction is unambiguous in SMILES, but mapping alone cannot prove which oxygen name belonged to carbonyl; prose calls it the changed oxygen rather than relying on its name.',
665:'The secondary amine still has one donor; reducing donation is qualitative, not removal of its donor function. Site N28 is explicitly uncontacted.',
667:'Only mapped growth atom has an uncertain contact; use a reliable separate core anchor and make no packing or room claim from that row.',
668:'Sulfur changes the adjacent sugar CIP priority without inverting configuration; blocking phosphorylation is an inferred objective, not an observed outcome.',
673:'Two changes occur within the pyrazole region: donor growth and benzyl replacement by defined chiral trifluorobutyl. MCS result was time-limited.',
674:'Deleted ortho methyl has no row; added fluorine occupies a different aryl position and the neighboring boundary is used as anchor.',
675:'Inserted carbon and two fluorines accompany ring expansion; metabolic blocking concerns that new aliphatic position and is not measured.',
676:'Hydroxylation breaks ring symmetry to create two defined stereocentres; the original carbon row cannot measure alcohol recognition.',
682:'Inversion is independently confirmed outside site_of_change. Suspect LYS12 and probable-covalent typing are excluded.',
686:'Suspect ILE158 is excluded; metal-centred head is unchanged chemically and no cofactor intent target is assigned.',
687:'MCS correspondence preserves sugar configuration; differently ordered stereo lists do not imply epimerization.',
690:'All ten removed atoms are explicitly uncontacted; retained pyrrole contact is necessary and does not imply solvent exposure.',
691:'Graph inspection confirms pyrazole attachment shifts from a position beside pyridine-like N to the carbon beside N-methyl, in addition to linker NH and ring methyl additions.',
692:'MOVED oxygen convention is at_edit_site; ether-to-acid exchange changes chemistry and location, so its old packing is not a new acid salt bridge.'}
for n,note in notes.items():x['P'+str(n).zfill(6)]['notes']+=note+' '
# Remove optional secondary labels that are not represented in the selected reasoning as aims.
for d in x.values():
 if d.get('intent_kind_secondary')=='pocket' and d['intent_kind']!='pocket':d.pop('intent_kind_secondary',None)
 if d['intent_source']=='none':
  d.update(intent='',intent_kind='',intent_target='');d.pop('intent_kind_secondary',None)
# Explicit secondary objectives present in adopted prose.
x['P000649']['intent_kind_secondary']='physchem'
# Ensure first-pair provenance of the contract is recorded, not molecular provenance.
pathlib.Path('diagnostics/chair_reviewed.json').write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
print('Records',len(x),'Verdicts', {v:sum(d['verdict']==v for d in x.values()) for v in ['ADOPT','REWRITE','REJECT']})
for k,d in x.items():
 words=len(d['reasoning'].split())
 if words>70:print('OVER CAP',k,words)
print('Raw agreement: targets',sum(d['labellers_same_intent_target'] for d in x.values()),'prose',sum(d['labellers_shared_prose_residue'] for d in x.values()))
