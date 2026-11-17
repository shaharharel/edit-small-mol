import json,re,copy
from pathlib import Path
ids=json.load(open('pair_ids.json')); labs={l:json.load(open('label_out/raw/batch_0008_lab'+l+'.json')) for l in 'AB'}; diffs=json.load(open('diagnostics/diffs.json'))
# Each selection and assessment follows independent packet and molecular review.
judgments='''808 A Both recognize the two halogen-site changes and correctly abstain; A avoids calling the edit-boundary contact retained.
809 B B correctly separates departing TYR129 chlorine packing from the PHE319 growth boundary; A's TYR129 aim is less locally supported.
810 B Both identify aza-to-carbon exchange plus methylation; B correctly leaves the non-pocket target empty.
811 B Both support tentative aromatic metabolic blocking with smaller fluorine; B has the correct empty residue target.
812 B B's torsional packing hypothesis is supported by the ortho edit and LEU167 boundary; A's metabolic alternative is plausible but unmeasured.
813 B Both describe the correct exchange; B focuses on changed-group contacts instead of adding a remote retained anchor.
814 A Both correctly identify the new configured piperazine carbon and use its own LEU162 boundary.
815 B Both identify two halogen sites; MET221 is the principal aim, while TYR125 is an additional spent anchor rather than necessarily an intended destination.
816 A Both correctly flag a nominal methyl covalent to lysine versus B's aldehyde; the reaction-state mismatch defeats a directional design example.
817 A Both identify hydroxylation and the ARG67 owning carbon; changed CIP priority must not be mistaken for inversion.
818 B Both correctly describe chlorine relocation despite the mapper's CHANGED role; neither establishes B geometry.
819 B Both reasonably infer blocking terminal ethyl oxidation; B has the appropriate empty residue target.
820 A Both correctly separate departing methyl packing from the kept amide NH polar anchor to TYR1189.
821 B Both see phenethyl-to-benzamidomethyl replacement rather than mere growth; B's non-pocket target is correctly empty.
822 A A appropriately moderates the histidine polar assignment; both recognize ring replacement but the changed donor chemistry needs a spent fate.
823 B Both disclose the two regions and new stereocentre; B has the correct empty target for the solubility aim.
824 B Both identify amino deletion and acid growth at different positions; B correctly separates the uncontacted growth point from spent ASP476 packing.
825 A A supplies a named LYS101 recognition objective as well as the actual TYR181 methylene trade; ring contraction is not simple deletion.
826 B Both identify linker shortening and ring contraction; B's size/polarity objective is more defensible than assuming the new scaffold reaches a particular residue.
827 A Both distinguish the aryl attachment atom from added cyclopropyl atoms; A makes the packing aim without claiming an improvement.
828 A A's primary-alcohol liability hypothesis is chemically specific; B's ALA52 destination is possible but not directionally established by the uncontacted site.
829 B Both correctly use a retained covalent anchor because the deleted oxygen has no contact; B has an empty non-pocket target.
830 B Both correctly identify cyclization of two ethyl arms into morpholine; B has the correct non-pocket target shape.
831 A Both recognize positional redistribution; A's methyl-oxidation hypothesis is more specific than directing bromine toward MET67 from an uncontacted boundary.
832 A Both identify methylation but omit the unspecified new stereocentre in prose; A provides named pocket features, whereas B's pocket target is empty.
833 B Both identify all three growth sites; their apparent linker stereodescriptor difference should not override the explicit configured analogue.
834 A A correctly names the six-membered piperazine; B's diazepane name contradicts its own six-membered-ring diagnostics.
835 B Both describe complete amine-cap exchange and TYR120 packing; B leaves the solubility target empty.
836 A Both identify phenol masking and destroyed donor chemistry; A's cautious polar wording is preferable for this rotatable donor.
837 B Both identify indole C2 methylation and its PHE890 boundary; B avoids ambiguous N-linked-indole nomenclature.
838 B Both disclose all three changes and assign PHE119/ILE168 and LYS122 contacts to their actual departing groups.
839 A Both accurately describe deoxyuridine-to-thymidine methylation, but a natural nucleoside comparison lacks a supported medicinal design context.
840 B Both identify 2-amination; ASN390 is a possible polar aim, while PHE500 is the measured attachment surface rather than necessarily the polar target.
841 A Both identify para chlorination and cyclohexane-to-piperidine replacement; A separates solubility from the secondary LYS122 packing aim.
842 B Both incorrectly name the six-membered benzofused diamine as diazepine; actual A is tetrahydroquinoxaline and B piperazinone.
843 B Both recognize tetrahydropyran contraction to cyclopropane and lack of changed-site contacts; permeability gives the physchem aim a concrete referent.
844 B Both identify isopropyl-to-methoxyethyl and justify a retained anchor; B's empty target is correct for solubility.
845 A A's alcohol-liability objective is chemically defensible; B's proposed sulfone polar recognition toward ASP22 is not supported by the acceptor-rich partners.
846 B Both correctly abstain on the extensive base swap; B correctly treats this nucleotide substrate comparison as unsuitable for a positive medicinal label.
847 A Both recognize amide-to-amino-alcohol remodeling and unchanged morpholine configurations; B overconfidently assigns O04 to the deleted carbonyl without atom connectivity support.
848 A Both identify the anilino replacement and the correct methyl/NH ownership of LEU114 contacts; A includes the adjoining GLU112 region as an aim.
849 B B's basicity/solubility objective is more grounded than A's ASN42-directed claim for wholesale amine relocation.
850 B Both correctly identify N-methyl extension; B supplies an aromatic destination in the envelope while preserving LYS361 as the actual attachment anchor.
851 B Both identify configured methoxy growth from LEU218 packing; B keeps the non-pocket target empty.
852 B Both identify N-demethylation plus lactam formation and correctly avoid retaining the original basicity.
853 A Both describe methylene insertion and the measured original pyridyl TRP128 packing, with no B measurement.
854 B Both identify the anilino-piperidine arm; B separates its LEU932 aim from the additional plausible solubility objective.
855 B B's electronic/acidity aim is supported directly by aryl fluorination of a sulfonamide; A's metabolic alternative remains possible.
856 A Both correctly use the original indole carbon GLN138 packing for a chlorination aim, respecting the room caveat.
857 B Both correctly abstain; B avoids building the rationale on donor-incompatible amino proximity and recognizes the substrate-like base conversion.
858 A Both cite the unflagged chain-A GLU409 row, not the uncertain chain-C oxygen contact; new arm interactions remain aims.
859 A Both recognize two substituent redesigns plus actual hydroxypiperidine inversion; A correctly refuses to mark remodeled N20 geometry retained, unlike B.
860 B Both identify cyclopropyl-to-dimethylamino and actual departing carbon contacts; B correctly leaves the solubility residue target empty.
861 B Both disclose gem-difluoro-to-amino and anilino-to-phenoxy; F1 alone supports the LEU218 spent contact.
862 A A's potential ether recognition toward SER45 is chemically plausible; B's aldehyde-reactivity objective is an alternative inference, not measured.
863 B Both identify positional and chemical replacement and spending the ASP476 backbone H-bond; B also supplies the legal LEU380 boundary.
864 B Both describe para aza substitution and its GLN115 owning carbon; B correctly leaves the solubility target empty.
865 B Both identify ring contraction and basic-amine deletion; B avoids an unnecessary absolute stereochemical label while preserving configuration disclosure.
866 A Both identify aza substitution plus nitrile deletion; A supplies a specific solubility objective rather than merely lowering lipophilicity.
867 A Both correctly distinguish original triazole-carbon ASP175 packing from the new methyl packing aim.
868 B Both recognize spirocyclobutane removal and distal ring contraction; B's simplification objective is more supportable than a uniquely directed new pose.
869 A Both identify para nitro growth and the GLY132 carbon anchor; neither may infer canonical metal placement absent from this packet.
870 B Both identify methylenedioxy annulation; B's local PHE318 packing aim is supported, whereas metabolic blocking is an additional possibility.
871 A Both identify two separate linker exchanges; A's explicit solubility aim is more specific than an unspecified metabolic profile.
872 A Both identify fluorine deletion and indanol annulation; B emphasizes preserving the alcohol's ASP30 recognition, which is the more direct preorganization objective.
873 A Both recognize extensive remodeling; neither should count the stereochemical inversion as replacing one of the four substituent changes.
874 B Both independently recognize corrupted triene/diazene ring construction; the actual parsed ring topology cannot support a medicinal analogue rationale.
875 A Both correctly describe NH deletion and reliable heme contact without upgrading it to an H-bond; cofactor contact is not an intent target.
876 A Both identify sulfonamide exchange and fluorination; A emphasizes the polarity objective, B the plausible secondary metabolic aim.
877 A Both disclose two independent linker contractions plus sulfone replacement; A gives the specific solubility objective and both available legal boundaries.
878 B Both identify homologation and ether-to-amine replacement; B correctly separates growth-point packing from the uncontacted ring oxygen.
879 B Both identify the new configured aromatic cap; B uses both departing tert-butyl contacts rather than relying on a remote retained interaction.
880 A Both agree on the two meta additions; symmetry prevents assigning a unique equivalent-side vector to amino versus trifluoromethyl.
881 A Both identify acid formation and fluorophenyl-to-naphthyl exchange; A's ionization/solubility objective is directly supported by chemistry.
882 B Both recognize branched amine-for-ether replacement and correctly spend the HIS223 ether packing, with no gained ionic contact.
883 A Both disclose the written pyrazole tautomer shift; A's methyl oxidation-site removal is a specific defensible objective.
884 B Both correctly state that charge recognition is also destroyed on the kept oxygen absent from the site map; B has the correct non-pocket target shape.
885 A Both correctly propose alcohol donation toward ASP329 solely as an aim and anchor on the original aromatic carbon.
886 B Both identify both truncations and correct cyclopentyl contact ownership; B avoids claiming a completed MCS follow-up as chair evidence.
887 A Both correctly abstain on sugar phosphate relocation; the phosphate-oxygen mapping gap prevents treating those salt bridges as retained.
888 A Both correctly identify N-propyl extension and GLU203 methyl packing; new carbons receive no A contact.
889 A Both correctly identify octyl-to-aminobutyl and multi-chain packing; A explicitly names all three departing-contact regions.
890 A Both identify heteroaryl growth; pyrimidine acceptors should not be presented as directly complementary to an acidic GLU902 side chain.
891 A Both identify Se-to-S; A's synthetic-accessibility hypothesis is plausible but must remain a tentative practical objective.
892 A Both identify bridge homologation/unsaturation plus oxygen-vector rearrangement; neither may equate changed ring perception with scaffold destruction.
893 B Both disclose both regions; B's specific phenol-metabolism objective is stronger than presuming permeability despite introduced ring nitrogen.
894 B Both identify distal pyrazolylmethyl growth and justify retained ketone polar anchoring because the attachment nitrogen has no row.
895 B Both identify pyrrolidinyl-for-bromine and the legal GLY219 boundary; B correctly leaves non-pocket target empty.
896 A Both correctly identify phenethyl-to-pentyl and unchanged configured polar core, with actual TRP376/SER676 departing contacts.
897 B Both identify terminal carboxamide-to-alcohol and its original oxygen ILE216 packing; B has the correct non-pocket target shape.
898 B Both identify both remodeled regions and unavailable site anchors; B's basicity objective is preferable to manufacturing a CYS38-directed growth aim.
899 A Both distinguish an OH growth aim from original TYR262 carbon packing and recognize possible tautomer changes.
900 B Both correctly abstain; the natural amino-acid/amine comparison is not supported as a medicinal analogue design example.
901 A Both identify distal aza substitution plus bromination; the ASN292 claim remains an aim anchored to a kept ring carbon.
902 B Both correctly spend the benzofurazan polar network; B's ARG415 acid-recognition aim is more directly grounded than a generic solubility aim.
903 A Both disclose methyl-to-chloro plus separate chlorination; their owning ILE291 and PHE319 anchors are correct.
904 B Both see a single fluorine addition despite low fingerprint similarity; the electronic hypothesis is better grounded than assuming a metabolic liability.
905 B Both correctly describe methyl relocation and separate old THR236 packing from a prospective PHE268 vector.
906 B Both accurately identify purine oxidation and abstain; this substrate-like nucleoside comparison does not establish medicinal analogue design.
907 A Both identify chlorine growth plus configured dimethyltetrahydropyran; the aim should name the LYS122-facing aryl test while acknowledging ring preorganization.
908 A Both identify tetrazole bioisosterism and the SER83 acid contact; A names a specific conjugation liability rather than an unspecified metabolic profile.
909 A Both correctly identify aromatic cap replacement and LEU114 methyl/NH ownership; enlargement remains an aim, not a measured gain.
910 A Both identify aza substitution plus nitrile loss; A gives a specific solubility objective and actual PHE245 H-bond cost.
911 A Both correctly describe bromination with SER144 as a prospective packing target and no measured halogen interaction.
912 B Both identify isosteric ether substitution and correct ILE219 carbon ownership; B has the correct empty non-pocket target.
913 B Both identify complete distal-ring replacement, including lost urea functionality; B keeps the permeability target empty.
914 A Both identify methylation next to the biaryl junction and THR306 boundary; A avoids asserting improvement.
915 B Both describe methoxy relocation and note the omitted migrating oxygen; the named ring boundaries alone cannot securely identify the methoxy's own protein-facing vector.
916 A Both correctly identify 2-iodination on a nucleotide mimic and distinguish the PHE500 boundary from added iodine.
917 B Both identify the indole chlorination; B correctly names the piperidine-linked indole and offers metabolic blocking as a secondary plausible aim.
918 B Both correctly identify hydrazino growth at purine C2; the original C6 amino group persists and PHE500 remains the measured attachment surface.
919 A Both identify uncontacted C4 methoxy growth and justify retained lysine covalency as the recognition requirement.
920 A Both identify the two side-chain changes and lost centre; A avoids interpreting CIP priority changes in surviving ring centres as inversion.
921 A Both identify hydroxyl homologation and cautious THR425 polar anchoring, rather than assuming stronger H-bonding.
922 A Both identify the flexible thioether arm; A stays with the directly supported PHE500-facing aim rather than adding PHE417 unnecessarily.'''
assessment={}
for line in judgments.splitlines():
 n,l,msg=line.split(' ',2);assessment['P'+n.zfill(6)]=(l,msg)
assert set(assessment)==set(ids)
res=re.compile(r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+[A-Za-z]?\b')
out={}
for p in ids:
 l,msg=assessment[p];a,b=labs['A'][p],labs['B'][p];r=copy.deepcopy(labs[l][p]);r.pop('verdict',None);r.pop('why',None)
 r['verdict']='ADOPT';r['why']='Adopt labeller '+l+': '+msg;r['disagreement']=msg
 r['labellers_same_intent_target']=set(res.findall(a.get('intent_target','')))==set(res.findall(b.get('intent_target','')))
 r['labellers_shared_prose_residue']=bool(set(res.findall(a['reasoning'])) & set(res.findall(b['reasoning'])))
 # Raw comparison is always performed before the final target is repaired.
 if r['intent_source']=='none':r['intent']=''
 else:r['intent']=r['reasoning'].split('. ')[0].rstrip('.')
 target=', '.join(sorted(set(res.findall(r.get('intent_target','')))))
 if target!=r.get('intent_target',''):
  # Formatting-only residue normalization does not change an adopted scientific reading.
  if not target and r.get('intent_target',''):
   r['verdict']='REWRITE';r['why']='Repair the non-pocket audit target; '+msg
  r['intent_target']=target
 d=diffs[p]
 oldnotes=r.get('notes','').split('RDKit')[0].strip()
 # Drop unsupported claims about any labeller's private follow-up computation.
 oldnotes=re.sub(r'Strict MCS.*','',oldnotes).strip()
 r['notes']=oldnotes+' Chair independently checked both SMILES using /opt/miniconda3/bin/python RDKit graph/MCS, formula, rings and stereo: '+json.dumps({k:d[k] for k in ['formula','rings','stereo','mcs_atoms','removed','added']},separators=(',',':'))+'.'
 out[p]=r

def edit(n,reason,why,**kw):
 p='P'+str(n).zfill(6);r=out[p];r.update(kw);r['reasoning']=reason;r['verdict']='REWRITE';r['why']=why;r['notes']+=' '+why
 if r['intent_source']=='none':r.update(intent='',intent_kind='',intent_target='')
 else:r['intent']=reason.split('. ')[0].rstrip('.')

def contact(atom,partner,d,fate):return dict(ligand_atom=atom,partner=partner,distance_A=d,fate=fate)
edit(811,'Exchanging the benzimidazole chlorine for fluorine could retain protection against oxidation at that aromatic carbon while reducing substituent size. The chlorine row is uncertain, but the neighboring ring carbon packs against PHE327, so the edit tests a smaller halogen at a measured packing boundary without establishing that crowding is relieved.', 'Both propose a defensible metabolic hypothesis; avoid treating protection or steric relief as measured.',intent_kind='metabolism',intent_target='')
edit(817,'Converting the phenylethyl side-chain methyl to hydroxymethyl could increase hydration and solubility while keeping the corresponding tetrahedral arrangement. The original methyl lies against ARG67, so hydroxylation changes chemistry at a measured packing edge; neither a new alcohol hydrogen bond nor preservation of its original placement is established.', 'Retain the chemically specific solubility aim and clarify configuration correspondence despite the CIP label change.',intent_kind='physchem',intent_target='')
edit(822,'Replacing the pendant pyrazole with aminopyridine could reorganize polar recognition toward HIS437 while enlarging the aromatic appendage. A’s pyrazole NH has a 3.55 Å polar contact to HIS437 and its other nitrogen packs against LEU490, so the ring exchange changes both donor presentation and packing rather than simply extending an unchanged donor.', 'The mapped kept nitrogen changes chemical context; do not imply its fixed pyrazole donor geometry persists in aminopyridine.',contacts_cited=[contact('N22','HIS437.NE2',3.55,'spent'),contact('N23','LEU490.CD2',3.53,'spent')])
edit(828,'Replacing hydroxymethyl with isobutyramidomethyl could remove a primary-alcohol oxidation site while introducing an amide-linked branched cap. Neither the original alcohol nor its methylene contacts protein within the reported cutoff, so this redesign should preserve the benzimidazole’s 3.18 Å polar anchor to ASP22 rather than assume new cap contacts.', 'Prefer a specific alcohol-liability hypothesis over assigning an uncontacted substituent a unique pocket destination; tautomer-dependent anchor described as polar.',intent_kind='metabolism',intent_target='')
edit(831,'The coumarin loses one methyl and gains bromine at a different aromatic position, potentially removing a benzylic oxidation site while redistributing substituent bulk. Both mapped edit-site atoms lack protein contacts within the reported cutoff, so the unchanged coumarin should preserve its 3.38 Å polar anchor to ASN220 rather than assume bromine compensation.', 'Name both positional changes and keep the specific metabolic objective tentative; zinc is not an intent target.',intent_kind='metabolism',intent_target='')
edit(832,'Methylating the tetrahydroisoquinoline carbon next to nitrogen creates an unspecified stereocentre and could bias its saturated-ring conformation toward the LEU248/ASN258 region. The attachment carbon has no contact within the reported cutoff, so the distal sulfamate’s 3.17 Å polar anchor to ASN349 is a recognition feature the altered ring geometry should preserve.', 'Both raw reasonings omit the unspecified new stereocentre; no methyl contact or unique configuration is measured.',intent_kind='pocket',intent_target='LEU248, ASN258')
edit(834,'Adding trifluoroethyl to the free piperazine nitrogen could lower basicity and remove an NH donor to tune permeability. That nitrogen has no protein contact within the reported cutoff, so the unchanged aminothiophene’s 2.77 Å polar anchor to ASP69 is the measured recognition feature this distal modification should preserve.', 'RDKit confirms six-membered piperazine, supporting A over B’s erroneous diazepane assignment.',intent_kind='physchem',intent_target='')
edit(836,'Masking a flavonol phenol as its diphenyl phosphate could test a cleavable delivery modification while removing that hydroxyl donor. This spends the phenol’s 3.21 Å polar contact to GLN189 even though the oxygen persists; the appended phosphate and phenyl rings have no measured contacts, and parent release remains hypothetical.', 'Retain the delivery hypothesis without asserting cleavage; spent correctly represents loss of donor chemistry on a kept oxygen.',intent_kind='physchem',intent_target='')
edit(842,'Replacing the tetrahydroquinoxaline appendage with piperazinone removes a fused phenyl ring and adds a lactam carbonyl, potentially reducing hydrophobic burden to aid solubility. The departing phenyl surface packs against LEU218 and chain-P ARG50, so the exchange spends measured packing while introducing a smaller polar ring with unmeasured recognition geometry.', 'Both labellers misname A’s six-membered benzofused diamine as diazepine; graph analysis establishes tetrahydroquinoxaline.',changed_group='tetrahydroquinoxaline to piperazinone',intent_kind='physchem',intent_target='')
edit(843,'Contracting tetrahydropyran to cyclopropane removes an ether acceptor and reduces scaffold size, potentially favoring permeability while constraining the aniline–amide arrangement. All three deleted atoms lack protein contacts within the reported cutoff, so the remote chloroacetamide-derived 1.83 Å CYS38 linkage is the measured recognition anchor this ring redesign should preserve.', 'B identifies the correct physchem class but needs a specific objective; no positive local contact can be assigned to the deleted atoms.',intent_kind='physchem',intent_target='')
edit(845,'Replacing hydroxymethyl with methylsulfonylmethyl could remove a primary-alcohol oxidation site while retaining acceptor-rich polarity. Neither the original alcohol nor its methylene contacts protein within the reported cutoff, so the benzimidazole’s 3.18 Å polar anchor to ASP22 is the measured recognition feature that the larger, donor-free terminus should preserve.', 'Prefer A’s specific metabolic rationale to B’s unsupported acceptor-rich sulfone recognition toward acidic ASP22.',intent_kind='metabolism',intent_target='')
edit(847,'Replacing the morpholine amide linker with a configured hydroxypropylamine introduces a basic tertiary amine and could increase solubility while relaxing amide restriction. The dimethylmorpholine configurations correspond across the edit; the redesigned linker should preserve the unchanged scaffold’s PHE538 packing, since the mapped site rows do not securely identify the departing carbonyl’s contact.', 'Atom connectivity is not supplied for the CCD labels; O04 cannot securely be called the carbonyl. Use a retained scaffold anchor and disclose this limitation instead of fabricating ownership.',contacts_cited=[contact('C07','PHE538.CZ',3.74,'retained')],intent_kind='physchem',intent_target='')
edit(855,'Adding a second adjacent aryl fluorine could tune sulfonamide acidity and aromatic electronics while leaving the metal-binding head chemically intact. The substituted ring carbon lies against THR200 in A, so fluorination modifies a measured packing boundary; neither the new fluorine’s contact nor any change in coordination is established.', 'Choose B’s specific electronic/acidity hypothesis; metal coordination is not being used as an intended new contact.',intent_kind='physchem',intent_target='')
edit(859,'Two substituent regions change, alongside hydroxypiperidine inversion: methylamino becomes benzylamino and distal piperidine becomes a configured cyclopropyl-substituted spiroamine, potentially preorganizing recognition toward ASP395. A’s remodeled ring region lies against SER511 and its amine salt-bridges to ASP395 at 3.21 Å, so neither that ionic geometry nor the inverted core’s pose should be assumed preserved.', 'B incorrectly marks N20 retained despite ring reconstruction; the mapper omits that chemically perturbed atom. Cite actual ring boundary and benzyl growth point, with the real N20 salt bridge explicitly assigned in prose.',contacts_cited=[contact('C22','SER511.O',3.29,'at_edit_site'),contact('C01','ASP377.OD1',3.35,'at_edit_site')],changed_group='methylamino to benzylamino; distal piperidine to configured cyclopropyl spiroamine; hydroxypiperidine inversion',intent_kind='pocket',intent_target='ASP395')
edit(862,'Replacing the aldehyde-adjacent bromine with methoxy could introduce an ether acceptor for polar recognition toward SER45 while changing aryl electronics. The departing bromine lies against SER45 in A, so the replacement spends that packing element; any new ether hydrogen bond remains a hypothesis, not an inherited bromine contact.', 'A’s SER45 aim is defensible; remove wording implying that even a hypothetical acceptor role requires B measurements.')
edit(866,'Replacing a cyano-bearing pyridine carbon with ring nitrogen gives a monocyano pyrimidine, potentially reducing hydrophobic burden to aid solubility while changing core electronics. The departing ring carbon packs against PHE168 in A, so this scaffold exchange spends a measured aromatic surface and removes a nitrile without establishing a compensating ring-nitrogen interaction.', 'Specify a solubility objective and both components of the scaffold exchange rather than a property-only platitude.',intent_kind='physchem',intent_target='')
edit(868,'Opening the spirocyclobutane warhead connection into an aminomethyl linker and contracting tetrahydropyran to cyclopentane could reduce scaffold complexity and polar burden to favor permeability. A departing cyclobutane carbon lies against ASN42, so linker simplification spends that packing element; the separately deleted ring oxygen has no measured contact to surrender.', 'The physchem hypothesis needs a concrete permeability referent; both distant transformations are retained in the reasoning.',intent_kind='physchem',intent_target='')
edit(870,'Fusing a methylenedioxy ring onto the benzimidazole could reshape packing toward PHE318 while constraining the added oxygen-bearing substituents. One original attachment carbon packs against PHE318 and the other lacks protein contacts within the reported cutoff, so annulation perturbs a measured ring edge without establishing new ether interactions or available room.', 'Choose local packing as the primary aim; oxygen addition does not itself establish metabolic blocking.',intent_kind='pocket',intent_target='PHE318')
edit(871,'Two linkers change: phenoxyethyl becomes phenylsulfonylethyl, and chlorophenylpropionyl becomes chlorophenylthioacetyl, potentially adding sulfone hydration to aid solubility. The replaced methylene packs against LYS34 and the other linker boundary lies against HIS41, so these are separate shape changes with independent contact risks rather than a single matched-pair effect.', 'Name both complete acyl-side-chain edits and the specific solubility objective.',intent_kind='physchem',intent_target='')
edit(872,'Removing both benzyl fluorines and cyclizing the hydroxyethylphenyl arm to indanol could preorganize the alcohol toward ASP30. Defluorination spends A’s packing against PRO81 and ARG8, while the other arm’s hydroxyl has a 2.74 Å polar anchor to chain-B ASP30, so the annulation must rebuild alcohol presentation rather than guarantee retention.', 'Use B’s alcohol-preorganization objective while identifying its actual O08 contact and avoiding a retained fate for a geometrically remodeled group.',intent_kind='pocket',intent_target='ASP30',contacts_cited=[contact('F02','PRO81.CG',2.82,'spent'),contact('F01','ARG8.NH1',3.03,'spent'),contact('C28','LEU76.CD1',3.42,'at_edit_site')])
edit(873,'Four substituent regions change plus pyrrolidine inversion: phenoxy substitution is rearranged, isopropyl is truncated, terminal amine is demethylated, and trifluoromethyl becomes iodine, potentially increasing amine hydration for solubility. The departing fluorinated group packs against MET132, TYR97 and MET105, so those measured surfaces are traded alongside several independent conformational changes.', 'Neither raw accounting cleanly separates all four substituent changes from the additional stereoinversion; make that distinction explicit.',intent_kind='physchem',intent_target='')
edit(875,'Deleting the NH between the ethylene linker and pyrimidine removes a donor and shortens the connection, potentially favoring permeability. That nitrogen contacts heme oxygen at 2.73 Å in A, so the edit spends a measured cofactor-facing polar contact and changes scaffold reach without establishing compensating recognition by the direct carbon linkage.', 'Reliable heme contact is a measured anchor, not an intent target or typed H-bond; preserve its actual owning nitrogen.',intent_kind='physchem',intent_target='')
edit(876,'Replacing acetamido with ethanesulfonamido and separately fluorinating the phenyl ring could tune sulfonyl hydration for solubility while blocking aromatic oxidation. A’s fluorination-site carbon lies against VAL194, so growth perturbs that packing boundary; the original acetamide oxygen lacks protein contacts, and the new sulfonyl oxygens have no measured partners.', 'Preserve both specific plausible objectives with physchem primary and metabolism secondary.',intent_kind='physchem',intent_kind_secondary='metabolism',intent_target='')
edit(877,'Three sites change: both phenyl-linked ethylene spacers shorten to methylene and chlorine becomes methylsulfonyl, potentially increasing hydration for solubility while reducing linker flexibility. One departing linker carbon packs against PHE417, and the sulfone growth boundary packs against PHE416, so the two contractions and substitution carry distinct local geometry risks.', 'Name all three regions and keep the solubility objective specific; no new sulfone contact is measured.',intent_kind='physchem',intent_target='')
edit(881,'Replacing phenoxyethyl carboxamide with carboxylic acid could add ionization for solubility, while fluorophenoxy separately becomes naphthoxy. The deleted phenoxyethyl arm packs against TYR24 and the departing fluorine against ILE38, so acid formation and aromatic expansion trade different measured surfaces; neither new group has demonstrated compensating contacts.', 'Prefer the direct acid-ionization objective while preserving both independent structural trades.',intent_kind='physchem',intent_target='')
edit(883,'Replacing the pyrazolopyrimidine methyl with bromine could remove a heteroaryl methyl oxidation site while testing a more polarizable substituent. The original methyl lies against LYS416, so its packing placement is spent; B also writes the pyrazole NH on the other nitrogen, leaving donor–acceptor presentation dependent on the modeled tautomer.', 'Specify metabolic objective as inference and disclose the actual written tautomer difference without assuming a distinct isolated tautomer.',intent_kind='metabolism',intent_target='')
edit(890,'Adding methylpyrimidinyl to the benzimidazole could extend aromatic packing along the GLU902-facing edge while varying heteroaryl acceptor placement. The original attachment carbon lies against GLU902 in A, so growth may perturb that measured packing boundary; pyrimidine nitrogens have no A-side contacts and are not established donors to the acidic side chain.', 'Both raw readings overemphasize polar recognition toward acidic GLU902 by an acceptor-rich heteroaryl; retain the defensible aromatic-packing aim.',intent_kind='pocket',intent_target='GLU902')
edit(891,'Replacing selenourea selenium with sulfur could simplify synthesis by avoiding organoselenium reagents while retaining the two flanking NH groups. The departing selenium packs against GLN115 in A, so this smaller chalcogen changes a measured linker surface; suspect ILE158 contacts cannot establish preservation of the neighboring aryl geometry.', 'Choose a concrete tentative synthetic objective over unspecified selenium-associated liability; no safety or stability outcome is supplied.',intent_kind='synthesis',intent_target='')
edit(892,'Lengthening the macrocycle’s ethylene dioxy bridge to an E-butenylene bridge and exchanging neighboring methoxy and bridge attachment positions could tune preorganization toward TYR113. A changed carbon lies against TYR113, so both connectivity changes must accommodate that measured surface; the longer bridge supplies neither measured new contacts nor evidence of additional room.', 'Independent graph traversal confirms bridge homologation/unsaturation and neighboring oxygen-vector exchange; MCS alone is not maximal for this macrocycle.',intent_kind='pocket',intent_target='TYR113')
edit(907,'Adding para chlorine while replacing cyclohexane with configured dimethyltetrahydropyran could test LYS122-facing aryl packing and separately preorganize the central ring. The chlorination-site carbon already packs against LYS122 in A, so chlorine growth begins at that measured boundary; ether insertion and two stereodefined methyl additions introduce independent, unmeasured geometry changes.', 'Name the specific LYS122 packing aim and all components of the separate ring redesign; exclude terminal peptide contacts.',intent_kind='pocket',intent_target='LYS122')
edit(908,'Replacing the glutamate side-chain carboxylic acid with tetrazole could preserve an acidic recognition element while avoiding carboxyl conjugation. The departing acid hydroxyl has a 2.81 Å polar contact to SER83 and its other oxygen packs against LEU289, so the bioisostere must rebuild those geometries rather than inherit a measured tetrazole interaction.', 'Use A’s specific tentative conjugation-liability objective and both actual departing oxygen anchors; protonation and rotatable donor geometry remain uncertain.',intent_kind='metabolism',intent_target='',contacts_cited=[contact('O28','SER83.OG',2.81,'spent'),contact('O29','LEU289.CD1',3.4,'spent')])
edit(910,'Replacing the cyano-bearing pyridine carbon with ring nitrogen removes a nitrile and could reduce hydrophobic burden to aid solubility. A’s nitrile nitrogen hydrogen-bonds to the PHE245 backbone at 3.02 Å, so this pyrimidine scaffold exchange spends a measured polar anchor while introducing a differently positioned, unmeasured acceptor.', 'State the specific solubility objective and the actual nitrile H-bond cost, rather than merely a lipophilicity change.',intent_kind='physchem',intent_target='')
edit(915,'Moving the benzyl-ring methoxy from para to meta could redirect its polar vector and alter packing toward chain-B GLU180. A’s methoxy oxygen lies against GLU180, so relocation perturbs that measured group placement; the supplied map instead marks remote ring atoms, which cannot establish the methoxy’s new geometry.', 'Both raw readings rely on mapped core-ring contacts as if they belonged to the methoxy vector. The actual methoxy O17 row is the honest anchor; kept MOVED convention at_edit_site conflicts with its omission from site_of_change and is intentionally recorded.',intent_kind='pocket',intent_target='GLU180',contacts_cited=[contact('O17','GLU180.CG',3.21,'at_edit_site')])
# Pair rejection concerns comparability or medicinal scope, never merely missing intent.
rejects={816:'A nominal methyl is already covalently attached to lysine while B introduces the aldehyde electrophile; the reaction-state/extraction conflict makes the stated forward design unsafe.',839:'Natural deoxynucleoside base comparison without medicinal analogue-design context; retain the correct C5 packing consequence but do not infer an optimization.',846:'Extensive nucleotide base swap is not supported as medicinal analogue design; template/substrate context is absent and cannot be reconstructed.',857:'Natural nucleoside base conversion with no defensible medicinal design context; changed-site packing is still recorded.',874:'B destroys the original ring scaffold in favor of a multiply bridged triene/diazene system, consistent with generated ring-closure corruption rather than a made medicinal analogue.',887:'Sugar phosphate regioisomer comparison with sparse sugar contacts and no medicinal design context; phosphate oxygens move despite omission from the map.',900:'Natural amino-acid versus amine comparison without supported medicinal design context; preserve the actual carboxylation and GLY623 anchor.',906:'Substrate-like nucleoside oxidation lacks medicinal analogue-design context; PHE53 packing survives as the defensible A-side observation.'}
for n,why in rejects.items():
 r=out['P'+str(n).zfill(6)];r.update(verdict='REJECT',why=why,intent='',intent_source='none',intent_kind='',intent_target='');r['notes']+=' Chair rejection: '+why
# Additional audit metadata adjustments do not change correct adopted prose.
for n in [854,885,917]:out['P'+str(n).zfill(6)]['intent_kind_secondary']='physchem' if n!=917 else 'metabolism'
# Chair owns its evidence notes rather than relying on the labellers' computation claims.
for p,r in out.items():
 r['pair_id']=p;r['analogue_smiles']=diffs[p]['smiles'][1]
 if r['intent_source']=='none':r.update(intent='',intent_kind='',intent_target='')
 # Keep only the source's relevant caveat notes and our explicit independent diagnostic.
 r['notes']=r['notes'].replace('A 20-second MCS follow-up completed with 41 atoms.','').replace('A 20-second MCS follow-up completed with 40 atoms.','')
 if p=='P000808':r['notes']='Chair contract: REVIEWER v10, body sha256 ef1dc3588630; CHAIR_FULL read in full before evidence. '+r['notes']+' Kept MOVED atoms use at_edit_site consistently; chemically deleted or donor-destroyed atoms use spent.'
 assert len(r['reasoning'].split())<=70,(p,len(r['reasoning'].split()))
 assert r['reasoning'] and isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
Path('diagnostics/chair_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('Draft',len(out),'records')
from collections import Counter
print(Counter(r['verdict'] for r in out.values()))
print('max words',max(len(r['reasoning'].split()) for r in out.values()))
