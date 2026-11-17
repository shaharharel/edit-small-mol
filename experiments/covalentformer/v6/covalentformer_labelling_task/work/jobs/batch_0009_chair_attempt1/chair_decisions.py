import json,re,copy
from pathlib import Path
A=json.load(open('label_out/raw/batch_0009_labA.json'))
B=json.load(open('label_out/raw/batch_0009_labB.json'))
IDS=json.load(open('pair_ids.json'))
G=json.load(open('graph_diagnostics.json'))
# Each selection follows independent review of this packet and both molecular graphs.
choices='''923|B|Both correctly anchor carbamate homologation on the original alkoxy carbon; B states the stereochemical conservation explicitly.
924|A|A appropriately abstains on the combined aryl redesign; B's metabolic hypothesis is possible but does not explain chlorine relocation. The unusual covalent row does not establish an ordinary aryl reaction mechanism.
925|A|Both local anchors are correct; A offers the specific aromatic oxidation objective, whereas B emphasises a possible packing experiment. Neither demonstrates chlorine accommodation.
926|B|Both identify benzyl growth and indole regioisomerism. B correctly keeps both affected interfaces explicit without implying measured benzyl contacts.
927|B|Both correctly distinguish the original ALA87-facing carbon from the new pyrazolylamino atoms; B's local anchor suffices.
928|B|Both describe both methylation sites and a plausible torsional aim. The acid's presentation can change; methyl contacts remain unmeasured.
929|B|Both see the meta-to-ortho halogen substitution; B's reduction of halogen and lipophilic burden is a defensible property objective without assigning a new pocket contact.
930|B|Both correctly identify the inserted ethylene linker; B additionally recognises loss of anilide conjugation and anchors the kept donor geometry.
931|A|Both correctly recognise that acetylation leaves an NH donor. A gives the specific permeability objective and does not classify the surviving nitrogen as deleted.
932|A|Both correctly anchor para chlorination on the original aryl carbon. A adds the unchanged covalent linkage as a conditional preservation constraint; terminal peptide contacts are excluded.
933|A|Both infer aromatic oxidation blocking and use the true fluorination site. A's separate phosphonate salt bridge is a valid preservation constraint, not fluorine evidence.
934|A|Both correctly identify amine-to-alcohol substitution and unassigned stereochemistry. A supplies a protein anchor without making the heme contact the rationale.
935|R|Both find deaza replacement plus methoxy addition. B's property objective is more cautious than A's specific packing aim, but the ether is introduced, not retained from A.
936|R|Both cite the correct growth carbon, but neither PRO85 backbone nitrogen nor the displayed GLY109 oxygen supports a new nitrile hydrogen-bond objective. An electronic/basicity aim is more defensible.
937|A|Both correctly anchor on the benzimidazole carbon. A's additional HIS905 aim is permitted by the close envelope, and its piperazine salt bridge is a separate expected anchor.
938|A|Both identify C8 methylation; A's glycosidic conformational aim is more directly connected to this edit than B's oxidation-blocking hypothesis.
939|B|Both correctly infer removal of an O-dealkylation site. B includes both methoxy oxygen and methyl contacts with the correct ownership and cautious Tyr-donor wording.
940|A|Both identify two bromination sites and both original carbon anchors. A keeps the larger-substituent proposal an aim without numerical packing prose.
941|A|Both correctly identify para nitration. A's THR217-directed polar aim is allowed by the close envelope; the pre-existing ALA213 hydrogen bond belongs to the core.
942|B|Both correctly describe the ethynylindazole-to-difluorophenyl switch and loss of the ARG1227-facing nitrogen. B makes the removal of donor/acceptor functionality clear.
943|A|Both identify cyanoacetamide formation; A connects the new acceptor aim to both local residues and preserves ownership of the old amide NH contact.
944|B|Both recognise nitrogen incorporation into azetidine rather than simple carbon deletion. B avoids implying that covalent geometry is undisturbed by the linker reconstruction.
945|B|Both describe defluorination and NH-to-O substitution. B correctly notes that the removed linker nitrogen has no measured hydrogen bond to transfer.
946|R|Both identify defluorination plus alcohol stereoinversion. B's explicit O08 citation is chemically honest but outside the supplied site list; A avoids that audit mismatch. The final reasoning preserves the stereo cost with legal fluorine anchors.
947|B|Both correctly identify the position change, lost basic ring and new alcohol stereocentre. ARG50 is corroborated by the multi-chain pocket, not reassigned to the new hydroxyl.
948|B|Both correctly identify 4-dimethylamino to stereodefined 3-hydroxyl substitution. The removed N-methyl contact belongs to the lost group, not the new alcohol.
949|B|Both cite real nitrile packing. B's permeability hypothesis is a specific property aim; no measured nitrile hydrogen bond or covalent mechanism is supported.
950|X|Both recognise the guanine/adenine and phosphate-bridge changes and abstain on intent. This dinucleoside biochemical comparison is not a supported medicinal optimisation example.
951|A|Both identify the full side-chain replacement and two new stereocentres. A explicitly identifies the moved oxygen and does not pretend atom identity preserves its donor/acceptor geometry.
952|B|Both correctly distinguish planar amide from tetrahedral sulfonamide. B anchors on both removed sulfonyl oxygens without implying the new carbonyl inherits them.
953|X|A's abstention is preferable to B's generic less-polar nucleoside hypothesis because the saturated ethyl SMILES and terminal covalent row give an unresolved reaction-state comparison.
954|B|Both identify sulfur replacement by N-butynyl pyrrole. B's narrower LEU267 aim is directly tied to the removed sulfur's local interface; the alkynyl arm remains unmeasured.
955|A|Both correctly identify sulfonamido substitution and independent chlorination, and exclude suspect ARG404. A's ASP476 donor aim and PRO431 packing aim distinguish the two changes.
956|B|Both correctly mark the kept oxygen's donor chemistry spent upon etherification. B states the conjugative-metabolism aim without assigning any new arm contact.
957|R|Both identify second aryl chlorination and the correct PHE319-facing carbon, but their named fused heterocycle is inaccurate. The final wording simply identifies the aryl thioether.
958|B|Both correctly describe pentyl-to-adamantylethyl replacement, with the only local anchor on the kept proximal chain. The uncontacted deleted atoms do not license a room claim.
959|B|Both correctly identify stereodefined tether methylation and TYR113 packing at the old methylene. The conformational aim does not establish methyl packing in B.
960|A|Both support a solubility aim and retained GLU26 anchor because the growth carbon has no contact. A uses prospective rather than achieved property language.
961|B|Both recognise prolyl deletion and stereocentre loss. B's synthesis simplification is especially concrete for removal of the chiral peptidic appendage.
962|A|Both correctly identify the added basic piperidine and its GLN309-facing growth point. A states solubility as an aim, without claiming any new salt bridge.
963|B|Both correctly identify cyclopentyl-to-cyclobutyl contraction, not methyl deletion. The removed methylene's TRP81 packing is the direct cost.
964|B|Both correctly identify the entire substituted aniline replacement, spent methyl packing and kept NH donor geometry. The added basic ring supports a solubility aim.
965|A|Both correctly identify ortho methoxy growth and the original GLU95-facing carbon. A's torsional aim and nearby THR96 region are plausible, but no methoxy contact is measured.
966|R|Both correctly identify stereodefined sulfur oxidation. The rewritten aim specifies aqueous solubility rather than leaving increased polarity as the purpose itself.
967|A|Both find the unflagged two-site edit and loss of the chiral hydroxy ring. A correctly distinguishes the uncontacted hydroxyl from the removed ring-carbon packing.
968|A|Both correctly identify phenyl-to-2-pyridyl replacement. A does not promote the carbon's TYR106 packing into a new nitrogen hydrogen bond; all LYS12 rows remain excluded.
969|B|Both identify a plausible nosyl protection step rather than inventing a pocket target. The edited amine is uncontacted; the pyrazole donor is a valid preservation anchor.
970|B|Both correctly describe phenyl-to-morpholine replacement and a solubility objective. The lost aromatic contacts are not credited to the saturated heterocycle.
971|A|Both correctly identify fluorination and the VAL73-facing aryl carbon. A offers a specific oxidation-blocking aim and excludes the uncertain phosphorus row.
972|B|Both recognise bond saturation despite MOVED tags. B's alkene oxidation objective is plausible; both old linker-carbon contacts are properly at the edit site.
973|B|Both correctly identify sulfur-to-oxygen substitution and sulfur oxidation liability. B also correctly notes that the changed CIP label does not represent geometric inversion.
974|B|Both correctly identify the 3-pyridyl arm and local GLU1141 packing. This is a property-driven acceptor substitution, without a supported new nitrogen interaction.
975|A|Both describe methyl-to-cyclopropyl replacement and both old local anchors. A separates rigid apolar extension from any measured new-carbon contact.
976|B|Both correctly identify alpha methylation and an unassigned new stereocentre, absent from the packet's stereo warning. The old methylene anchors the GLU363 trade.
977|A|Both correctly anchor ring methylation at SER144. A's independent HIS163 carbonyl contact is a conditional preservation constraint, not methyl evidence.
978|B|Both correctly identify the full anilino substitution, spent methyl and kept donor contact. This packet was independently checked despite matching chemistry elsewhere.
979|A|Both identify two-methylene homologation and ring oxygen insertion. A retains the measured CYS38 linkage only as a geometric constraint, not a claim that the longer tether reproduces it.
980|A|Both correctly identify ortho trifluoromethoxy addition and lack of a local contact. A phrases aromatic oxidation blocking prospectively and uses the separate amino anchor.
981|X|Both correctly flag the new bridged unsaturated ring topology as generated-looking, not a routine substituent edit. Independent RDKit ring sizes support rejecting the pair pending structure validation.
982|B|Both see fluorine-to-methoxy substitution. B targets the directly evidenced lost fluorine interface, rather than treating the mapper's neighboring carbon contact as a methoxy measurement.
983|B|Both correctly recognise sulfonyl-to-methylene replacement and the two spent oxygen contacts. Changed amine electronics prevent assuming unchanged sulfonamide recognition.
984|B|Both correctly identify terminal nitrile extension and anchor on the original tail carbon. The nitrile acceptor's recognition remains an aim, not a contact with HIS345 oxygen.
985|B|Both correctly identify oxygen insertion and chlorine removal. Both old interfaces are genuine; no new ether hydrogen bond is licensed by those packing rows.
986|R|Both identify the distant chiral spiroamine and benzothiophenylmethylamino changes. A provides the stronger owned-site anchors; final wording ties aromatic growth explicitly to LEU409 rather than leaving broader packing generic.
987|B|Both correctly identify meta-tetrazole to para-hydroxymethyl and lost acidic functionality. Neither may transfer tetrazole packing to the relocated alcohol.
988|B|Both correctly identify chiral amino-alcohol amide replacement of the morpholinoethyl tail. B's local LYS54 aim stays conditional and both cited contacts belong to removed morpholine atoms.
989|B|B is correct that this is tetrahydroquinoline; A incorrectly calls the six-membered fused N-ring a benzazepine. Both correctly identify the ILE219-facing chlorination point.
990|B|Both recognise spirocycle replacement plus NH-to-O substitution. B's synthesis simplification is plausible and its spent PHE119 anchors do not assume retained warhead presentation.
991|B|Both identify sulfur replacement and O-demethylation. B correctly assigns the old sulfur and terminal methyl packing separately, without inventing a new alcohol contact.
992|A|Both correctly identify bromination and HIS219 packing at the original aryl carbon. A avoids the flagged terminal LEU421 and keeps the bromine interaction hypothetical.
993|R|Both identify tail shortening and stereodefined cyclopropanation. Neither single-site interpretation suffices; final wording avoids overassigning the two changed-region contacts to a specific transformed subfragment.
994|R|Both identify N-methyl to C-methyl indazole. A notes ring reorientation and mapper errors; B is more cautious about polarity. Final reasoning includes the N-regiochemical change and avoids treating the conserved sulfonamide as physically moved.
995|B|Both identify four methyl deletions plus NH-to-O substitution, despite the absent transformation flag. The LEU218 contact is a genuine removed-methyl anchor; terminal VAL595 is excluded.
996|A|Both identify dehalogenation, methoxy addition and stereoinversion. A honestly abstains; B's less-halogenated geometry restates the edit without a specific property objective.
997|B|Both correctly recognise bond saturation rather than relocation. B's specific alkene oxidation objective is plausible and the two old carbon contacts remain local anchors.
998|B|Both identify amino-to-aminomethyl homologation and the actual old donor's ASP70 contact. B conservatively calls the rotatable-donor interaction polar and keeps the new amine geometry prospective.
999|A|Both identify the tertiary-amide cap replacement, N-demethylation and alpha methylation with two new stereocentres. A's aim explicitly names the local ILE56/LYS54 region.
1000|R|Both identify alkyl contraction plus hydroxyethylaryl-to-indanol closure. A avoids a false retained alcohol citation; final wording includes the reported stereochemical reorganisation without treating CIP comparison across ring closure as simple inversion.
1001|A|Both identify NH-to-O and separate cyclohexyl amination. No listed edit atom has a usable contact, so A's unchanged chloroacetamide donor is the justified anchor.
1002|B|Both identify thienyl-to-methoxyphenyl replacement and exclude LYS12 artifacts. B's thiophene oxidation objective is concrete, while A's pocket extension is a possible alternative.
1003|B|Both identify acetyl-to-N-phenyltriazole-carbonyl replacement. B anchors the spent methyl at ARG415 and leaves all new ring contacts hypothetical.
1004|B|Both identify aryl fluorination with a specific oxidation-blocking objective. The old ILE109-facing carbon is the correct growth-site anchor.
1005|A|Both correctly identify chlorination plus tether homologation and both original local contacts. A phrases the two aims explicitly without claiming new-atom contacts.
1006|A|Both correctly identify N-ethyl-to-N-propyl homologation and the terminal carbon's TYR139 packing. This is a growth aim, not a measured propyl interaction.
1007|B|Both identify two distant edits despite the missing flag. B correctly assigns the removed amine to LEU218 and the chlorination boundary to LYS122.
1008|R|Both identify tether contraction, diol stereochemistry and aryl ether relocation. B's hydration aim is plausible but both readings underdescribe the aryl methoxy/ether positional rearrangement; final reasoning names all three regions.
1009|A|Both identify C8 methylamino growth; A's CYS226/ASN224 polar aim is allowed and excludes the GLU67 terminus. The old carbon contact and separate ribose anchor remain correctly owned.
1010|A|Both identify morpholinopropyl extension and its solubility aim. A explicitly preserves the distinction between original methyl packing and unmeasured new-ring contacts.
1011|X|Both correctly flag methyl SMILES versus an imine-length LYS122 linkage and the new aldehyde. This reaction-state/direction inconsistency prevents a positive design example; direction is not reversed.
1012|B|Both correctly identify indoline alpha methylation and the new unassigned stereocentre. The old PHE268-facing methylene is the direct local anchor.
1013|B|Both identify ortho difluoromethyl to meta nitrile. B's property aim is more defensible than A's specific new pocket target; suspect ARG404 cannot support compensation.
1014|B|Both identify the entire tail reconnection, not just piperidine growth. B's solubility/protonation aim is chemically plausible and the TRP1816 anchor belongs to the affected old tail.
1015|A|Both correctly identify isoquinoline amination. A adds the real VAL123 core contact as a separate preservation constraint and excludes the uncertain THR183 row.
1016|B|Both identify acid esterification and oxygen symmetry. B cautiously describes charge masking without asserting an observed salt bridge or an acid donor loss not supported by the row.
1017|A|Both identify linker homologation, morpholine demethylation and oxime inversion. Independent RDKit bond stereochemistry confirms Z-to-E; A states all three changes and both local anchors.
1018|B|Both identify C-linked imidazole to N-linked pyrazole, not simple N relocation. B's ionisation objective avoids assigning an acceptor interaction to incompatible ASP322.
1019|X|Both recognise the unusual hydroxylated conjugated eight-membered annulation. Independent graph/ring comparison supports rejecting the generated-looking pair rather than rationalising the topology.
1020|B|Both correctly identify three changes, including phenol introduction missing from the printed two-cluster summary. B connects these to aromatic burden and hydration using the true deleted-region anchors.
1021|B|Both correctly mark the charge-pair chemistry spent on a kept oxygen. B appropriately treats the histidine charge assignment cautiously; the ester is not credited with retaining an ionic interaction.
1022|B|Both identify linker NH-to-O and distal phenyl-to-trifluoromethoxy. The cited old nitrogen and aromatic carbon contacts are spent, and the objective is reduced basicity/aromatic burden.
1023|B|Both correctly identify the contiguous basic-tail deletion. B explicitly notes the newly available piperazine NH; the deleted-tail GLU1820 contact is the correct cost.
1024|X|Both correctly identify pigment conjugation/reaction-state changes, not a medicinal analogue objective. The covalent boundary and restored unsaturation raise a direction conflict; unverified residues are excluded.
1025|B|Both identify all three peptide changes and the alcohol extraction mismatch. B's synthetic simplification is plausible; the reasoning does not invent an aldehyde warhead from the covalent row.
1026|B|Both identify methyl-to-N-methylpyrazolyl replacement and uncontacted edit atoms. B's THR301 aim is allowed by the close envelope; the piperidine salt bridge is a conditional preservation anchor.
1027|A|Both correctly identify the contiguous ortho-cyclobutylphenyl extension. A's additional HIS905 aim is plausible and the independent piperazine anchor remains conditional.
1028|B|Both correctly identify indolyl-to-ortho-tolyl substitution and donor removal. The lost indole nitrogen/carbon contacts cannot be reassigned to the new methyl.
1029|B|Both correctly identify chlorine-to-methylthio replacement. B explicitly recognises the longer rotatable substitute and uses the true spent chlorine anchor.
1030|R|Both identify ortho methoxy growth. A's permeability aim is weak for an ether addition, while B's GLN161 target is a retained contact without a local directional basis; the final record abstains on intent and preserves the real core polar anchor.
1031|A|Both correctly identify methylisoxazole replacement. B incorrectly says ring size changes: both fused rings are five-membered; A's size-conserving description is correct.
1032|B|Both identify coumarin oxygen to quinolinone NH. B's polarity/tautomer objective is more cautious than A's MET67-directed donor aim; the old oxygen's packing is correctly spent.
1033|A|Both correctly identify propionyl ethyl-to-adamantyl replacement. A's broader close-envelope packing aim is allowed; the old tail anchor does not establish cage accommodation.
1034|A|Both correctly identify substantial aryl-carboxamide growth. A's independent ASN100 donor anchor remains a prediction and is not attached to the new ring.
1035|R|Both identify propargyl-to-benzyl and the spent FAD linkage. Neither metabolism nor off-target selectivity is established by the packet; the final pocket aim tests noncovalent TYR398 recognition while explicitly giving up the measured cofactor linkage.
1036|A|Both correctly identify spiroazetidine closure and chain contraction. A additionally names NH loss and treats the old CYS38 linkage as a geometric constraint rather than guaranteed preservation.
1037|A|Both correctly identify para iodine growth. A's close-envelope THR217 aim and separate core hydrogen bond are defensible; no iodine or halogen bond is measured.'''
D={}
for line in choices.splitlines():
 n,sel,why=line.split('|',2); k='P'+n.zfill(6);D[k]=(sel,why)
assert set(D)==set(IDS)
respat=r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL|FAD)\d+\b'
def residues(s):return set(re.findall(respat,s or ''))
O={}
for k in IDS:
 sel,why=D[k]; src=A[k] if sel=='A' else B[k]
 if sel in ['R','X']: src=A[k]
 d=copy.deepcopy(src)
 t=Path('packets/'+k+'.txt').read_text()
 assert A[k]['analogue_smiles']==B[k]['analogue_smiles']==re.search(r'analogue SMILES: (.+)',t).group(1)
 d['verdict']='REWRITE' if sel=='R' else 'REJECT' if sel=='X' else 'ADOPT'
 d['why']=why
 ta,tb=residues(A[k].get('intent_target','')),residues(B[k].get('intent_target',''))
 pa,pb=residues(A[k]['reasoning']),residues(B[k]['reasoning'])
 d['labellers_same_intent_target']=ta==tb
 d['labellers_shared_prose_residue']=bool(pa&pb)
 d['disagreement']=('Raw target sets: A={'+', '.join(sorted(ta))+'}; B={'+', '.join(sorted(tb))+'}. ' if ta!=tb else 'Raw intent-target residue sets agree. ')
 if A[k]['intent_source']!=B[k]['intent_source'] or A[k]['intent_kind']!=B[k]['intent_kind']:
  d['disagreement']+='A intent '+A[k]['intent_source']+'/'+(A[k]['intent_kind'] or 'empty')+'; B intent '+B[k]['intent_source']+'/'+(B[k]['intent_kind'] or 'empty')+'. '
 d['disagreement']+=('Raw reasonings share named residue(s): '+', '.join(sorted(pa&pb))+'. ' if pa&pb else 'Raw reasonings share no named residue. ')+why
 d['intent']= '' if d['intent_source']=='none' else d['reasoning'].split('. ')[0]+'.'
 # Chair-owned notes replace rather than copy the raw readers' graph interpretations.
 g=G[k]
 d['notes']='Independent chair RDKit comparison: formula '+g['formula'][0]+' -> '+g['formula'][1]+'; rings '+str(g['rings'][0])+' -> '+str(g['rings'][1])+'; stereocentres '+str(g['stereo'][0])+' -> '+str(g['stereo'][1])+'; exact-bond complete-ring MCS '+str(g['mcs_atoms'])+' atoms'+(' (timed out; lower bound)' if g['timeout'] else '')+'.'
 if 'relaxed_mcs_atoms' in g:d['notes']+=' Relaxed-ring, any-bond MCS '+str(g['relaxed_mcs_atoms'])+(' atoms (timed out; lower bound).' if g['relaxed_timeout'] else ' atoms.')
 if k==IDS[0]:d['notes']='Contract v10, body sha256 ef1dc3588630; independently read before evidence. '+d['notes']
 O[k]=d
# Explicit repairs are authored below; adopted reasonings remain verbatim.
def repair(n,text,kind=None,target=None,contacts=None,note='',intent=None):
 k='P'+str(n).zfill(6);d=O[k];d['reasoning']=text
 if kind is not None:
  d['intent_source']='inferred' if kind else 'none';d['intent_kind']=kind;d['intent_target']=target or '';d.pop('intent_kind_secondary',None)
 if contacts is not None:d['contacts_cited']=contacts
 d['intent']=intent if intent is not None else (text.split('. ')[0]+'.' if d['intent_source']=='inferred' else '')
 if note:d['notes']+=' '+note

def contact(a,p,v,f):return dict(ligand_atom=a,partner=p,distance_A=v,fate=f)
repair(935,"Replacing the pendant 4-pyridyl with 3-methoxyphenyl could reduce ring basicity and tune permeability while moving the acceptor vector. The old pyridyl nitrogen packs against LEU380 and the methoxy growth-site carbon against MET434, so this two-feature redesign trades local complementarity without demonstrating a new ether hydrogen bond.",'physchem',contacts=B['P000935']['contacts_cited'])
repair(936,"Adding a nitrile to the aminopyrazole could lower the heterocycle's basicity through electron withdrawal while retaining the fused aromatic arm. The substituted pyrazole carbon packs against PRO85 in A, so cyanation changes a contacting edge; that proline backbone nitrogen does not establish a donor partner for the new nitrile.",'physchem',contacts=B['P000936']['contacts_cited'],note='PRO85.N is a proline amide nitrogen, not an NH donor; no nitrile H-bond aim is inferred from it.')
repair(946,"Removing both benzyl fluorines and inverting the indanol alcohol could test a different alcohol presentation toward ASP30 while reducing fluorinated bulk. A's fluorines pack against GLY49 and ARG8, so defluorination spends those contacts, while inversion puts the alcohol's original ASP30 hydrogen-bond geometry at risk rather than preserving it.",'pocket','ASP30',contacts=A['P000946']['contacts_cited'],note='Alcohol stereo edit is omitted from site_of_change; O08 has an unflagged 2.44 A ASP30.OD2 row, but is not cited retained. Legal fluorine anchors carry the audit; the prose records the additional stereo cost.')
repair(957,"Adding a second chlorine to the aryl thioether could extend dispersion packing toward PHE319 while retaining the fused heterocyclic core. The original aryl growth carbon already packs against PHE319, so chlorination probes that interface; any contact made by the new halogen remains a design aim rather than a measurement.",'pocket','PHE319',contacts=B['P000957']['contacts_cited'])
repair(966,"Oxidising the macrocyclic thioether to a stereodefined sulfoxide could increase aqueous solubility through added polarity while changing linker geometry. A's sulfur packs against ALA556, so oxidation perturbs a contacting segment and creates a sulfur stereocentre; the added oxygen has no measured interaction that would establish compensation for that change.",'physchem',contacts=B['P000966']['contacts_cited'])
repair(986,"Two distant edits replace dimethylpiperidine with a chiral spiroamine and methylamino with benzothiophenylmethylamino, plausibly preorganising the basic tail and extending aromatic packing toward LEU409. A's removed tail carbons pack against GLU481 and TRP431, while the other growth-site carbon packs against LEU409, so both interfaces require reassessment.",'pocket','LEU409',contacts=A['P000986']['contacts_cited'])
repair(993,"Two edits shorten pentyl to propyl and replace the cis diaryl alkene with stereodefined cyclopropane, plausibly restricting the aryl geometry and removing an alkene oxidation site. A's affected regions pack against VAL571 and ALA475, so the combined redesign trades existing complementarity while introducing two new stereocentres.",'metabolism',contacts=A['P000993']['contacts_cited'])
repair(994,"Changing N-methylindazole to a C-methyl NH-indazole also reorients the ring nitrogens, plausibly tuning ionisation and donor presentation. The original N-methyl packs against GLU203, so that contribution is spent; the new ring NH cannot inherit the sulfonamide's separate GLU199 interaction or be assigned a measured contact in A.",'physchem',contacts=[contact('C9','GLU203.CD',3.42,'spent')],note='The mapper marks sulfonamide N MOVED although the sulfonamide is chemically conserved; the actual indazole N-regiochemistry and N-to-C methyl change control this reading.')
repair(1000,"Two changes contract the branched alkyl arm to isobutyl and cyclise the hydroxyethylaryl group into stereodefined indanol, plausibly preorganising the alcohol toward ASP30. Removed alkyl carbons pack against ILE50 and PRO81 in A, so trimming spends those contacts while ring closure reorganises the alcohol geometry rather than establishing its retention.",'pocket','ASP30',contacts=A['P001000']['contacts_cited'],note='The alcohol O08 has a 3.41 A ASP30.OD2 row but is omitted from site_of_change; its changed ring context precludes a retained citation. The S/R flag across new substituent topology is not by itself proof of simple geometric inversion.')
repair(1008,"Three changes contract the macrocycle tether, install a stereodefined vicinal diol and rearrange the aryl ether/methoxy positions, plausibly increasing hydration while changing conformational bias. A's removed tether carbon packs against ILE122 and its moved ether against LYS121, so the redesign trades existing complementarity without demonstrating contacts for either new hydroxyl.",'physchem',contacts=B['P001008']['contacts_cited'],note='Actual graphs show aryl substituent positional rearrangement as well as tether contraction and alkene-to-diol conversion; the printed edit clusters understate the changes.')
repair(1030,"Adding ortho methoxy to the benzyl ring introduces an ether acceptor and may bias the benzyl torsion, but A does not identify a specific design aim. The attachment carbon has no contact within the reported cutoff, while the unchanged pyrazole's 2.91 Å HIS160 polar contact remains a constraint to preserve.",'',contacts=A['P001030']['contacts_cited'],note='A permeability objective is ambiguous for this addition; GLN161 contacts another retained side-chain carbon and supplies no local directional basis for assigning the methoxy aim.')
repair(1035,"Replacing N-propargyl with benzyl could test noncovalent aromatic recognition toward TYR398 instead of cofactor trapping. It removes the terminal carbon carrying A's 1.53 Å FAD601 covalent linkage, while the kept adjacent methylene packs against TYR398; the benzyl ring's ability to compensate remains an aim rather than a measured interaction.",'pocket','TYR398',contacts=A['P001035']['contacts_cited'],note='FAD is a cofactor, not an intent target; its unflagged covalent row is the measured spent linkage. Both raw reasonings name FAD601, which counts as a shared named residue for the input-agreement measurement even though it is not an amino acid. Suspect PHE103 and TRP119 excluded. No off-target selectivity or metabolic outcome is supplied.')
# Pair-level rejections still retain their strongest nonempty structural reading.
for n in [950,953,981,1011,1019,1024]:
 k='P'+str(n).zfill(6);O[k]['verdict']='REJECT';O[k]['intent_source']='none';O[k]['intent_kind']='';O[k]['intent_target']='';O[k]['intent']='';O[k].pop('intent_kind_secondary',None);O[k]['notes']+=' REJECT: '+D[k][1]
# Explicit mapper, reaction-state and special-environment disclosures.
notes={
924:'MOVED convention throughout: at_edit_site for a kept relocated atom, unless its contact chemistry is destroyed. Actual aryl substitutions exceed the mapper summary; C6 covalent LYS12 geometry is inconsistent with a normal written aromatic scaffold, so no mechanism is inferred. Deposition direction remains unchanged.',
925:'ROOM PROBE CONTRADICTS THE EDIT: no accommodation or room conclusion drawn.',
926:'Two-day deposition order is weak. Both amino-acid side-chain growth and indole attachment regiochemistry are real.',
928:'Both symmetric methylation sites described; symmetry makes individual ring-atom correspondence arbitrary.',
934:'B retains an unassigned stereocentre, rather than losing the ability to be chiral. N29 is uncontacted; C29 faces heme, so a protein preservation anchor is used.',
950:'Dinucleoside base recognition and phosphate extension change together. Exact MCS timed out; the explicit guanine-to-adenine and bridge edits are independently apparent in the SMILES.',
953:'The triazole-bearing ethyl terminal carbon is covalently modelled to chain-C CYS5 despite saturated ethyl SMILES. No new electrophile in B justifies reversing or assigning direction_conflict solely from this substitution.',
955:'ARG404 is suspect due to omitted F14 clash; its C13 contact is not an anchor. Both fluorines are removed chemically even though F14 is missing from the table.',
956:'Kept O29 loses its donating hydrogen upon etherification, so spent describes chemistry, not deletion.',
960:'Growth-site C1 is uncontacted; retained phenolic anchor is justified. Uncertain Mn row is excluded; metals are not intent targets.',
967:'Actual graphs show methoxy homologation plus hydroxycycloheptyl-to-cyclohexyl contraction; the site mapper underdescribes the two-site edit.',
968:'LYS12 is suspect throughout; none of its distances or contacts underpins this reasoning.',
969:'Amine protection is inferred from the para-nitrobenzenesulfonyl cap, not supplied rationale; edited N20 has no contact, so the independent pyrazole anchor is justified.',
972:'MOVED tags represent alkene bond-order change, not literal positional relocation.',
973:'The adjacent carbon CIP label changes from S to R because sulfur-to-oxygen changes priority; local stereochemical geometry in the SMILES is conserved.',
976:'Alpha methylation creates an unspecified stereocentre although no STEREO flag is printed.',
980:'Growth-site C2 is uncontacted; the retained amino anchor is justified without inferring exposure.',
981:'B has new 10-, 9- and 4-membered ring topology replacing conventional aromatic connectivity; it appears structurally generated rather than a defensible made analogue.',
989:'The fused nitrogen ring has six atoms: tetrahydroquinoline, not benzazepine.',
991:'A remote propanamide SMILES and CYS797 covalent row are inconsistent as unreacted chemistry; the local sulfur/ether edit is still interpretable without assigning a warhead identity.',
995:'Four methyl removals and NH-to-O replacement are two decisions despite absence of a multi-transformation flag; VAL595 terminus contacts excluded.',
996:'Both ortho halogens are removed, ortho methoxy is introduced, and the benzylic centre is inverted. The latter is omitted from site_of_change.',
1001:'All listed edit atoms are uncontacted; the retained chloroacetamide donor anchor is necessary, not an unrelated substitute for a usable local row.',
1002:'LYS12 contacts are suspect and excluded; the aromatic ring exchange and methoxy group are both included.',
1007:'Two distant edits despite no TWO TRANSFORMATIONS flag; terminal VAL595 and uncertain ASN42 row are excluded.',
1009:'GLU67(B) is a flagged terminus; it cannot justify the polar growth aim.',
1011:'direction_conflict true: methyl SMILES versus LYS122 imine-length linkage suggests reaction/adduct extraction mismatch relative to the aldehyde in B. No order reversal.',
1012:'Unassigned new stereocentre is real despite absent STEREO flag.',
1013:'Both fluorines are removed; F14 is omitted due to a clash and ARG404 is suspect. No new nitrile contact is measured.',
1014:'Actual graph reconnects the thiazole directly to piperazine and relocates the piperidine arm, not merely adding atoms at the mapper attachments.',
1016:'Acid oxygen correspondence is symmetry-arbitrary; no definite protonation assignment or specific acid donor loss is inferred.',
1017:'RDKit confirms oxime STEREOZ -> STEREOE, plus homologation and removal of two morpholine methyl stereocentres; tetrahedral flags alone miss the bond stereo edit.',
1019:'Independent RDKit finds the new nonaromatic conjugated eight-membered ring fused to pyrazole. B appears structurally generated; no synthetic fiction used. Heme is not an intent target.',
1020:'Phenol introduction is a third actual edit beyond the two printed distant clusters. O36 is uncertain and excluded.',
1021:'The O15 salt-bridge typing assumes histidine protonation; charge-paired contact is reported as the table assignment. Esterification destroys that ionic chemistry on a kept oxygen.',
1024:'direction_conflict true: the restored terminal unsaturation and cysteine-bound state may reflect chromophore/adduct chemistry. ASP69 and GLU65 identities are unverified and excluded; stated order is not reversed.',
1025:'Alcohol SMILES versus CYS25 linkage is the known extraction defect. Geometry follows the row; chemical group naming follows the written primary alcohol, never an invented aldehyde warhead.',
1026:'Both listed edit atoms lack contacts; retained piperidine salt bridge is the justified preservation anchor.',
1031:'Both old and new fused rings are five-membered; heteroatom replacement, aromaticity and methyl addition change without ring expansion.'}
for n,note in notes.items():O['P'+str(n).zfill(6)]['notes']+=' '+note
# Do not carry an optional secondary kind unsupported by the adopted intent.
O['P001004'].pop('intent_kind_secondary',None)
# Shape and packet-row validation, without consulting the original batch.
row=re.compile(r'^(\S+)\s+\S{1,2}\s+(\S+\.\S+)\s+\S+\s+([0-9.]+)\s+\S+\s*\|\s*(.*)$')
cont=re.compile(r'^\s+(\S+\.\S+)\s+([0-9.]+)\s+\S+\s*\|\s*polar partner:\s*(.*)$')
for k,d in O.items():
 assert d['pair_id']==k and d['reasoning'] and len(d['reasoning'].split())<=70,(k,len(d['reasoning'].split()))
 rows=[];owner=None
 for l in Path('packets/'+k+'.txt').read_text().splitlines():
  m=row.match(l)
  if m:owner=m[1];rows.append((owner,m[2],float(m[3]),m[4]))
  else:
   m=cont.match(l)
   if m:rows.append((owner,m[1],float(m[2]),m[3]))
 for c in d['contacts_cited']:
  hits=[r for r in rows if r[0]==c['ligand_atom'] and r[1]==c['partner'] and abs(r[2]-c['distance_A'])<0.005]
  assert hits,(k,c)
  assert not any('uncertain' in r[3] or 'SUSPECT' in r[3] for r in hits),(k,c)
 assert type(d['labellers_same_intent_target']) is bool and type(d['labellers_shared_prose_residue']) is bool
 assert d['intent_kind'] or d['intent_source']=='none'
# Private draft; final save occurs only after its review.
Path('chair_draft.json').write_text(json.dumps(O,indent=2,ensure_ascii=False)+'\n')
print('Draft records',len(O))
from collections import Counter
print('Verdicts',Counter(x['verdict'] for x in O.values()))
print('Length range',min(len(x['reasoning'].split()) for x in O.values()),max(len(x['reasoning'].split()) for x in O.values()))
print('Agreement targets/prose',sum(x['labellers_same_intent_target'] for x in O.values()),sum(x['labellers_shared_prose_residue'] for x in O.values()))
