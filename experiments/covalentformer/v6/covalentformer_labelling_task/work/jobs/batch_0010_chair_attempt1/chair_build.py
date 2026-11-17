import json,re,copy,hashlib
from pathlib import Path
ids=json.load(open('pair_ids.json'))
A=json.load(open('label_out/raw/batch_0010_labA.json')); B=json.load(open('label_out/raw/batch_0010_labB.json'))
rd=json.load(open('rdkit_diagnostic.json'))
# Explicit independent selection and the evidence deciding each adjudication.
choices='''1038 B No specific purpose distinguishes this multi-site head redesign; B correctly abstains while A overcommits to permeability.
1039 A Both solubility interpretations are reasonable; GLU26 and LYS134 belong to separate retained phenols, not the added morpholine.
1040 B Both identify deacetylation; B also documents the carbonyl's poor backbone geometry correctly.
1041 A Both distinguish methylsulfone replacement from loss of stereochemical specification; the GLN59 anchor belongs to the deleted carboxamide.
1042 A Both recognise ring replacement despite attachment-only mapping; A keeps the aim closest to the measured LEU659 small-ring anchor.
1043 A O-demethylation-site removal is plausible; both exclude suspect LYS12, and the TYR106 row belongs to removed methoxy.
1044 A Both identify spiro lactam closure; A explicitly frames the replacement carbonyl toward GLN550 as an aim.
1045 A TYR604 is a defensible polar-recognition aim; metabolic interpretation is optional, not established.
1046 A Both correctly use the phenolic oxygen as a growth boundary; A additionally discloses donor masking.
1047 B Deletion directly tests the LEU901 chlorine contribution; A's specific solubility purpose is less secure.
1048 A Chemical stability is a plausible objective of replacing selenium with oxygen; metabolism specifically is less secure than A's physchem category.
1049 A Both correctly describe branch homologation and new stereo; ILE84 chain A supplies the actual methyl packing anchor.
1050 B Both edits are real; B treats the LYS122 chlorine contribution as the tested pocket feature rather than presuming a solubility benefit.
1051 B Both identify the oxidisable thioether removal and SER72 packing; B avoids stating metabolic robustness as an achieved result.
1052 B Methylation leaves a donor hydrogen; VAL27 is the changed nitrogen's measured polar partner, not a new methyl contact.
1053 B Ring closure gives a four/six spiro system and makes the cap amide tertiary; B describes both without treating added carbon as measured.
1054 A The deleted indazole acceptor faces PHE712; neither the neighboring nitrogen's TYR628 contact nor its donor chemistry belongs to that removed atom.
1055 B Both identify replacement of the basic morpholine tail with neutral stereodefined glycinamide; VAL39 packing belongs to the removed ring.
1056 B B includes both challenged charge anchors; A's specific new hydrophobic target selection is more speculative.
1057 A Both use an explicitly uncontacted growth carbon and retained acid anchor; torsional bias beside the biaryl junction is plausible.
1058 A Both correctly describe pure phthalimidomethyl growth; aromatic packing toward LEU788 is better supported than an acceptor aim to an aliphatic side chain.
1059 B Both infer oxidation blocking; B adds the independently measured acid/ARG483 anchor without transferring it to fluorine.
1060 A Both name methoxy addition and ring expansion; the LEU659 row is a kept boundary constraint, not evidence of added-carbon packing.
1061 B B explicitly names amide-bearing nitrogen interchange as well as spiro-ring opening, which the two SMILES require.
1062 A Both use interchain ILE46 packing correctly; methyl and chlorine should not be ranked in size from the table.
1063 A Both identify ester replacement and amine-chain homologation; only A supplies a specific physicochemical hypothesis rather than mere balancing language.
1064 B A's hydration/basicity language alone is not a specific objective; B supplies a testable alternative polar-head aim at GLN133.
1065 A Both correctly recognise valine-to-phenylalanine replacement with retained backbone stereo; HIS208 anchors the actual deleted methyl.
1066 B Both infer a more basic solubilising tail; B keeps SER154 donor geometry appropriately qualified.
1067 A Both identify ortho methylation and torsional bias; GLY132 contact belongs to the original aromatic carbon, with no metal evidence supplied.
1068 A Both correctly describe methylene insertion; THR309 and LEU261 anchor a plausible trajectory aim without asserting a new contact.
1069 A Both correctly use a retained lactam anchor because both local site atoms lack contacts; suspect CYS113 cannot support covalency.
1070 A Both identify meta chlorination; LEU380 is a direct boundary anchor, whereas metabolic blocking remains an optional inference.
1071 A Both correctly exchange phenyl for hydroxyl and retain iminosugar configurations; TRP376 packing is spent by the removed phenyl.
1072 B Both identify two sites; B avoids inventing a specific destination for the relocated pyrrole donor beyond the measured LEU505 region.
1073 B TYR598 packing provides a direct shape-testing aim; A's asserted solubility direction is less certain for a sulfur heteroaromatic replacement.
1074 B Both reject uncertain bromine contact; B's acceptor-reorientation hypothesis respects the sulfur/TYR106 polar constraint.
1075 A Both recognise a generated bridged ring graph; neither a parsed SMILES nor attachment-only mapping makes it a defensible medicinal analogue.
1076 B Both recognise exocyclic-to-endocyclic basic nitrogen replacement; B avoids suggesting an extra carbon-amine deletion beyond the ring replacement.
1077 B Acid introduction supports a solubility hypothesis; anionic recognition toward GLU26 is less compelling than the explicit polar-contact cost.
1078 B Both identify difluorophenyl-to-indazole replacement; B gives a chemically sensible aromatic-face aim without claiming new polar contacts.
1079 A Both describe two edits and the LYS122 attachment carbon; A explicitly names the target in its aim.
1080 B Both identify phosphate substrate isomers, not a medicinal design pair; the retained ARG185 anchor cannot establish an alkene-design purpose.
1081 A Both identify two growth sites with preserved core stereo; A explicitly names the aromatic-arm aim and separate GLU481-facing substitution.
1082 A Both identify linker shortening and ring contraction; A supplies a preorganisation hypothesis against actual SER148 packing.
1083 A Both keep the nitro acceptor hypothesis distinct from the original GLN115 carbon-face contact.
1084 A Both distinguish poor NH geometry from a hydrogen bond; A names a plausible nearby aromatic-growth face without transferring the NH contact.
1085 A Both identify shorter pyridylmethyl replacement; A's physicochemical objective is explicit while preserving the measured PHE173 cost.
1086 A Both identify two edits and preserved core stereo; A keeps both ASP377 and ASP395 shape constraints visible.
1087 A Both identify phenyl-to-thiophene replacement and correctly exclude every suspect LYS12 row.
1088 A Both handle spent donor chemistry correctly; A's fused-pyrazole description avoids B's inaccurate pyrazolopyrimidine ring name.
1089 B Both name the two edits and new stereo; B avoids targeting a polar interaction at an aromatic carbon face.
1090 A Both identify adenine-to-hydroxyanisyl replacement and LYS34 cost; A supplies an explicit permeability hypothesis rather than only reducing nitrogen count.
1091 A Both correctly use retained core carbonyl because edited O1 is uncontacted; metabolic conjugation blocking is plausible, not demonstrated.
1092 A Both identify two edits omitted by the multi-site flag; A correctly phrases preservation of the CYS38 bond conditionally.
1093 A Both correctly infer removal of an O-demethylation site; the TRP310 ether row is packing, not a hydrogen bond.
1094 A Both correctly avoid the uncertain deleted bromine and use the retained phenolic polar contact with protonation caution.
1095 A Both identify ring replacement and two stereo specifications; the removed ILE87-facing phenyl supports the cost of introducing a basic ring.
1096 A Both use ASP251's carbon face as a packing aim; aromatic oxidation blocking is possible but optional.
1097 B Direct TYR106 shape testing is better anchored than assigning a specific solubility purpose to thiophene replacement.
1098 A Both identify scaffold fusion rather than simple deletion; torsional restriction does not guarantee conserved sulfonate geometry.
1099 A Both correctly identify cap homologation; the TYR112 contact belongs to A's acetyl methyl, not the newly added branched chain.
1100 B Directly testing minimum aromatic surface at PHE640 is better supported than a specific solubility objective.
1101 B Both correctly spend ionic chemistry despite retaining oxygen; charge masking is an inferred permeability strategy, not measured delivery.
1102 A Both correctly spend LEU75 fluorine packing; A identifies the tested shape/torsional aim without claiming a gain.
1103 A Both identify fluorine-to-acetamido substitution on the retained cyclopropane; TYR112 supports an aim, not a new amide bond.
1104 A Both correctly use retained carbonyl because edited N2 is uncontacted; envelope targets are hypotheses and cannot identify a unique trajectory.
1105 B Both identify two methyl deletions; oxidation-site removal is more specific than simply reducing hydrophobic burden.
1106 A Both identify ethyl and methyl deletion with independent packing costs; all MET163 rows remain barred.
1107 A Both identify fluorocyclopropane-to-acetylazetidine replacement; TYR112 and ASN67 are plausible aims, not new cap measurements.
1108 B Both abstain on nucleotide-base redesign and disclose phosphate encoding change; B identifies 8-oxoguanine more precisely.
1109 A Both correctly exchange cyclopentyl for specified sec-butyl; the measured ILE146/TRP81 surfaces constrain the ring-opening hypothesis.
1110 A Both correctly spend the alcohol donor's GLU366 contact while retaining the ether oxygen as a graph atom.
1111 B Both correctly identify distal phenyl-to-piperazine substitution; introducing an ionisable amine supports a solubility hypothesis.
1112 A Both recognise the nitrogen-orientation change missed by mapping; A follows the instructed legal retained-anchor fallback and documents the omitted nitrogen contact.
1113 B Both abstain on natural nucleotide base exchange; SER458 belongs to the removed guanine amino group, not the new adenine amino group.
1114 A Both identify purine-to-pyrimidine base replacement without a medicinal objective; TRP434 packing supplies an honest surviving observation.
1115 A Both identify two unflagged sites; A supplies a specific aromatic-burden/oxidation hypothesis rather than treating old GLU319 contacts as the new bromine aim.
1116 A Both correctly infer permanent-charge/permeability testing and cite ASP116 on the actual quaternisation nitrogen.
1117 B Both identify oxygen-to-carbon replacement; ether-cleavage liability is a more specific alternative objective than merely lowering polar burden.
1118 A Both identify ring contraction plus four methyl and oxygen removals; A makes its physicochemical objective explicit.
1119 A Both identify CF3-to-cyclopropyl replacement; LYS145/ARG141 packing is not charge recognition and no new ring contact is measured.
1120 B Both identify ethoxy-to-hydroxybutylamino replacement despite oxygen MOVED mapping; B keeps both linkage change and terminal hydration purpose explicit.
1121 B The local deletion directly tests the nitrile's ASN1640 contribution; A's electrophilic-liability and synthesis objectives are possible but less secure.
1122 A A appropriately withholds a directed aim amid terminal/backbone redesign and alcohol/adduct inconsistency; B's proteolytic-stability purpose is not securely established.
1123 B B explicitly names all three aryl edits; A's two-site count compresses three different substitution positions.
1124 A Both use legal boundary packing because deleted heterocycle atoms lack contacts; A supplies the specific donor/acceptor/permeability objective.
1125 A Both identify spacer insertion and halogen substitution; A names their plausible recognition trajectory without using the uncertain urea oxygen.
1126 B B correctly treats this as a biochemical nucleoside-base comparison; A's proposed polar redesign alone does not establish a medicinal design purpose.
1127 A Both correctly use retained THR199 oxygen because growth carbon is uncontacted; different reachable hydrophobic targets are alternative aims, not conflicting measurements.
1128 B Both identify demethylation plus amide interchange; neither equates preserved warhead chemistry with preserved geometry.
1129 B Both identify methyl replacement and new stereo; B's TYR64 aim is anchored more closely than adding a second distant target.
1130 A Both correctly distinguish original aromatic carbon packing from a proposed ortho chlorine contact and torsional effect.
1131 A Both identify chiral lactam replacement; preorganisation of the GLN389-facing arm is a plausible aim, not a measured carbonyl contact.
1132 A Both identify two amino-acid side-chain edits and retained alpha configurations; HIS208 anchors the actual removed isopropyl methyl.
1133 A Both correctly disclose S-to-R inversion as well as CF3 growth; neither assumes retained aryl geometry from a kept atom identity.
1134 A Both identify benzyl-to-direct-indole redesign and preserved stereo; LEU172 packing is on the deleted methylene, not the new ring.
1135 A Both correctly disclose the unflagged unspecified stereocentre and use GLY482 only as an attachment-carbon constraint.
1136 B Both identify diyne formation and silicon methylation; B explicitly distinguishes core CIP priority changes from spatial inversion.
1137 B Both identify acidic tetrazole introduction with linkage change; B appropriately qualifies the LYS68 polar geometry and protonation alternatives.
1138 B Both identify para fluorine-to-methyl replacement; LEU714 supplies the actual removed-fluorine packing anchor.
1139 B Both correctly recognise cage growth from cyclohexane, with measured LEU650 boundary packing rather than new bridge contacts.
1140 A Both infer conjugation blocking, but B incorrectly calls this the remaining phenol; another phenol remains in B.
1141 A Both correctly locate the CYS261 backbone contact on the cap carbonyl and keep sulfur capture an aim; A explicitly states the missing sulfur-proximity evidence.
1142 A Both disclose heteroaryl replacement and stereo inversion; A clearly distinguishes the removed amino donor from the new lactam acceptor.
1143 B Both correctly avoid spending an unmeasured NH hydrogen bond; at_edit_site describes the actual retained nitrogen's packing.
1144 B B correctly cites the changed methyl's real cofactor row; the star flag bars a cofactor intent target, not a valid measured consequence anchor.
1145 A Both abstain on a sparse phthalate comparison; neither demonstrates a medicinal design purpose despite chemically valid esterification.
1146 A Both identify polar-handle relocation and functional replacement; A provides a specific solubility hypothesis rather than generic hydration language.
1147 B Both identify two edits and new R centre; B includes both changed-site environments with correctly separate atom ownership.
1148 A Both recognise the malformed single-bond sulfur representation; neither silently normalises it into a conventional sulfoximine.
1149 A Both correctly identify 2-oxo-to-hydrazino replacement on a designed bisphosphonate analogue, distinct from a natural nucleotide swap.
1150 B Both identify coupled redox changes and new ring-junction stereo; B avoids interpreting altered core CIP labels as independent inversions.
1151 A Both identify fluorothiophene bridge replacement; A's proposed shape/electronic aim is tied to SER925/VAL950 without inventing a sulfur contact.
1152 A Both use the TYR98 carbon-face anchor correctly; oxidation blocking is possible but unnecessary to the supported packing hypothesis.'''
config={}
for line in choices.splitlines():
 n,l,why=line.split(' ',2); config[f'P{int(n):06}']=(l,why)
assert set(config)==set(ids)
respat=re.compile(r'\b[A-Z]{2,3}\d+\b')
def residues(s):return set(respat.findall(s or ''))
out={}
reject={1075,1080,1108,1113,1114,1122,1126,1145,1148}
for p in ids:
 l,why=config[p]; selected=A[p] if l=='A' else B[p]; r=copy.deepcopy(selected)
 r['verdict']='REJECT' if int(p[1:]) in reject else 'ADOPT'
 r['intent']=r['reasoning'].split('. ')[0] if r['intent_source']=='inferred' else ''
 r['why']=why
 same=residues(A[p].get('intent_target'))==residues(B[p].get('intent_target'))
 shared=bool(residues(A[p]['reasoning'])&residues(B[p]['reasoning']))
 r['labellers_same_intent_target']=same;r['labellers_shared_prose_residue']=shared
 af=A[p];bf=B[p]
 dif=[]
 if af['intent_source']!=bf['intent_source']:dif.append(f"source A={af['intent_source']}, B={bf['intent_source']}")
 if af.get('intent_kind')!=bf.get('intent_kind'):dif.append(f"primary kind A={af.get('intent_kind') or 'empty'}, B={bf.get('intent_kind') or 'empty'}")
 if not same:dif.append(f"target sets A={sorted(residues(af.get('intent_target')))}, B={sorted(residues(bf.get('intent_target')))}")
 if not dif:dif.append('Raw source, primary kind and target residue sets agree')
 dif.append('Raw prose shares '+(', '.join(sorted(residues(af['reasoning'])&residues(bf['reasoning'])))) if shared else 'Raw prose has no named residue in common')
 r['disagreement']='; '.join(dif)+'. '+why
 # Keep relevant caveats, replace inherited analysis claims with our own results.
 note=re.sub(r'RDKit:.*','',r.get('notes','')).strip()
 note=re.sub(r'Contract v10.*?\.(?: |$)','',note)
 d=rd[p]
 audit=f"Independent chair RDKit: formulas {d['formula'][0]} -> {d['formula'][1]}; rings {d['rings'][0]} -> {d['rings'][1]}; order-sensitive ring-complete MCS {d['MCS_atoms']} atoms"+(' (timed out; not a maximum)' if d['MCS_timeout'] else '')+f"; potential stereo {d['stereo'][0]} -> {d['stereo'][1]}."
 r['notes']=(note+' '+audit).strip()
 if r['verdict']=='REJECT':r['why']+=' Pair rejected: '+{1075:'generated bridged-ring topology does not support a credible medicinal analogue.',1080:'substrate-isomer comparison has no supported medicinal design interpretation.',1108:'natural nucleotide/base comparison lacks the context needed for a medicinal design interpretation.',1113:'natural nucleotide/base comparison lacks a medicinal design objective.',1114:'natural nucleotide/base comparison lacks a medicinal design objective.',1122:'backbone/terminal redesign and inconsistent alcohol/adduct encoding prevent a reliable directed interpretation.',1126:'biochemical nucleoside/base comparison does not establish a medicinal analogue design.',1145:'sparse phthalate evidence does not establish a medicinal design comparison.',1148:'sulfur bonding is not a conventional medicinal functional group as encoded.'}[int(p[1:])]
 out[p]=r
out[ids[0]]['notes']='Contract v10, body sha256 ef1dc3588630; verified using body from line 8. '+out[ids[0]]['notes']
# MOVED convention is based on kept atom identity, never on measured preservation in B.
out['P001048']['notes']+=' Chair convention: MOVED atoms use at_edit_site, unless the cited contact chemistry is destroyed (spent); mapping omissions are described explicitly.'
# Write private review draft, not the deliverable.
json.dump(out,open('chair_draft.json','w'),indent=2,ensure_ascii=False)
print('draft records',len(out))
print('body hash',hashlib.sha256(''.join(open('briefs/REVIEWER.md').readlines()[7:]).encode()).hexdigest())
