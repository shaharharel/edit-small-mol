import json,re,copy,hashlib
from pathlib import Path
A,B=[json.loads(Path(f'label_out/raw/batch_0011_lab{x}.json').read_text()) for x in 'AB']
G=json.loads(Path('graph_diagnostics.json').read_text())
# Choices are chair decisions following sequential packet and graph review.
chooseB={1173,1174,1175,1182,1185,1190,1191,1200,1209,1212,1215,1216,1217,1221,1222,1225,1232,1237,1240,1245,1252,1261,1262,1264,1266}
why={
1153:'A correctly identifies a permeability-oriented amide-to-methyl simplification and cites the removed carbonyl polar partner; B adds a valid packing observation.',
1154:'Both identify the dimethylamide-to-imidazole substitution. ASP608 and SER611 are permitted nearby aim targets; the removed carbonyl is a real ILE607 packing anchor.',
1155:'The C-to-N heterocycle edit and boundary contact are clear, but a specific design objective cannot be distinguished from generic polarity tuning.',
1156:'Both correctly include aromatic-ring saturation in addition to CF3 removal, which the site list omits; F3 is a real removed-group anchor.',
1157:'Both identify alcohol-bearing growth from a gem-methyl and a solubility hypothesis. A also records the newly unspecified chroman stereocentre and symmetry ambiguity.',
1158:'Both read the tertiary-to-secondary amide replacement and newly specified R centre correctly; A gives the concise valid GLU71 packing trade.',
1159:'Both correctly read sulfonamide replacement and N-demethylation. A acknowledges the rotatable serine donor without claiming an observed replacement interaction.',
1160:'Both identify the fused ketone formation and fluorinated-tail loss. Ring preorganization is plausible; the three-day deposition interval weakens temporal interpretation.',
1161:'Both correctly describe para aryl growth with an ortho-fluorinated new phenyl and attribute HIS208 packing only to A\'s original phenyl carbon.',
1162:'Both correctly identify the arm replacement. B\'s reduced-ether permeability hypothesis is more directly supported than assigning a particular oxidative pathway; ASN141 is cross-chain.',
1163:'Both read the positional change correctly. A\'s physicochemical interpretation is plausible, while B\'s pocket interpretation is an alternative hypothesis rather than measured recognition.',
1164:'Both correctly identify ester growth and preserve the distinction between PHE160 packing at the original ring carbon and prospective ester recognition.',
1165:'Both correctly identify cyclic carbamate formation from N-acetylindoline and the acetyl methyl packing sacrificed to ring closure.',
1166:'Both identify both independent edits. B cites both the fused-ring and CF3 surfaces; A is adequate with one real changed-site anchor and both sites named.',
1167:'Both recognize ring aromatization omitted by the mapper. B supplies the more relevant original cyclohexyl contact; its kept ring atom is an edit-site anchor rather than a deleted atom.',
1168:'Both correctly read tetrazole-to-nitrile truncation and a permeability hypothesis; LEU380 is packing, not a polar bond.',
1169:'Both correctly describe annulation and the sacrificed methyl contact. A\'s group name avoids B\'s misleading aminomethylpyridine wording.',
1170:'B is right to abstain on a combined intent for debromination plus stereoinversion. The bromine row is uncertain, but the stereogenic carbon has a usable ARG13 packing row omitted by the mapper.',
1171:'Both correctly identify meta methoxy growth and unchanged R stereochemistry; TYR36 contact belongs to A\'s phenyl carbon.',
1172:'Both correctly identify CF3 growth at the LEU901-facing aryl boundary and phrase its additional contacts as prospective.',
1173:'B identifies the actual removed piperidine contact, whereas A relies on a boundary. Aryl symmetry makes the apparent interchange of the cyclooctylamino arm non-independent.',
1174:'Both describe both edits and correctly use a retained carbonyl because listed edit atoms have no contacts. A specific permeability/solubility aim is preferable to generic polarity tuning.',
1175:'Both correctly describe macrocycle contraction. Deleted linker atoms lack contact rows; retained TYR113 polar recognition is a pose constraint, not a measured B contact.',
1176:'Both correctly identify pyrrole-to-pyrazole replacement and NH/acceptor redistribution; original ring carbons have LEU353 packing rows.',
1177:'Both identify the distal head replacement and permeability hypothesis. All changed-site close rows are barred terminal-peptide contacts, justifying the retained CYS38 anchor.',
1178:'Both correctly identify the acid-to-chiral phenylglycine ester amide replacement; the original acid oxygen, not the new arm, owns VAL333 packing.',
1179:'Both correctly describe lactam N-methyl extension to but-3-enyl, anchored on the original methyl\'s PRO1527 packing.',
1180:'Both correctly identify ortho methoxy growth on the benzylamide ring and its prospective torsional/packing aim beside TRP1143.',
1181:'Both correctly identify methyl growth ortho to the acid and local SER508 packing; the new methyl has no A-side contact.',
1182:'B\'s repositioned polar-vector hypothesis is defensible; A\'s claim that hydroxymethyl is less conjugatable is insufficiently specific because benzyl alcohol also supports conjugation and oxidation.',
1183:'Both correctly identify indole fluorination with a plausible aromatic-oxidation-blocking aim and an original aryl-carbon packing anchor.',
1184:'Both correctly identify benzodioxole annulation. PRO38 is a real attachment-site packing anchor; ether interactions remain prospective.',
1185:'Both correctly identify replacement of two phenols with one carboxyl group and ionization/solubility tuning. B avoids an unrecorded basic-site target.',
1186:'Both correctly identify N-propyl growth at the lactam nitrogen and original N-methyl packing against PHE45.',
1187:'Both correctly treat the large two-site amidate masking as a coherent permeability prodrug strategy, not a size-based rejection; the phosphonate ion pair is spent.',
1188:'Both identify N-substituent extension and diamide-linker contraction. ARG252 is a growth-boundary contact only; unexplained CYS255 geometry is not rationalized as an invented warhead.',
1189:'Both correctly identify aryl bromination and use ARG415 packing at the original aryl carbon without asserting a halogen bond.',
1190:'Both correctly identify aldehyde reduction plus debromination and loss of aldehyde covalent chemistry. B\'s physchem classification fits reduced electrophilicity more directly than A\'s metabolism classification.',
1191:'Both read cyclopropyl-to-N-acetylpiperidinyl expansion correctly. B emphasizes physicochemical tuning; the chair makes the solubility hypothesis explicit without claiming a new amide contact.',
1192:'Both correctly read N-methyl-to-N-benzyl extension, with the original methyl packing against GLU203 as an edit-site anchor.',
1193:'Both identify pyrrolidinyl-to-cyclopropyl replacement and a permeability hypothesis; the removed atoms have no contacts, justifying the phosphonate LYS211 anchor.',
1194:'Both identify methylene deletion plus stereodefined carboxamide growth. A names a permitted GLU1820 aim; only the deleted linker\'s TRP1816 packing is measured.',
1195:'Both describe the complete morpholinoethyl-to-chiral aminoalcohol amide replacement. A uses the removed morpholine oxygen\'s own VAL39 packing.',
1196:'Both correctly identify cyclopropylmethylamino-to-isopropylamino replacement, not deletion alone, and anchor it on departing ring packing.',
1197:'Both correctly identify the dimethylamino solubility handle; its attachment carbon has no contact row and the covalent aldehyde carbon is untouched.',
1198:'Both identify methyl-to-fluorine substitution and benzylic oxidation blocking. The supplied site anchor is used for the removed methyl, with no claim that B preserves its contact.',
1199:'Both identify the longer diol tether and aryl substitution rearrangement beyond the mapper\'s sparse description; new stereocentres prevent confident pose retention.',
1200:'Both correctly identify n-propoxy-to-isopropoxy branching. Neither specific oxidative pathway is established; the chair states a conformational aim and uses the core contact only as a constraint.',
1201:'Both correctly identify benzofurazan-to-carboxyphenyl replacement and spend its actual ring N/O polar contacts. The uncertain second ring nitrogen is excluded.',
1202:'Both identify ring expansion and N-isobutyl truncation. A\'s physicochemical interpretation is plausible but requires a specific solubility objective; the unexplained tolyl covalent row is not used.',
1203:'A is right on position: the new chlorine is para to the benzyl carbon, not meta as B says. Both correctly identify the new ortho nitrile and spent original chlorine packing.',
1204:'Both identify benzylamino truncation and pyridyl-to-fluorophenyl replacement. A uses a genuinely removed ring atom; the chair makes permeability the explicit primary hypothesis.',
1205:'Both correctly identify the 4-pyridylethyl extension plus diamide contraction. The measured ARG252 packing belongs only to the original N-substituent carbon.',
1206:'Both correctly identify deamination and a donor-burden/permeability trade against the measured GLU190 polar contact.',
1207:'Both correctly identify lactam N-alkylation with a chiral aminoalcohol amide arm and loss of its original NH character; ASP167 is a boundary packing anchor.',
1208:'Both correctly identify gem-difluorination with a plausible oxidation-blocking aim; the measured ILE219 contact belongs to the original methylene.',
1209:'Both correctly identify spiro-ring contraction and head demethylation, including loss of specified stereocentres. B covers both deleted ring packing anchors.',
1210:'Both correctly identify cyclopropyl fluorine-to-nitrile replacement; TYR112 proximity is packing and licenses an aim rather than a demonstrated nitrile bond.',
1211:'Both correctly identify para F-to-OMe and stereochemical specification, not creation of a previously nonexistent centre.',
1212:'Both identify anilinopiperidine-to-dimethylaryloxy head replacement and a plausible permeability aim; barred terminal-peptide contacts do not substitute for a pocket anchor.',
1213:'Both correctly identify indole bromination and original aryl-carbon CYS118 packing as the growth boundary.',
1214:'Both identify both arm replacements and the F-to-Cl change. Actual ether/halogen rows are cited without treating suspect manganese geometry as a rationale.',
1215:'B is right that A\'s starting ring is pyrrolidine, not the piperidine named by A. Both correctly recognize ring contraction and separation of methyl and hydroxyl across adjacent stereocentres.',
1216:'Both correctly describe chlorination plus cyclohexane-to-tetramethyltetrahydropyran conversion; B clearly separates the aryl contact from the remodeled ring.',
1217:'Both correctly identify nitrogen deletion as a six-to-five-membered ring contraction and removal of a basic centre, with no changed-site contacts.',
1218:'Both correctly identify cyclopentyl-to-ethyl replacement plus piperazine alkylation. The mapper calls a deleted cyclopentyl carbon an attachment point; B\'s spent interpretation follows the actual graph.',
1219:'Both correctly recognize methyl relocation. B offers ILE301 as an alternative nearby aim, but A confines its hypothesis to the directly supported original ILE222 face.',
1220:'B correctly prioritizes the actual aromatic-to-saturated ring change and its ILE22 packing. A correctly includes that edit but unnecessarily retreats to a distant core anchor because the mapper omits the ring atoms.',
1221:'Both correctly identify the full head replacement and stereo loss; B also anchors the changed naphthyl surface against PRO167.',
1222:'Both correctly treat bis-phosphorothioate formation and phosphorus stereochemical specification as a coherent cleavage-resistance strategy rather than a nucleotide-swap rejection.',
1223:'Both identify three changed sites despite the two-group flag. A supplies a clear MET72 packing aim and excludes unreliable CYS12-region measurements; metabolic protection is a possible secondary hypothesis.',
1224:'Both correctly identify sulfate removal and the anionic-anchor trade; A is sufficient with the actual removed sulfate oxygen\'s ARG246 salt bridge.',
1225:'Both correctly identify both edits. B describes CF3-to-CF2Ph directly, avoiding possible ambiguity in a benzyl shorthand.',
1226:'Both correctly identify the methylaminoethyl solubility handle and use a separate retained ALA251 carbonyl anchor because the growth nitrogen lacks contacts.',
1227:'Both correctly identify hydroxybutyl-to-phenyl replacement. A sufficiently describes the local LEU30 packing trade and preorganization aim.',
1228:'Both correctly identify alpha methyl branching and the new unspecified stereocentre. B\'s PRO201 packing hypothesis is more directly grounded than assigning a specific oxidative liability.',
1229:'Both correctly identify ethoxy-to-thiazolylmethoxy replacement with the removed terminal methyl\'s TRP683 packing.',
1230:'Both correctly identify aza-ring nitrogen relocation and original CYS239 polar proximity. The moved atom is at_edit_site, without a retention claim.',
1231:'Both correctly include both stereoinversions in addition to methoxy growth, despite the site list only describing growth.',
1232:'Both correctly identify both debrominations and phenol relocation and exclude uncertain changed-site rows. The chair abstains on a specific combined aim rather than using halogen burden as a purpose.',
1233:'Both correctly identify spirocyclobutane growth from indoline and its PRO287 attachment boundary.',
1234:'Both correctly identify tether contraction plus aryl methyl addition despite the sparse site map; A preserves the boundary role without overidentifying it as a newly grown methyl contact.',
1235:'Both correctly identify para fluorination and a plausible aromatic oxidation-blocking aim, anchored to A\'s aryl-carbon HIS250 packing.',
1236:'A is right that bromine is para to the benzyl carbon; B incorrectly calls it meta. Both correctly identify ortho chlorine replacement by isobutyl.',
1237:'Both correctly read acetyl-to-cyclopropanecarbonyl replacement. B\'s local packing hypothesis is better grounded than A\'s unsupported specific metabolic shielding claim.',
1238:'Both identify alkyl shortening, both defluorinations and indanol inversion. The chair uses the direct PRO81/VAL82 packing hypothesis without claiming a physicochemical outcome.',
1239:'Both identify CHF-to-CF2 bridge fluorination and loss of bridge stereochemistry. This is a specific electronic analogue edit, not a base/template swap; ARG183 is a valid neighboring constraint.',
1240:'Both reasonings correctly call the spiro ring cyclobutane, but A\'s changed_group incorrectly calls it cyclopentane. B is consistent across prose and audit fields and names both regions.',
1241:'Both correctly identify secondary alcohol formation and the new R centre. B\'s ASP30 presentation hypothesis is more directly supported than assigning reduced primary-alcohol oxidation.',
1242:'Both identify the remodeled head including primary-amine removal, ring oxygen, two methyls, linkage exchange and specified stereo. No usable site contact exists.',
1243:'Both correctly identify phenethylamino growth and original pyridyl TRP310 packing, with no room assertion despite the room-probe caveat.',
1244:'Both correctly identify chlorine-to-methyl substitution and separate terminal-ring ethyl growth. A makes a plausible biaryl torsion/packing hypothesis.',
1245:'Both identify pyridine nitrogen relocation omitted by the site map. B accurately describes its positional relationship; the neighboring MOVED carbon is a legal packing anchor.',
1246:'Both correctly identify para methyl growth on the anilinothiazole phenyl and original CYS4 packing; no directed sulfur interaction is claimed.',
1247:'Both correctly identify CH2-NH-C(O) insertion rather than simple pendant growth; the original phenyl boundary owns HIS49 packing.',
1248:'Both correctly identify sulfoxide deoxygenation plus carboxyphenyl growth and sulfur stereo loss. A anchors both changed regions and keeps new acid recognition prospective.',
1249:'Both correctly identify linker contraction plus two fluorinations and a plausible aromatic-oxidation-blocking aim; the removed linker\'s LEU291 packing is real.',
1250:'Both correctly identify two-methylene linker shortening and four head methyl additions; the original linker owns PHE119/ILE168 packing.',
1251:'A correctly includes junction regiochemistry as well as NH insertion and methyl addition; B\'s prose omits the positional change. A gives the fuller graph reading.',
1252:'Both correctly identify Br-to-OH substitution. B supplies a specific SER45-directed polar aim instead of generic hydrophobic-burden tuning.',
1253:'Both correctly identify phenyl growth at a chain-B GLN59 packing boundary and acknowledge that the interface\'s biological role is unestablished.',
1254:'Both independently identify the generated-ring defect. RDKit confirms new 9/10-membered rings and loss of the original benzene scaffold; this pair is rejected rather than rationalized.',
1255:'Both correctly include methoxy-to-CF3 replacement and genuine stereoinversion. A\'s O-dealkylation-blocking hypothesis is chemically specific and the actual ether polar contact is spent.',
1256:'Both correctly identify F-to-Cl replacement and a LEU337 packing hypothesis, without claiming a halogen bond.',
1257:'Both correctly identify the chloromethoxyphenyl-to-thienyl replacement and spend actual ether/halogen contacts. A gives a specific local shape aim; no stereoinversion occurs.',
1258:'Both correctly identify methyl-to-chlorine replacement and a plausible benzylic oxidation-blocking aim with the methyl\'s actual THR236 packing.',
1259:'Both correctly identify methoxy growth on the piperidine-linked indole; GLU902 contact belongs to the original aryl carbon.',
1260:'Both correctly identify connector rewiring and relocation of both amide connections rather than simple chain growth. Original ILE168 packing supplies the local constraint.',
1261:'B correctly avoids A\'s erroneous oxazinone ring name: the actual core has a five-membered oxazolone ring. Both correctly identify indole fluorination and retained specified stereo.',
1262:'Both correctly identify free piperazine N-methylation and a permeability hypothesis. B\'s fixed-backbone GLU63 anchor avoids relying on a histidine-state-sensitive polar assignment.',
1263:'Both correctly identify gem-dimethyl replacement with spiro N-methylpiperidine and a solubility hypothesis; the removed methyl groups own ILE185/PRO266 packing.',
1264:'Both identify anilino-to-aryloxy exchange and para chlorination. B avoids A\'s undefined restoration/compensation framing and explicitly separates the uncontacted NH from aryl growth.',
1265:'Both correctly identify pyrimidinedione chlorination and a prospective SER144 packing aim, without assigning an observed contact to chlorine.',
1266:'Both correctly identify replacement of the amino-bearing ring carbon with oxygen, removing the primary amine; no changed-site close contact exists.',
1267:'Both identify amino N-methylation but overstate donor reduction: primary and secondary amines each retain a donor site. The chair uses steric/polar presentation at SER280 as the aim.'
}
D={}
for k in A:
 n=int(k[1:]); src=B if n in chooseB else A; r=copy.deepcopy(src[k]); r['verdict']='ADOPT'; r['why']=why[n]
 ra=set(re.findall(r'\b[A-Z]{3}\d+\b',A[k].get('intent_target',''))); rb=set(re.findall(r'\b[A-Z]{3}\d+\b',B[k].get('intent_target','')))
 pa=set(re.findall(r'\b[A-Z]{3}\d+\b',A[k]['reasoning'])); pb=set(re.findall(r'\b[A-Z]{3}\d+\b',B[k]['reasoning']))
 r['labellers_same_intent_target']=ra==rb; r['labellers_shared_prose_residue']=bool(pa&pb)
 r['disagreement']=f"Raw targets: A={sorted(ra)}, B={sorted(rb)}; prose overlap={sorted(pa&pb)}. "+why[n]
 r['intent']= re.split(r'\bplausibly\b',r['reasoning'],maxsplit=1)[-1].split('. ')[0].rstrip('.') if r['intent_source']=='inferred' else ''
 # Carry only relevant input caveats; graph results below are this chair's own diagnostics.
 r['notes']=r.get('notes','')+f" Chair RDKit: formula {G[k]['formula'][0]} -> {G[k]['formula'][1]}; ring sizes {G[k]['rings'][0]} -> {G[k]['rings'][1]}; MCS {G[k]['mcs_atoms']} atoms"+(' (time-limited lower bound)' if G[k]['timeout'] else '')+'.'
 D[k]=r

def rewrite(n,reason,kind=None,target=None,intent=None,contacts=None,notes=''):
 r=D[f'P{n:06d}'];r['reasoning']=reason;r['verdict']='REWRITE'
 if kind is not None:r['intent_kind']=kind;r['intent_source']='inferred' if kind else 'none'
 if target is not None:r['intent_target']=target
 if intent is not None:r['intent']=intent
 if contacts is not None:r['contacts_cited']=contacts
 if notes:r['notes']+=' '+notes

def contact(a,p,d,f):return dict(ligand_atom=a,partner=p,distance_A=d,fate=f)
rewrite(1155,"Replacing the pendant N-linked triazole with tetrazole exchanges a ring carbon for nitrogen without changing ring size, but no specific design aim is recoverable from this evidence. The removed carbon has no contact within 4 Å in A; the adjacent aryl boundary packs against ASP175, constraining how the altered heterocycle can be presented.",kind='',target='',intent='')
# Prefer the chemically changed ring over a distant retained anchor despite mapper omission.
r=D['P001162'];r.update(copy.deepcopy(B['P001162']));r.update(verdict='ADOPT',why=why[1162],intent='Favor permeability by removing an ether acceptor and shortening the flexible arm.');r['disagreement']=D['P001162'].get('disagreement','') or why[1162]
rewrite(1167,"Replacing cyclohexylmethyl with para-hydroxymethylbenzyl adds an alcohol and aromatizes the ring, plausibly seeking greater aqueous solubility with a more rigid arm. A's original cyclohexyl carbon lies against MET434, so the planar aromatic replacement challenges that packing geometry; the terminal hydroxyl has no measured A-side partner.",kind='physchem',target='',intent='Add an alcohol to favor aqueous solubility while rigidifying the ring.',contacts=[contact('C13','MET434.SD',3.96,'at_edit_site')],notes='Chair citation exception: the mapper omits ring aromatization; C13 is a kept atom whose bonding changes, so at_edit_site describes the chemistry despite absent site membership.')
rewrite(1170,B['P001170']['reasoning'],kind='',target='',intent='',contacts=B['P001170']['contacts_cited'],notes='Chair citation exception: C8 is the stereoinverted centre omitted from site_of_change; spent means its original stereochemical packing geometry is challenged, not that carbon is deleted.')
rewrite(1174,"Two edits demethylate the aryl ether and replace sulfonylpiperidine with diethylsulfonamide, plausibly introducing a phenolic donor to favor aqueous solubility while changing ring flexibility. The listed removed atoms have no contacts within 4 Å in A; the unchanged ketone's 2.98 Å polar contact to ASN140 is a pose constraint the redesigned substituents should preserve.",kind='physchem',target='',intent='Favor aqueous solubility through a phenolic donor while changing sulfonamide flexibility.')
rewrite(1191,"Expanding cyclopropylamino to N-acetylpiperidin-4-ylamino adds a neutral amide, plausibly seeking greater aqueous solubility while enlarging the saturated substituent. A's cyclopropyl carbons lie against VAL116 and ASN118, so ring expansion challenges those packing geometries; the new acetyl group has no measured polar partner in A.",kind='physchem',target='',intent='Add neutral amide polarity to favor aqueous solubility.')
rewrite(1200,"Branching the indole's n-propoxy substituent to isopropoxy plausibly tests a more compact, less flexible ether arm without changing composition. The edited propyl atoms have no contacts within 4 Å in A, so the unchanged indole's 2.75 Å polar proximity to THR137 is a pose constraint rather than evidence that branching creates a pocket contact.",kind='pocket',target='THR137',intent='Test whether compact branching preorganizes the ether arm while preserving the core pose.',notes='The indole NH is not a conventional acceptor; the THR137 row is described only as polar proximity, not a hydrogen bond. No particular metabolic pathway is established.')
rewrite(1202,"Replacing N-isobutylpiperazine with N-methyldiazepane shortens the hydrophobic N-substituent while expanding the ring, plausibly seeking greater aqueous solubility without removing the basic nitrogen. The departing isobutyl carbon packs against LEU218 in A, so the redesign challenges that hydrophobic contribution while changing amine spacing and conformational freedom.",kind='physchem',target='',intent='Reduce the hydrophobic N-substituent to favor aqueous solubility while retaining a basic centre.')
rewrite(1204,"Two edits replace benzylamino with methylamino and pyridyl with fluorophenyl, plausibly favoring permeability through removal of a ring acceptor while reducing aromatic bulk at the other terminus. A's departing pyridyl carbon packs against SER511, so that surface changes alongside the truncated amino substituent; this pair cannot isolate either contribution.",kind='physchem',target='',intent='Favor permeability by removing the pyridyl acceptor while truncating the other aromatic arm.',notes='MOVED kept atoms, when cited, use at_edit_site throughout this file; this does not predict retention of their geometry.')
# C12 is chemically removed despite the supplied attachment-point label.
r=D['P001218'];r['contacts_cited'][0]['fate']='spent';r['verdict']='REWRITE';r['notes']+=' Chair follows actual cyclopentyl-to-ethyl deletion over erroneous attachment-point role.'
rewrite(1220,"Replacing para-methoxyphenyl with cyclohexyl removes an ether acceptor and aromaticity, plausibly favoring solubility by reducing the planar aromatic burden while retaining a bulky substituent. A's phenyl carbon packs against ILE22, so saturation challenges that original packing geometry; the cyclohexyl ring's preferred conformation and contacts remain unmeasured.",kind='physchem',target='',intent='Reduce planar aromatic burden to explore aqueous solubility.',contacts=[contact('C18','ILE22.CD1',3.23,'at_edit_site')],notes='Chair citation exception: site_of_change lists only methoxy loss and omits aromatic-to-saturated ring conversion; C18 is a kept ring atom with changed bonding and original geometry at risk.')
rewrite(1223,"Three edits add stereodefined alpha fluorine to propionyl, cyanomethyl to piperazine, and chlorine to naphthyl, plausibly testing additional packing toward MET72 at the best-supported site. A's naphthyl growth carbon packs against MET72; the unreliable CYS12-overlapping acyl region cannot support a measured rationale for fluorination.",kind='pocket',target='MET72',intent='Test expanded naphthyl packing toward MET72; the combined edits do not isolate that aim.')
# B supplies a directly anchored packing hypothesis for alpha branching and alcohol methylation.
for n in (1228,1241):
 k=f'P{n:06d}';old=D[k];new=copy.deepcopy(B[k]);new.update({f:old[f] for f in ('why','disagreement','labellers_same_intent_target','labellers_shared_prose_residue')});new['verdict']='ADOPT';new['intent']='Test branched substituent geometry toward '+new['intent_target']+'.';new['notes']+=' Chair RDKit independently confirms formula, ring and stereo changes as recorded in graph_diagnostics.json.';D[k]=new
rewrite(1232,"Removing both bromines and relocating the phenol from ortho to para changes three aryl sites, but the evidence does not establish a specific combined design aim. The changed groups have only absent or uncertain contacts in A, leaving the unchanged acid's 3.40 Å LYS15 salt bridge as a geometric constraint the redesigned ring should preserve.",kind='',target='',intent='')
# Fix A's erroneous audit name without altering B's correct complete reading.
D['P001240']['changed_group']=B['P001240']['changed_group']
D['P001254']['verdict']='REJECT';D['P001254']['intent']='';D['P001254']['why']+=' B appears structurally generated rather than a comparable made analogue; no positive medicinal-design rationale is defensible.'
rewrite(1267,"Methylating the aminopyridine's exocyclic amino group plausibly tests its steric and polar presentation beside SER280 while retaining one NH donor site. A's amino nitrogen has a 3.21 Å polar contact to SER280, so methylation may perturb that recognition geometry; the remaining NH and the new methyl have no measured B-side orientation.",kind='pocket',target='SER280',intent='Tune steric and polar presentation of the amino group beside SER280 without removing its donor site.')
# Explicit primary/secondary intent and a meaningful purpose field for every adopted input.
for k,r in D.items():
 if r['intent_source']=='none':r['intent_kind']='';r['intent_target']='';r['intent']=''
 if r['intent_source']=='inferred' and not r.get('intent'):raise ValueError(k)
 r['pair_id']=k
 packet=Path('packets',k+'.txt').read_text();r['analogue_smiles']=re.search(r'analogue SMILES: (.+)',packet)[1]
 # Agreement is always measured from raw inputs, never final target or rewritten prose.
 ra=set(re.findall(r'\b[A-Z]{3}\d+\b',A[k]['intent_target']));rb=set(re.findall(r'\b[A-Z]{3}\d+\b',B[k]['intent_target']))
 pa=set(re.findall(r'\b[A-Z]{3}\d+\b',A[k]['reasoning']));pb=set(re.findall(r'\b[A-Z]{3}\d+\b',B[k]['reasoning']))
 r['labellers_same_intent_target']=ra==rb;r['labellers_shared_prose_residue']=bool(pa&pb)
 r['disagreement']=f"Raw target sets A={sorted(ra)}, B={sorted(rb)}; raw prose overlap={sorted(pa&pb)}. "+why[int(k[1:])]
 if r['verdict']=='ADOPT':r['why']+=' Adopted '+('B' if (int(k[1:]) in chooseB or int(k[1:]) in (1162,1228,1241)) else 'A')+' reasoning as written.'
 if r['verdict']=='REWRITE':r['why']+=' Chair repairs the aim, molecular description or audit attribution while retaining the pair.'
 if r['verdict']=='REJECT':r['why']+=' Rejection concerns the pair, not merely either wording.'
 assert len(r['reasoning'].split())<=70,(k,len(r['reasoning'].split()))
 assert r['contacts_cited']
 assert isinstance(r['labellers_same_intent_target'],bool)
D['P001153']['notes']='Chair contract: REVIEWER v10, body sha256 ef1dc3588630; actual body SHA256 '+hashlib.sha256(b''.join(Path('briefs/REVIEWER.md').read_bytes().splitlines(keepends=True)[7:])).hexdigest()+'. '+D['P001153']['notes']
# Completion receipt is carried in the file because the requested final response is receipt-only.
from collections import Counter
summary={'pairs':len(D),'verdict':dict(Counter(r['verdict'] for r in D.values())),'intent_source':dict(Counter(r['intent_source'] for r in D.values())),'fates':dict(Counter(c['fate'] for r in D.values() for c in r['contacts_cited'])),'same_raw_target':sum(r['labellers_same_intent_target'] for r in D.values()),'shared_raw_prose_residue':sum(r['labellers_shared_prose_residue'] for r in D.values())}
D['P001153']['notes']+=' Chair census: '+json.dumps(summary)+'. Anticipated contact-check exceptions are chemically changed atoms omitted by the mapper: P001167 C13, P001170 C8, P001220 C18; their measured rows and distances are real. P001218 C12 is deleted despite its erroneous attachment-point role.'
assert set(D)==set(json.loads(Path('pair_ids.json').read_text()))
Path('chair_draft.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(summary));print('Draft complete, maximum words',max(len(r['reasoning'].split()) for r in D.values()))
