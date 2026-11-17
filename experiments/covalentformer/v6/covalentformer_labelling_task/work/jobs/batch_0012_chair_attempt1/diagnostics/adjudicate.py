import json,re,copy
from pathlib import Path
ids=json.load(open('pair_ids.json')); A=json.load(open('label_out/raw/batch_0012_labA.json'));B=json.load(open('label_out/raw/batch_0012_labB.json')); G=json.load(open('diagnostics/graph_diff.json'))
useB={1269,1297,1324,1336,1363}
reject={1323:'Substrate/cofactor-like diacid homologation; no defensible medicinal design objective is supported by this packet.',1342:'Fatty-acid substrate chain-length comparison, compounded by free-acid versus coenzyme-linked crystal chemistry; not a defensible medicinal analogue optimisation.',1353:'Coupled nucleotide base/bridge swap lacks the templating partner needed to interpret base selection; unsuitable as a positive medicinal-design example.',1370:'Coupled nucleotide base/bridge swap lacks templating evidence and does not support a medicinal-design objective.'}
assessment={
1268:'Both correctly identify the acyl-cap replacement and assign HIS41 packing to the departing pyridyl nitrogen, not new sulfur.',
1269:'B provides a concrete GLN484/LEU505 contour-testing aim; A’s lower hydrophobic burden is possible but does not establish a solubility objective.',
1270:'Both correctly abstain from intent; extensive scaffold replacement still has expressible A-side polar-anchor costs and is retained as usable evidence.',
1271:'Both correctly anchor methoxy growth on phenyl C13 rather than either new atom.',
1272:'Both correctly identify phenyl CH-to-N and use a neighboring boundary because C9 is uncontacted.',
1273:'B’s reproduce-the-anchor wording is preferable to assuming an undisturbed cysteine bond when the tether length changes.',
1274:'Both identify branched-tail homologation; neither added carbon has measured packing.',
1275:'Both correctly identify pyridyl-to-pyrazinyl; TRP128 packing belongs to the removed CH.',
1276:'Both support a GLU902/HIS905-directed growth hypothesis, without a new-ring consequence.',
1277:'Both correctly use the retained lactam carbonyl because the furan growth point is uncontacted.',
1278:'A names the separate hydroxy and methyl substituents precisely; B’s hydroxy-methylanilino wording is ambiguous.',
1279:'Both identify a deliberately nonhydrolysable polyphosphate mimic; unlike a base swap, this has a coherent stability aim.',
1280:'Both correctly infer an ionisation/solubility objective for the basic tail and use the unchanged pyrrole anchor.',
1281:'Both correctly identify spiro ring formation and keep new-carbon packing hypothetical.',
1282:'Both correctly identify N-methyl chain extension; A’s narrower LEU114 target avoids a gratuitous extra target.',
1283:'Both identify the two replacements and added stereocentre; the most informative nonterminal anchor is departing fluorine.',
1284:'Both correctly identify gem-difluorocarbon-to-NH, with fluorine packing as the measured cost.',
1285:'Both correctly identify Cl-to-SMe and a shape probe toward PRO287.',
1286:'Both correctly place the methoxy growth point at the ASN351-facing aromatic carbon.',
1287:'A is right to abstain from a specific intent; B’s ASN142 target belongs to the separate naphthol anchor and does not establish the methoxy relocation’s aim.',
1288:'Both correctly describe a complete cap/linker replacement rather than isolated O-to-S substitution.',
1289:'A correctly calls the six-membered ring piperazine; B incorrectly calls it diazepane; both recognize lost stereochemical specification.',
1290:'Both describe the NH-for-O linkage, larger oxygen ring and methyl branches; these are multiple coordinated changes, not an isolated substitution.',
1291:'A’s PRO167 shape probe is supported; B’s removal of electrophilic susceptibility is chemically possible but the metabolic objective is less securely inferable.',
1292:'Both identify sulfur oxidation; metabolism and physicochemical aims are both credible, so record polarity as secondary to the oxidation-soft-spot hypothesis.',
1293:'Both identify three sites; A’s specific ASP377 extension hypothesis is preferable to an undifferentiated expansion claim.',
1294:'B’s ARG124/LYS34 recognition hypothesis is anchored in the departing heterocycle contacts; A’s acidic-bioisostere interpretation is also plausible.',
1295:'Both correctly identify phenyl annulation and cite its fusion edge, not newly added carbons.',
1296:'Both support the ILE291 shape aim; aromatic oxidation blocking is possible but not required to explain this edit.',
1297:'B’s ionisation/permeability hypothesis is more defensible than A’s assumption that N-ethylation reduces primary-amine metabolic liability.',
1298:'Both correctly identify CH-to-N in the central linker and the departing LEU92 packing surface.',
1299:'Both recognize three actual changes; physicochemical simplification is credible but should name an objective rather than burden alone.',
1300:'Both identify ether-to-pendant-alcohol topology and a new stereocentre; LEU218 is packing, not an ether H-bond.',
1301:'A is right to abstain; B’s ILE22/LEU30 target is a regional guess without a local methoxy constraint.',
1302:'Both identify both sulfur-to-oxygen and chlorine-to-ethyl changes; A’s soft-spot aim is credible.',
1303:'A’s LYS238-directed acidic replacement is supported as an aim; B’s physicochemical interpretation is possible but less specific.',
1304:'Both identify two sites; THR889 is the enlargement aim while LEU901 is the separate packing cost.',
1305:'A correctly identifies a five-membered dihydrobenzofuran; B incorrectly calls it chroman, which would require a six-membered oxygen ring.',
1306:'Both correctly identify acetanilide-to-carboxybenzyl reconnection and the removed NH anchor.',
1307:'Both identify phenol-to-aminomethyl and an ionisation objective without transferring GLU26 geometry to the amine.',
1308:'Both support oxidation-site blocking as an inference and cite the kept ring carbon.',
1309:'Both correctly identify cyclopropyl-to-butyl and defluorination; B correctly notes three-day order, whereas A’s note says two-day-scale.',
1310:'Both correctly identify hydroxyanilino substitution; LEU114 is the directly supported local target.',
1311:'Both correctly describe Cl-to-OMe and its ILE291 packing trade.',
1312:'Both correctly identify chlorination; A omits B’s optional metabolic conjecture.',
1313:'Both correctly identify hydroxybutyl-to-cyclohexyl; LEU30 is the directly supported replaced-tail surface.',
1314:'Both recognize heteroaryl-cap replacement plus core CH-to-N; A’s LEU406 target is more directly connected to the cap edit.',
1315:'Both identify benzyl-to-ethyl; a permeability/solubility objective is plausible but must remain explicitly inferred.',
1316:'Both identify two edits; the cyclopropyl is opened to isopropyl, while the spiro ring sizes remain unchanged.',
1317:'Both correctly identify phenyl-to-isobutyl; physicochemical intent needs an explicit objective, not only aromatic burden.',
1318:'Both identify halogen relocation/addition; the same serialized scaffold with opposite chiral tag supports inversion, and the mapper omits the moved chlorine.',
1319:'Both recognize removal and addition at different phenyl positions; A’s changed-site attachment citation is appropriate.',
1320:'Both correctly identify aryl methylation with preserved polyene geometry.',
1321:'Both correctly identify 6-oxo-to-amino and donor/acceptor reversal at ASN69; this is chemically interpretable despite nucleoside context.',
1322:'Both correctly identify OMe-to-Me and the O-dealkylation objective.',
1323:'B is right to abstain from intent and flag substrate/cofactor-like context; A’s longer-separation wording restates the edit rather than explaining a supported objective.',
1324:'B’s polarity/solubility objective is preferable to assigning a polar recognition aim to the LEU218 nonpolar surface.',
1325:'Both correctly identify methylenedioxy annulation and its PHE318-facing fusion carbon.',
1326:'Both correctly identify ring-O removal plus spacer insertion; neither is merely a ring heteroatom swap.',
1327:'A correctly emphasizes the carbonyl/NH rearrangement and abstains; B’s polarity objective is plausible but does not explain that wholesale recognition-topology change.',
1328:'Both correctly identify three chemical sites despite the two-cluster flag; the tertiary amine is replaced by ether, not merely an N-demethylation.',
1329:'Both describe N-benzyl growth and a new stereodefined spiroamine; A’s named spiroazetidine is consistent with two four-membered rings.',
1330:'Both correctly describe sulfone insertion and five-to-six-membered ring expansion.',
1331:'A appropriately avoids a firm pocket intent; B offers a plausible property aim but its supposedly unchanged sugar anchor may be repositioned by ring contraction.',
1332:'Both identify phenol addition and a new stereodefined spiroamine; A’s ASP395/LYS513 constraint is directly measured.',
1333:'Both identify two regional edits, including connectivity change around the chloroacetamide, rather than demethylation alone.',
1334:'Both support a hypothetical aromatic oxidation block and use only the carbon growth-point packing.',
1335:'Both correctly exclude terminal VAL595 and use a retained anchor; the simplification can be linked to permeability without claiming a local packing gain.',
1336:'B’s physicochemical hypothesis is more defensible than A’s specific ILE47/GLY48 pocket aim when the deleted carbon is uncontacted.',
1337:'Both correctly identify amino growth at the GLN589-facing aromatic carbon.',
1338:'Both correctly identify pyridyl-to-quinolinyl annulation and its two fusion-point constraints.',
1339:'Both identify ortho methylation and a plausible torsion/LEU167-shape hypothesis.',
1340:'Both correctly identify methylene insertion with no local growth-point contact; GLN92 is only an aim supported by the unchanged biguanide region.',
1341:'Both correctly identify pyrrolidinyl-to-cyclopropyl and defluorination; removing an arylated amine may tune ionisation but need not eliminate a strongly basic centre.',
1342:'Both abstain; B correctly emphasizes the free-acid/coenzyme-linked chemistry conflict and substrate comparison.',
1343:'Both identify two heteroatom exchanges and exclude the sole contacted terminal boundary.',
1344:'Both identify morpholine-to-piperazine and use GLY115 only as neighboring packing, not a new-amine contact.',
1345:'Both correctly identify three regional changes and cite actual growth-point carbons.',
1346:'Both correctly identify chlorine relocation despite CHANGED mapping; old-position packing is spent.',
1347:'Both identify phenol addition and spiroamine redesign with added stereochemistry.',
1348:'Both identify phenol-to-phosphonic acid; the acidity/solubility objective does not require a new pocket partner.',
1349:'Both correctly identify sulfur-to-methylene and a sulfur oxidation liability hypothesis.',
1350:'Both identify NH-to-O and ring contraction, with all mapped sites uncontacted and a legitimate retained anchor.',
1351:'Both support pyridyl extension as an aim; A’s narrower GLU409 target is directly associated with the growth carbon.',
1352:'Both correctly identify three changes; B offers a specific pocket hypothesis while A’s simplification can alternatively support physicochemical intent.',
1353:'Both correctly abstain from intent; B additionally cites the removed purine surface, which is supported, but neither can establish base selection without template.',
1354:'Both correctly treat a decorated cyclic dinucleotide as a plausible designed analogue, not an automatic nucleotide rejection; the growth point is uncontacted.',
1355:'Both identify isopropyl-to-cyanobenzyl and loss of stereochemical specification rather than loss of a stereogenic carbon.',
1356:'Both correctly identify the two-methylene tether extension and difluorocarbocycle-to-oxygen-ring replacement.',
1357:'Both identify N-ethylamide-to-pyrrolidine amide; A’s two ethyl-carbon anchors avoid implying a donor interaction on the packing-only nitrogen.',
1358:'Both identify linker cyclisation/reconnection; A’s note saying same formula is wrong because B loses H2 on ring closure.',
1359:'Both correctly identify cap cyclisation/shortening, requiring carbonyl re-presentation rather than inheritance of its measured contact.',
1360:'Both correctly infer a basic solubility handle where growth-point packing is absent.',
1361:'Both identify CF3-to-3,5-dichloro redesign and specification of an already stereogenic centre.',
1362:'Both identify ring expansion and fluorination; supported peptide-chain contacts are legitimate constraints, not B-side gains.',
1363:'B explicitly separates all three chemical changes; both correct A-side packing citations are usable despite unresolved chain-B biological relevance.',
1364:'Both correctly identify ethyl-to-pentyl homologation and its LEU198 growth-point constraint.',
1365:'Both identify three chemical sites; simplification should be connected to an explicit property objective.',
1366:'Both correctly identify additional aryl fluorination; no directed interaction follows from SER511 packing.',
1367:'Both correctly identify five-to-six-membered ring expansion by oxygen insertion, with reduced basicity a plausible property aim.',
1368:'Both correctly identify positional as well as functional replacement and the spent ASP476 backbone H-bond.',
1369:'Both correctly identify iodine growth and avoid calling a carbon packing row a halogen bond.',
1370:'Both correctly abstain; coupled base/bridge replacement in a catalytic nucleotide setting lacks a supported medicinal objective.',
1371:'Both correctly identify adenine C2 chlorination with a plausible PHE500-facing shape aim.',
1372:'Both identify shortening plus fluorination; B explicitly records metabolism as secondary, which is appropriate.',
1373:'Both correctly identify pyridyl N-to-CH, with no supported HIS693 H-bond to spend.',
1374:'Neither raw interpretation establishes true stereoinversion: stripping the changed terminal group gives identical chiral ring graphs; the bridgehead CIP changes reflect substituent priority, not inversion.',
1375:'Both correctly identify benzylurea-to-benzamide and cite the deleted fixed-NH interaction and benzyl packing.',
1376:'Both correctly identify nitro addition and keep its ILE146 polar-recognition role hypothetical.',
1377:'Both correctly identify ring CH2-to-NH plus dechlorination, without inventing a new salt bridge.',
1378:'Both correctly mark the kept acid oxygen spent because esterification destroys charge pairing; the second oxygen’s ionic chemistry is also changed.',
1379:'Both identify acid-to-tetrazole and dechlorination; A’s specific acyl-conjugation hypothesis is chemically plausible but remains inferred.',
1380:'Both correctly use a retained carbonyl because the aryl growth point is uncontacted.',
1381:'Both correctly identify meta fluorination and an oxidation-site hypothesis.',
1382:'Both correctly identify pyridyl fluorination and anchor only the kept carbon’s VAL950 packing.'}
O={}
for k in ids:
 n=int(k[1:]); a,b=A[k],B[k]; base=b if n in useB else a;r=copy.deepcopy(base)
 r['verdict']='ADOPT';r['why']=assessment[n]
 ta=set(re.findall(r'\b[A-Z]{2,3}\d+\b',a['intent_target']));tb=set(re.findall(r'\b[A-Z]{2,3}\d+\b',b['intent_target']))
 pa=set(re.findall(r'\b[A-Z]{2,3}\d+\b',a['reasoning']));pb=set(re.findall(r'\b[A-Z]{2,3}\d+\b',b['reasoning']))
 r['labellers_same_intent_target']=ta==tb;r['labellers_shared_prose_residue']=bool(pa&pb)
 r['disagreement']=f"Raw intent targets: A={','.join(sorted(ta)) or 'empty'}; B={','.join(sorted(tb)) or 'empty'}. Raw intent source/kind: A={a['intent_source']}/{a['intent_kind'] or 'empty'}; B={b['intent_source']}/{b['intent_kind'] or 'empty'}. "+assessment[n]
 r['intent']='' if r['intent_source']=='none' else r['reasoning'].split('.')[0]
 # Keep only page-specific caveats; own independent RDKit results are appended below.
 r['notes']=re.split(r'RDKit(?: formulas|:)',r.get('notes',''))[0].strip()
 d=G[k];r['notes']+=f" Chair independently checked RDKit graph/MCS: {d['formula'][0]} -> {d['formula'][1]}; ring sizes {d['rings'][0]} -> {d['rings'][1]}; MCS {d['mcs_atoms']} atoms (timeout={d['mcs_cancelled']}); stereo {d['stereo'][0]} -> {d['stereo'][1]}."
 if n in reject:r.update(verdict='REJECT',why=reject[n]);r['notes']+=' '+reject[n]
 O[k]=r
# helper preserves exact raw echo and supplies a genuinely rewritten training sentence

def rewrite(n,text,**fields):
 r=O[f'P{n:06d}'];r.update(reasoning=text,verdict='REWRITE',**fields)
 r['intent']='' if r['intent_source']=='none' else text.split('.')[0]
# semantic repairs and deliberate merges
O['P001273']=dict(O['P001273'],reasoning=B['P001273']['reasoning'],intent=B['P001273']['reasoning'].split('.')[0])
rewrite(1289,"Replacing aminopyridyl with morpholinecarbonylphenyl plausibly tunes solubility through a neutral amide/ether tail, while the piperazine stereocentre becomes unspecified. The removed amino group makes a 2.87 Å polar contact to VAL1008 and the pyridyl nitrogen packs against VAL1013, so the new cap trades existing recognition rather than merely extending it.",contacts_cited=B['P001289']['contacts_cited'])
rewrite(1292,A['P001292']['reasoning'].replace('removes a sulfur oxidation soft spot and raises polarity','addresses a sulfur oxidation soft spot and raises polarity'),intent_kind_secondary='physchem')
# specificity over a generic hydrophobic-burden claim
rewrite(1299,A['P001299']['reasoning'].replace('reduces hydrophobic bulk while changing donor capacity','tests solubility by reducing hydrophobic bulk while changing donor capacity'))
rewrite(1315,A['P001315']['reasoning'].replace('reduces aromatic hydrophobic burden and molecular size','tests solubility by reducing aromatic surface and molecular size'))
rewrite(1317,A['P001317']['reasoning'].replace('reduces aromatic burden while retaining nonpolar volume and the primary amine','tests solubility by reducing aromatic surface while retaining nonpolar volume and the primary amine').replace('; the aminomethyl–ASP243 salt bridge remains a separate recognition constraint',''))
rewrite(1328,A['P001328']['reasoning'].replace('tuning ionisation and polarity','tuning ionisation and aqueous solubility'))
rewrite(1331,"Contracting the six-membered sugar to a five-membered sugar removes a hydroxymethine and changes the presentation of the remaining hydroxyls; a specific design aim is not recoverable. Both deleted atoms lack contacts within 4 Å in A, while the remote unchanged linker’s 3.27 Å TYR72 polar contact remains a constraint on the redesigned glycoside.")
rewrite(1335,"Replacing the tetrahydropyranyl acyl centre with a gem-dimethyl centre plausibly tests permeability by removing an ether and reducing ring size while keeping the anilino and amide links. The only contacted deleted atom faces terminal VAL595, so the unchanged chloroacetamide’s 1.83 Å CYS38 covalent anchor is the defensible pocket constraint.")
rewrite(1341,A['P001341']['reasoning'].replace('removes a basic nitrogen and reduces substituent bulk','tests permeability by removing an arylated amine and reducing substituent bulk'))
rewrite(1352,"Removing oxazolylmethyl, relocating trifluoromethoxy and introducing aryl chlorine plausibly tests a more compact distal cap toward GLU230 and SER224. The deleted oxazole carbons pack against those residues in A, so that measured reach is spent; neither the relocated ether nor the new chlorine can inherit the original cap’s contacts.",intent_kind='pocket',intent_target='GLU230/SER224',contacts_cited=A['P001352']['contacts_cited'])
O['P001358']['notes']=O['P001358']['notes'].replace('Same formula but two-ring topology in B;','B loses H2 through cyclisation;')
rewrite(1365,A['P001365']['reasoning'].replace('tuning basicity and scaffold complexity','testing permeability through altered basicity and reduced scaffold complexity'))
rewrite(1372,A['P001372']['reasoning'],intent_kind_secondary='metabolism')
rewrite(1374,"Oxidising the bicyclic hydroxymethyl to carboxylic acid plausibly introduces an acidic ionisation handle to tune aqueous solubility. A’s hydroxymethyl carbon packs against THR253 and its alcohol makes a 3.23 Å polar contact to the same backbone oxygen, so the acid must re-present that polar group rather than inherit the alcohol’s measured geometry.",changed_group='bicyclic hydroxymethyl oxidised to carboxylic acid; ring configuration preserved')
O['P001374']['notes']='Mapper omits alcohol O24, whose chemistry changes; C23 is the legal neighboring anchor. The STEREO warning reports CIP changes, but deleting the terminal changed group from both molecules gives identical chiral ring graphs in RDKit (useChirality=True); do not infer bridgehead inversions. '+O['P001374']['notes'].split(' Chair independently')[1]
# adopt B wording exactly where the evidence supports it more clearly
for n in [1294]:
 r=O[f'P{n:06d}'];r.update({f:copy.deepcopy(B[f'P{n:06d}'][f]) for f in ['reasoning','changed_group','intent_source','intent_kind','intent_target','contacts_cited']});r['intent']=r['reasoning'].split('.')[0]
# For rejected substrate homologation abstain; do not manufacture intent.
r=O['P001323'];r.update(reasoning=B['P001323']['reasoning'],intent_source='none',intent_kind='',intent_target='',intent='')
# raw exact wording selected from B, so verdict remains ADOPT
# Clarify per-pair who supplied the accepted text, without equating it with agreement fields.
for k,r in O.items():
 if r['verdict']=='ADOPT':r['why']+=' Adopted '+('B' if r['reasoning']==B[k]['reasoning'] else 'A')+' wording as written after checking against the packet.'
 elif r['verdict']=='REWRITE':r['why']+=' Rewritten to resolve the stated chemistry, specificity or attribution issue.'
 r['pair_id']=k;assert r['analogue_smiles']==G[k]['smiles'][1]
 if r['intent_source']=='none':r['intent_kind']='';r['intent_target']='';r['intent']='';r.pop('intent_kind_secondary',None)
O[ids[0]]['notes']='Contract v10; body sha256 ef1dc3588630. '+O[ids[0]]['notes']+' Kept MOVED atoms use at_edit_site consistently; old positions explicitly removed use spent. Only staged job evidence used. Supplied contact checker requires --file for chair records; exact requested positional invocation will also be attempted.'
json.dump(O,open('diagnostics/chair_draft.json','w'),ensure_ascii=False,indent=2)
print('records',len(O));print('verdicts',{v:sum(r['verdict']==v for r in O.values()) for v in ['ADOPT','REWRITE','REJECT']})
# Final independent specificity review.
for n,old,new in [
 (1283,'plausibly tuning polarity and conformational presentation','plausibly tuning solubility and conformational presentation'),
 (1330,'plausibly increasing polarity and changing conformational preference','plausibly testing solubility through added polarity while changing conformational preference'),
 (1343,'plausibly tuning basicity','plausibly tuning basicity and aqueous solubility'),
 (1375,'plausibly reduces donor count and linker flexibility','plausibly tests permeability by reducing donor count and linker flexibility')]:
 r=O[f'P{n:06d}'];assert old in r['reasoning'];rewrite(n,r['reasoning'].replace(old,new))
O['P001329']['notes']=O['P001329']['notes'].replace('no chair verdict assigned. ','')
for k,r in O.items():
 if G[k]['mcs_cancelled']:r['notes']+=' MCS search was time-limited; reported size is a common-subgraph lower bound, not a proven maximum. Actual edit identified from both complete SMILES.'
# Record the diagnostic result without turning keyword warnings into chemistry edits.
O[ids[0]]['notes']+=' Draft contact audit: zero failures; five keyword warnings on negated improvement/room language or the word potential. Final file will be checked again read-only.'
json.dump(O,open('diagnostics/chair_draft.json','w'),ensure_ascii=False,indent=2)
