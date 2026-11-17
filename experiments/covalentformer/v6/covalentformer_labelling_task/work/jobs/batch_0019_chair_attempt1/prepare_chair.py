import json,re,copy,pathlib,collections
A=json.load(open('label_out/raw/batch_0019_labA.json')); B=json.load(open('label_out/raw/batch_0019_labB.json')); D=json.load(open('rdkit_diagnostic.json'))
# Choices made against the independently read packets and molecular comparisons.
choose_b={2076,2079,2080,2083,2084,2085,2093,2094,2097,2101,2102,2103,2106,2107,2111,2114,2117,2118,2120,2123,2126,2128,2133,2140,2141,2149,2150,2156,2166,2169,2171,2172,2180,2181,2182,2184}
reject={2081:'The nucleotide base functional-state comparison has no defensible medicinal objective on this page; the surviving polar trade is retained, not discarded.',2124:'B has an implausible generated bridged azo/polyene topology, with only a seven-atom complete-ring MCS and loss of A ring systems; this is not a defensible medicinal analogue.',2157:'Cofactor-conjugation-state comparison rather than a medicinal analogue design; the removed charged arm can be described but a design objective cannot be established.',2174:'Triphosphate versus monophosphate is a biochemical phosphorylation-state comparison, with no specific medicinal design objective supported here.',2187:'Bridge restoration is confounded with distal sugar epimerization and newly specified stereo in a largely unmodelled nucleoside; the combined pair cannot support a reliable medicinal-design example.'}
res=lambda s:set(re.findall(r'\b[A-Z]{3}\d+\b',str(s)))
out={}
for k in json.load(open('pair_ids.json')):
 n=int(k[1:]);who='B' if n in choose_b else 'A';r=copy.deepcopy((B if who=='B' else A)[k]);r['verdict']='REJECT' if n in reject else 'ADOPT'
 # Keep input notes only when chemically relevant; record this chair's own independent graph audit.
 r['notes']=r.get('notes','').split(' RDKit:')[0].strip()
 d=D[k]
 r['notes']+=(' ' if r['notes'] else '')+'Chair RDKit audit: '+d['formula'][0]+' -> '+d['formula'][1]+'; ring sizes '+str(d['rings'][0])+' -> '+str(d['rings'][1])+'; complete-ring MCS '+str(d['mcs_atoms'])+' atoms'+(' (bounded search; direct connectivity comparison used)' if d['timeout'] else '')+'.'
 r['intent']=r['reasoning'].split('. ')[0]+'.' if r['intent_source']=='inferred' else ''
 r['why']=reject.get(n,'Labeller '+who+' correctly describes '+r['changed_group']+'; the cited A-side group owns the measured anchor and the forward claim remains an aim or conditional requirement.')
 sa,sb=res(A[k].get('intent_target','')),res(B[k].get('intent_target',''));pa,pb=res(A[k]['reasoning']),res(B[k]['reasoning'])
 r['labellers_same_intent_target']=sa==sb;r['labellers_shared_prose_residue']=bool(pa&pb)
 r['disagreement']='Intent targets: A {'+', '.join(sorted(sa))+'}; B {'+', '.join(sorted(sb))+'}. '
 if A[k]['intent_source']!=B[k]['intent_source'] or A[k].get('intent_kind')!=B[k].get('intent_kind'):
  r['disagreement']+='A assigns '+A[k]['intent_source']+'/'+A[k].get('intent_kind','')+'; B assigns '+B[k]['intent_source']+'/'+B[k].get('intent_kind','')+'. '
 r['disagreement']+='Prose residues shared: '+(', '.join(sorted(pa&pb)) or 'none')+'; A-only: '+(', '.join(sorted(pa-pb)) or 'none')+'; B-only: '+(', '.join(sorted(pb-pa)) or 'none')+'. '
 r['disagreement']+='The page supports labeller '+who+'’s selected reading; alternative residue mentions are not evidence of new B contacts.'
 out[k]=r

def fix(n,reason,why,kind=None,target=None,intent=None,contacts=None,notes=None):
 r=out[f'P{n:06d}'];r['verdict']='REJECT' if n in reject else 'REWRITE';r['reasoning']=reason;r['why']=why
 if kind is not None:r['intent_kind']=kind;r['intent_source']='inferred' if kind else 'none'
 if target is not None:r['intent_target']=target
 r['intent']=intent if intent is not None else (reason.split('. ')[0]+'.' if r['intent_source']=='inferred' else '')
 if contacts is not None:r['contacts_cited']=contacts
 if notes:r['notes']+=' '+notes
 r['disagreement']+=' Chair resolution: '+why

def c(atom,partner,d,f):return dict(ligand_atom=atom,partner=partner,distance_A=d,fate=f)
fix(2074,'Extending the sulfonamide–carboxylate linker by one methylene and adding an anthraquinone hydroxyl could retune acidic-head positioning and polar recognition near HIS90 and SER374. A’s aromatic growth carbon lies against HIS90, while linker extension may reposition the acid’s 2.74 Å HIS90 ion pair; these are two changes rather than a single-site comparison.',
 'Both labellers identify both edits; the rewrite adds the measured acid trade and avoids treating the mapper’s aromatic points as the acid linker.',contacts=[c('C13','HIS90.NE2',3.27,'at_edit_site'),c('O3','HIS90.NE2',2.74,'retained')],notes='O3 is chemically unchanged but its acid position may shift on homologation; retained is a conditional preservation constraint, not an observed B contact.')
# Deliberately do not attach a spatial objective to a distant retained core contact.
fix(2095,'Moving the sulfonylphenyl methoxy from ortho to para could reduce its torsional influence on the arylsulfonamide and test conformational recognition. Neither moved methoxy atom contacts protein within 4 Å in A, so the redesign must preserve the core oxygen’s 2.82 Å polar contact to ASN140 rather than transferring that anchor to the relocated ether.',
 'Both identify the relocation and valid retained core anchor; neither page establishes ASN140 as a new methoxy destination, so the aim is restricted to conformational recognition.',kind='pocket',target='ASN140',intent='Test arylsulfonamide conformational recognition while preserving the core ASN140 anchor.')
fix(2105,'Replacing C-linked thiazole with N-linked pyrazole could test a different heteroaryl donor arrangement near HIS188 while removing sulfur. A’s thiazole sulfur lies against LYS241, so the scaffold exchange spends that packing surface; the changed linkage means the new ring cannot be assumed to reproduce A’s metal-binding geometry.',
 'A correctly recognizes the topology exchange; B adds an unsupported emphasis on oxidative metabolism, whereas the immediate donor-geometry test is better supported by the ring replacement.',kind='pocket',target='HIS188',intent='Test alternative heteroaryl donor geometry near HIS188.',contacts=[c('S','LYS241.CE',3.66,'spent')],notes='N3 is mapped as kept but thiazole-to-N-linked-pyrazole changes its chemical context; no inherited zinc geometry or metal intent_target is asserted.')
fix(2123,'Removing the para phenol and adding a meta indolyl group could broaden aromatic recognition around THR229 while presenting an alternative NH donor. A’s phenol has a 3.57 Å polar contact to ASN85 and the parent aromatic growth carbon packs against THR229, so this two-position redesign trades an established endpoint for a differently directed extension.',
 'B contributes the genuine changed-site THR229 boundary; both correctly describe OH deletion, but a new indole atom must not be called the measured growth carbon.',kind='pocket',target='THR229, ASN85',contacts=[c('OAM','ASN85.ND2',3.57,'spent'),c('CAI','THR229.CB',3.51,'at_edit_site')])
fix(2132,'Swapping the chloroacetyl and bulky carboxamide arms between the spirocycle’s azetidine and piperidine nitrogens could test the spacing required for CYS38 capture. The moved amide nitrogen has no independent contact within 4 Å in A, so the redesign must recover the distal carbon’s original 1.71 Å CYS38 covalent geometry despite altered arm presentation.',
 'Both identify the acyl-arm swap; A provides the chemically relevant covalent constraint, while B’s 4.02 Å independent-neighbor row describes no contact and is weaker as an anchor.',kind='pocket',target='CYS38',contacts=[c('C2','CYS38.SG',1.71,'retained')],notes='C2 is outside site_of_change and its chemistry is retained; preservation here is explicitly a required prediction subject to arm relocation, not guaranteed retention.')
fix(2151,'Four changes amidate the core acid, replace the core ether with NH, remove distal chlorine and add a distal carboxamide at a different position, plausibly tuning ionization for permeability. Amidation challenges A’s 2.72 Å LYS68 ion pair and removes the acid’s 2.84 Å ASP175 polar contact, imposing an anchoring cost alongside the other changes.',
 'A recognizes distal aryl remodeling; B incorrectly compresses chlorine removal and differently positioned carboxamide addition into a same-position replacement, so all four changes and charge-pair loss are explicit.',kind='physchem',target='',intent='Reduce core acid ionization to test permeability while redistributing polar groups.',contacts=[c('O','ASP175.N',2.84,'spent'),c('CL','MET225.SD',3.30,'spent')],notes='O1 bears the neutralized LYS68 salt bridge but is absent from site_of_change: stated honestly in prose, with legal O/CL anchors; no false retained O1 citation.')
fix(2166,'Replacing the pyridone trifluoromethyl with methoxy could reduce lipophilic burden while introducing an ether acceptor. A’s fluorines pack against LYS145 and ARG141, so the substitution trades that fluorinated surface for different polarity; graph-based comparison preserves the cyclobutane’s relative stereochemistry, despite the packet’s inversion warning.',
 'B is correct on stereochemistry: independently deleting CF3 and OMe gives identical isomeric canonical cores, with both pseudoasymmetric centres s; A’s asserted relative inversion is unsupported.',kind='physchem',target='',intent='Reduce lipophilic burden by replacing CF3 with an ether.',notes='Chair independently used specific [C;X4](F)(F)F and [CH3]-O queries, removed only those substituent atoms, sanitized and canonicalized both residual cores: identical. Modern RDKit assigns s/s on both sides.')
fix(2169,'Replacing para aryl methyl with fluorine could block methyl oxidation, while lactam N-ethylation removes an NH donor and could favor permeability. These two edits spend methyl packing against ILE1086 and alter the lactam nitrogen’s 3.38 Å polar contact to TYR1181; its amide chemistry prevents treating the table’s acceptor assignment as a confirmed hydrogen bond.',
 'Both identify both edits; B more clearly records the changed lactam contact, while A’s methyl-oxidation rationale supplies the specific metabolic objective.',kind='metabolism',target='',intent='Block aryl-methyl oxidation and reduce lactam donor burden to test permeability.',notes='The N2 polar-contact chemistry changes on alkylation, so spent is defensible although the nitrogen is kept.')
out['P002169']['intent_kind_secondary']='physchem'
fix(2172,'Adding methoxy and an adjacent propoxy-linked N-methyl cyclic sulfamide to the aniline could increase polarity to favor aqueous solubility. A’s two aromatic growth positions lie against GLY216 and LEU139, so both additions must accommodate the parent ring placement; their new heteroatoms have no measured protein interactions.',
 'Both recognize two adjacent decorations; B cites both actual boundaries, while the rewrite avoids assigning the long arm to a particular atom without a trustworthy atom-to-SMILES mapping.',kind='physchem',target='',contacts=[c('C17','GLY216.CA',3.66,'at_edit_site'),c('C18','LEU139.O',3.41,'at_edit_site')])
fix(2183,'Extending the heteroaryl methyl to ethyl and branching the aminoethyl linker with hydroxymethyl could tune packing while adding an alcohol for solubility. A’s two growth positions lie against LEU92 and PRO82, so both changes perturb existing carbon contacts; the new linker stereocentre is unspecified and the hydroxyl has no measured partner.',
 'Both find both edits; A explicitly notes the new unspecified stereocentre, while B includes both boundaries, so these complementary observations are merged without guessing their atom ownership.',kind='physchem',target='',contacts=[c('C10','LEU92.CD2',3.75,'at_edit_site'),c('C16','PRO82.O',3.41,'at_edit_site')])
# Enrich audit decisions where the texts are both plausible but differ in what they infer.
comments={
2076:'Both give the same permeability hypothesis; B expresses the ether-to-hydrocarbon packing trade most precisely.',
2077:'Both recognize para-F removal and two meta-F additions; A’s LEU198/THR200 aims follow the actual growth rows, while B additionally emphasizes the departing PHE131 face.',
2079:'Both correctly infer solubility from basicity redistribution; B also cites a truly removed carbon rather than relying only on the moved nitrogen.',
2083:'A favors solubility; B favors recognition and linker conformational control. Both anchors are real; B is selected as a bounded geometry test, not a measured new pyridine interaction.',
2087:'A’s polarity/shape objective is preferable to making distal CYS38 the destination of the new cap; B’s preservation constraint is valid but is not itself evidence of growth toward CYS38.',
2090:'Both support SER70-directed local geometry exploration; B’s THR237 mention concerns the retained phosphonate network, not a measured new methyl contact.',
2093:'B’s CF2 phosphoanhydride surrogate gives a specific hydrolysis-resistance hypothesis that A abstains from; this is chemically inferable despite the separate anomeric inversion and added hydroxyl.',
2094:'B’s GLN115 aim is supported by the actual replaced aromatic carbon facing its amide donor; solubility remains a possible secondary explanation, not an observed property.',
2096:'A’s physchem hypothesis is reasonable, but B better centers the conformational question and cites both removed alkyl contacts; neither can attribute an indanol gain to those alkyl atoms.',
2097:'B supplies the specific aqueous-solubility objective absent from A’s generic ionization tuning; protonation is a hypothesis.',
2098:'A’s donor-removal/permeability hypothesis is selected; B’s PRO261 is a real spent NH packing anchor, but that alone does not establish the enlarged cap’s preferred destination.',
2100:'A’s proposed additional polar recognition near GLU902 is plausible from the actual growth row; B’s solubility objective is also possible and is not contradicted.',
2101:'B correctly treats the heterocycle NH shift as tautomer representation and excludes suspect manganese; A’s suggestion of a separate written tautomer change should not become a nitrogen transposition.',
2102:'Both objectives are plausible; B’s alcohol-conjugation soft spot is specific, with permeability recorded secondarily and the oxygen packing fate unchanged.',
2111:'B explicitly ties each independently changed arm to its own possible recognition region; A’s LYS513 is a valid departing methyl anchor but not the sole destination of both new groups.',
2114:'Both identify three changes; B includes the truly removed ring-N anchor and avoids leaning on uncertain donor/acceptor typing as a strong H-bond claim.',
2117:'Both correctly infer altered basicity and solubility. B’s dimethylamino-region wording avoids A’s overly specific unsupported claim that the removed contact belongs to a ring carbon.',
2120:'Both support reduced basicity for permeability; B distinguishes the incompatible amine contact from an H-bond and anchors the actual benzylic carbon as well.',
2126:'B is right: C24 has a 3.80 Å GLU167 row in this packet. A’s assertion that C24 has no contact is false; the removed N itself is uncontacted.',
2127:'Both identify sulfur oxidation; A’s metabolic-stability hypothesis and sulfonamide anchor are defensible, while B’s physchem interpretation is an equally plausible secondary aim.',
2130:'Both infer a solubilizing acid extension. A keeps the non-pocket objective primary; B’s prospective ARG415 recognition is possible but does not constitute a measured acid interaction.',
2133:'Both find the multiple topology/linker edits; B states the specific solubility objective from the new sulfone, while A emphasizes preorganization. Neither isolates an effect of one edit.',
2135:'A’s donor aim toward ASP76 follows the growth face directly. B’s aniline-solubility hypothesis is less secure without protonation data; neither asserts an ion pair.',
2140:'Both identify the nitrile loss without inventing an H-bond. B’s permeability objective gives a concrete property trade; A’s HIS96 shape test is a valid alternative aim.',
2141:'B’s ring-opening conformational control is directly inferable; A’s synthesis simplification is possible but not established. Both distal retained anchors are real conditional requirements.',
2142:'Both identify dimethylazetidine closure and donor loss; A is selected for the compact conformational aim, with its actual changed-carbon ALA651 packing anchor.',
2144:'A’s local TYR1189 packing test is directly anchored; B’s amide-hydrolysis shielding is a more speculative metabolic explanation for this N-substituent growth.',
2149:'Both find both distant edits; B covers the actual removed cyclobutyl contact, whereas A’s property rationale is less specific than the paired shape/polarity test.',
2152:'A’s phenol-conjugation rationale is specific and plausible; B’s donor-burden interpretation is also reasonable, but neither may use suspect manganese to justify a gain.',
2154:'Both have valid remote retained constraints because every mapped site atom lacks a usable row; A emphasizes covalent placement, B the independent amide NH.',
2156:'B supplies a specific carboxyl-conjugation objective; both correctly separate the newly introduced tetrazole from the existing distal tetrazole.',
2158:'Both infer solubility; A appropriately leaves target empty for that objective, while B records a secondary SER611-facing extension aim. No ionic partner is measured for the new amine.',
2161:'Both identify oxygenation and the LEU198 boundary. A prioritizes the oxidizable sulfide liability; B prioritizes aqueous behavior, also plausible as a secondary aim.',
2163:'Both infer solubility; B’s VAL53 field records an optional growth direction, whereas A does not force the property objective into a pocket target.',
2164:'B’s neutral recognition-surrogate test is supported; A’s suggestion of preventing carboxyl processing is less secure without biochemical mechanism evidence.',
2170:'Both agree that the deleted cap atoms are uncontacted and distal CYS38 placement is the relevant preservation constraint.',
2176:'Both correctly avoid the terminal VAL595 boundary and use distal retained chemistry; A’s covalent anchor and B’s independent amide hydrogen bond are both real.',
2177:'Both anchors are valid predictions after global ring contraction. A focuses on charged recognition; B on backbone hydrogen bonding, with no evidence that only one is right.',
2181:'A emphasizes covalent-arm spacing; B adds the specific solubility hypothesis for the inserted ring NH and covers both changed regions. Both are possible aims; B is selected.',
2184:'B correctly frames a non-capturing recognition control; A’s metabolism category is less direct because the evidence concerns a protein-bound cofactor adduct, not clearance.',
2185:'A’s removal of a stereochemical synthesis requirement is a concrete, plausible non-pocket aim. B’s TYR1414 conformational test is possible but not needed to force a pocket objective.'}
for n,comment in comments.items():out[f'P{n:06d}']['disagreement']+=' '+comment
# Choose B on 2164 after the independent functional-group assessment above.
k='P002164';old=out[k];rr=copy.deepcopy(B[k])
for f in ['verdict','why','disagreement','labellers_same_intent_target','labellers_shared_prose_residue']:rr[f]=old[f]
rr['notes']=old['notes'];rr['intent']=rr['reasoning'].split('. ')[0]+'.';rr['why']='B’s acid-surrogate recognition hypothesis is supported by the thioamide substitution and the real ASP312 contact; no carboxyl-processing mechanism is supplied.';out[k]=rr
out['P002127']['intent_kind_secondary']='physchem'
out['P002161']['intent_kind_secondary']='physchem'
out['P002073']['notes']='Contract read before evidence: REVIEWER v10, body sha256 ef1dc3588630 (separator convention per KNOWN_DEFECTS). '+out['P002073']['notes']
out['P002079']['notes']+=' Chair convention throughout: kept MOVED atoms use at_edit_site; spent is reserved for deleted/replaced contact chemistry or atoms mapped CHANGED.'
# Add each chair's concise own diagnostic, not the labellers' numerical analysis, to the audit file.
for k,r in out.items():
 r['pair_id']=k;r['analogue_smiles']=re.search(r'analogue SMILES: (.+)',pathlib.Path('packets',k+'.txt').read_text())[1]
 if r['intent_source']=='none':r['intent']='';r['intent_kind']='';r['intent_target']='';r.pop('intent_kind_secondary',None)
 assert len(r['reasoning'].split())<=70,(k,len(r['reasoning'].split()))
 assert isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
 assert r['reasoning'] and r['why'] and r['contacts_cited']
 assert r['intent_kind'] in ['','pocket','physchem','metabolism','synthesis','selectivity']
pathlib.Path('chair_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print(collections.Counter(r['verdict'] for r in out.values()))
print('word range',min(len(r['reasoning'].split()) for r in out.values()),max(len(r['reasoning'].split()) for r in out.values()))
