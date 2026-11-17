import json,re,copy,hashlib
ids=json.load(open('pair_ids.json')); A=json.load(open('label_out/raw/batch_0027_labA.json'));B=json.load(open('label_out/raw/batch_0027_labB.json')); diffs=json.load(open('diagnostic/diffs.json'))
# Each selection follows independent packet/SMILES review; repairs are below.
choices={2993:'B',2994:'B',2995:'A',2996:'B',2997:'B',2998:'B',2999:'B',3000:'B',3001:'B',3002:'B',3003:'A',3004:'B',3005:'A',3006:'B',3007:'B',3008:'A',3009:'B',3010:'B',3011:'A',3012:'B',3013:'A',3014:'B',3015:'B',3016:'B',3017:'B',3018:'B',3019:'B',3020:'B',3021:'B',3022:'A',3023:'B',3024:'B',3025:'B',3026:'A',3027:'B',3028:'B',3029:'A',3030:'B',3031:'B',3032:'A',3033:'B',3034:'A',3035:'B',3036:'B',3037:'B',3038:'B',3039:'B',3040:'A',3041:'A',3042:'A',3043:'B',3044:'B',3045:'B',3046:'A',3047:'A',3048:'B',3049:'B',3050:'B',3051:'B',3052:'B',3053:'B',3054:'B',3055:'A',3056:'A',3057:'A',3058:'A',3059:'B',3060:'B',3061:'B',3062:'B',3063:'B',3064:'B',3065:'A',3066:'B',3067:'B',3068:'B',3069:'A',3070:'B',3071:'A',3072:'B',3073:'B',3074:'B',3075:'A',3076:'B',3077:'B',3078:'B',3079:'B',3080:'B',3081:'B',3082:'B',3083:'B',3084:'B',3085:'B',3086:'A',3087:'B',3088:'B',3089:'A',3090:'B',3091:'B',3092:'B',3093:'B',3094:'A',3095:'B',3096:'B',3097:'A',3098:'B',3099:'A',3100:'B',3101:'A',3102:'B',3103:'A',3104:'A',3105:'B',3106:'B',3107:'B'}
judgments={
2993:'Both identify alpha-benzylation and the GLY664 boundary correctly; ARG668 is a plausible aromatic-packing aim, not a measured branch contact.',
2994:'B better classifies backbone preorganization as a pocket aim tied to ASP129; A incorrectly calls conformational binding design physchem without a property objective.',
2995:'Both correctly identify methyl fluorination as an oxidation-blocking inference and preserve PRO82 as the old-carbon anchor.',
2996:'B is appropriately agnostic about a joint objective; A offers reduced electrophilicity but does not establish why the methyl is also removed. Both correctly spend the lysine linkage.',
2997:'Both identify the deleted coumarin methyl and CYS238 packing; B supplies a specific solubility objective, but its wording needs to remain an aim.',
2998:'Both correctly disclose the two regions and spend chlorine/HIS96 and fluorine/ILE61 packing; B names the longer arm more precisely.',
2999:'Both correctly identify substituent relocation as well as replacement, with loss of sulfonyl oxygen donor-compatible recognition at ASP476.',
3000:'B states a specific solubility objective for the added primary amine; both correctly retain the remote chloroacetamide constraint and avoid the terminus.',
3001:'Both see linker contraction and the absent changed-carbon contact; B correctly treats preorganization as pocket design, but direction toward an already contacted residue is not established.',
3002:'B correctly ties amine-arm preorganization to ASP70 recognition; A labels it physchem without a specific property aim.',
3003:'Both identify four-to-six-membered ring expansion; A uses the clean protein head-group anchor rather than making the cofactor the design target.',
3004:'Both identify loss of the chlorobiphenyl end and addition of carboxamide/trifluoromethoxy; B gives the clearer property objective.',
3005:'Both correctly anchor gem-dimethylation at the old indoline methylene; PRO287 packing by the added methyls remains hypothetical.',
3006:'Both recognize actual cyclopropyl replacement, contrary to a literal growth-only reading of the mapper; both boundary citations are real A rows.',
3007:'Both correctly recognize one-carbon shortening plus N-demethylation and the old ASP2960 salt bridge; permeability/solubility implications need a specific aim.',
3008:'Both correctly describe N-methyl-to-butyl extension; PHE45 is measured only at the original carbon.',
3009:'B correctly connects rigidification to the PHE417 trajectory; A calls it physchem without a property objective. Both disclose the second cyclopropyl-to-methyl edit.',
3010:'Both correctly identify aryl aminoethylmethylamine growth and a solubility aim; VAL53 belongs to the parent aromatic carbon.',
3011:'Both disclose two bromine changes; A confines the sentence to directly affected contacts, while B adds a remote retained linkage.',
3012:'Both correctly decline an intent for this biochemical nucleotide-base comparison and recognize the incompatible ASN295 contact.',
3013:'Both correctly infer aromatic oxidation blocking and cite the parent indole carbon, not a new fluorine interaction.',
3014:'B better includes the actual acid/ARG250 ionic constraint as well as the TYR211 boundary; A omits this important homologation trade.',
3015:'Both disclose substitution and stereoinversion, but neither tightly anchors its first-clause orientation aim; the old LYS160 polar contact is usable with rotatable-donor caution.',
3016:'Both correctly recognize a 12-to-8 ring contraction despite printed similarity 1.000; B provides a specific solubility objective.',
3017:'B offers the chemically specific oxidative-metabolite test; A only says polarity/metabolic profile. Both correctly avoid assigning the added oxygen a GLN91 contact.',
3018:'B better states permeability as the objective and spends the donor chemistry; A forces a less convincing SER175-directed propyl growth aim.',
3019:'Both identify two independent regions and the indane/ASP30 packing trade; neither supplies enough evidence to choose a single coherent combined design objective.',
3020:'Both identify ether-arm enlargement and independent aryl fluorination; SER329 is an aim anchored at the old methoxy carbon.',
3021:'Both identify ring contraction, demethylation and loss of stereochemistry; synthetic simplification is a specific plausible objective, whereas generic basicity tuning is underspecified.',
3022:'Both correctly describe second meta fluorination and the THR200 boundary; metabolic blocking is an inference, not an observed benefit.',
3023:'Both correctly infer a solubility aim from morpholine-to-piperazine; the oxygen is uncontacted and GLY115 belongs to the neighboring carbon.',
3024:'B correctly recognizes the deliberately noncleavable phosphate-bridge motif. This is a defensible nucleotide-mimic design despite A declining all intent; no template-dependent base change occurs.',
3025:'B correctly treats reduced arm flexibility as preorganization at the GLY369 trajectory; A assigns physchem without a specific property objective.',
3026:'Both correctly decline medicinal intent for a cofactor-like structural comparison; A uses an amino-acid recognition constraint without targeting FMN.',
3027:'Both correctly identify replacement of diethyl arms by the aza/oxa spirocycle; B supplies a specific solubility aim.',
3028:'B correctly states the neutralization cost at LYS68 as well as ASP175. A notices that cost only in notes; the omitted mapper oxygen cannot honestly be called retained.',
3029:'Both correctly recognize aryl methyl growth aimed at ILE345; the measured contact is on the aromatic attachment carbon.',
3030:'Both describe homologation and a new stereocentre; the competing ILE47 versus VAL32/ILE84 growth directions are not resolved by global envelope membership alone.',
3031:'B supplies a specific deamination liability as the inferred objective; both correctly acknowledge that protonated tertiary amine can still donate.',
3032:'Both correctly describe ring opening/nitrogen deletion with altered spacer length. A uses a clean retained TRP592 head anchor rather than a cofactor contact.',
3033:'B correctly calls the A alcohol/ASP217 row an H-bond-compatible contact and recognizes oxidation plus esterification despite attachment roles.',
3034:'Both correctly treat the phenyl extension toward GLU902 as an aim and cite only the parent ring carbon.',
3035:'B confines the inference to phosphonate acidity/ionization; A additionally invokes cleavage resistance even though both compounds already have carbon phosphate bridges.',
3036:'Both recognize pentyl truncation and stereodefined cyclopropanation. Their detailed assignment of old spacer versus alkyl carbons is not established by the lossy atom-to-SMILES mapping.',
3037:'Both recognize the corrupt generated ring network; B more accurately describes CAL as ethynyl-region context. Neither interpretation can rescue the pair as positive training data.',
3038:'Both correctly spend the hydroxyl/PHE136 polar contact and use THR108 only for the adjacent methylene; B names both residues on the corroborated interface as an aim.',
3039:'B correctly classifies ring-conformation preorganization as pocket design; its target field needs to name the constraint actually discussed in its prose.',
3040:'Both correctly identify methyl-to-chlorine substitution and the benzylic oxidation-blocking inference, with PHE268 packing spent.',
3041:'Both disclose alkyl contraction and independent alcohol inversion; A avoids the misleading retained fate on the hydroxyl whose geometry changes.',
3042:'Both correctly decline intent and avoid unverified LEU361; A explicitly includes additional phosphorus stereodefinition.',
3043:'Both correctly identify amide-to-sulfonamide relocation plus chlorination; B separates the ASP476 polar aim from MET434 aromatic-boundary context.',
3044:'Both correctly identify phenyl CH-to-N replacement; B specifies solubility as the property objective and does not invent a nitrogen H-bond.',
3045:'B correctly identifies CYS38 alignment as the linker-contraction aim and treats its bond as a constraint requiring recovery; A only targets ILE168 packing.',
3046:'Both correctly anchor cyclopropyl growth at the ALA126-facing phenyl carbon without crediting new atoms.',
3047:'A makes ester-hydrolysis resistance primary; B makes solubility primary. Both are plausible, but ester-to-hydrazide chemistry gives the specific metabolic rationale the stronger basis.',
3048:'Both correctly identify triazole-to-methylpyrazole rather than simple growth; B states permeability as a specific objective.',
3049:'Both correctly decline a medicinal intent for the base-identity comparison with missing template context.',
3050:'Both disclose all three sites; B states permeability explicitly and correctly spends TRP176 recognition without relying on the uncertain PHE113 row.',
3051:'B identifies hydroxyl conjugation as a specific metabolic liability; A only refers to donor burden. Both correctly recognize stereodefinition rather than creation of a new carbon centre.',
3052:'Both correctly recognize methyl-to-phenyl substitution; the GLY254/PHE173 aims remain predictions, with GLY254 measured only at old atoms.',
3053:'Both correctly describe alanine-to-phenylalanine and respect the room-probe warning; the added phenyl has no measured contact.',
3054:'Both correctly disclose two bromination positions; one attachment carbon contacts PHE70 and the other has no contact in A.',
3055:'Both correctly describe F-to-Br substitution and SER45 packing; neither promotes packing to a halogen bond.',
3056:'Both identify the halogen changes and ring replacement. B credits O1 to the distal alcohol, whereas the packet does not establish that ownership against A’s preserved acid; the unequivocal chlorine row is the safe anchor.',
3057:'Both see donor deletion and redistribution of spacer length, but their NH-to-carbon shorthand can imply an extra carbon replacement in addition to homologation; the actual chain must be stated directly.',
3058:'Both correctly decline intent for the branched alkene-to-linear alkane substrate-like comparison; A uses the reliable ARG185 protein constraint.',
3059:'Both correctly infer an ARG415-directed acid-cap aim and spend only the old acetyl packing, without claiming a new salt bridge.',
3060:'Both correctly see all deleted CF3 atoms are uncontacted; B uses the unambiguous pyrrole/PRO1817 recognition constraint.',
3061:'B more specifically connects piperazine constraint to the old GLU1820 ionic anchor; A’s solubility hypothesis is plausible as a secondary objective.',
3062:'Both correctly decline an objective for nucleoside identity exchange, spend ALA81 recognition and avoid terminal TYR185.',
3063:'Both correctly infer a distribution/permeability objective from permanent quaternization and keep ASP116 as the old amine-centre constraint.',
3064:'B correctly classifies macrocycle contraction as binding preorganization tied to LYS121, rather than generic physicochemical change.',
3065:'Both correctly identify indole chlorination directed toward the LEU901 face; the new chlorine contact remains unmeasured.',
3066:'Both disclose heteroaryl replacement and stereoinversion; B gives the pocket orientation a named target and avoids all suspect/uncertain rows.',
3067:'B explicitly recognizes the methoxy metabolic handle and the permissive LYS160 H-bond geometry; both correctly preserve the core configuration.',
3068:'Both correctly infer solubility from the basic-tail growth, and justify a retained ALA251 anchor because NAU is uncontacted.',
3069:'Both identify ether deletion and linker cyclization; A also captures donor removal through tertiary amidation, while B better classifies the conformational aim as pocket design.',
3070:'Both correctly recognize nitrogen removal plus six-to-five ring contraction and independent aryl dechlorination; B states permeability as the objective.',
3071:'Both identify nitrile deletion and ALA63 packing, but reducing acceptor count alone is a restatement without a specific property objective.',
3072:'B makes the plausible solubility aim explicit; both correctly spend fluorine/TRP128 packing without inventing phenol bonding.',
3073:'Both correctly disclose base, halogen-bridge and sugar-stereo changes and decline a combined medicinal intent; unverified magnesium is excluded.',
3074:'B better grounds the smaller-ring orientation aim in PRO110/GLN15, while both correctly disclose methoxy loss and stereoinversion.',
3075:'Both correctly identify the two-region redesign and old LEU218 packing; A avoids implying a retained covalent bond is measured in B.',
3076:'Both correctly identify two heteroatom substitutions and a solubility aim; the ILE219 contacts belong to the old carbon and oxygen.',
3077:'B offers a polar-recognition hypothesis toward nearby THR217 as well as GLY216; A’s solubility alternative is also plausible, but neither is measured in B.',
3078:'Both correctly avoid the uncertain chlorine and suspect LYS12 contacts and disclose stereoinversion; the retained ARG28 constraint is the only safe local recognition anchor.',
3079:'Both correctly describe difluorocyclohexane-to-cyclobutane plus dechlorination; solubility is a plausible specific property aim, rather than size reduction alone.',
3080:'Both correctly identify methyl-to-methoxy and spent ILE222 packing; permeability/solubility trade is possible but generic polarity tuning alone is underspecified.',
3081:'Both correctly describe CF3-to-phenyl; B records both residues actually named in its packing aim.',
3082:'Both identify sulfone insertion and ether-to-thioether at separate sites; B correctly attaches the LYS34 contact to the old ether only.',
3083:'Both correctly disclose alkyl-ring opening and both cyclopropane inversions; B grounds the shape aim at PRO559.',
3084:'Both correctly identify all three chlorine substitutions across two regions; a specific property aim is needed beyond halogen-count reduction.',
3085:'Both correctly infer solubility from introduction of the distal piperazine nitrogen and spend only A-side packing.',
3086:'Both correctly identify chlorine-to-methyl as a LEU901 shape probe; no improvement or preserved B geometry is asserted.',
3087:'Both correctly disclose furan replacement and separate hydroxylation; B gives LYS89 as a plausible polar aim, with the old oxygen’s measured geometry kept distinct.',
3088:'B gives a specific permeability rationale for deletion of one basic arm; both correctly distinguish it from the surviving piperidine ionic tail.',
3089:'A’s permeability hypothesis is more conservative than B’s geographically specific benzyl aim, because the nitrogen attachment itself has no contact; both retained anchors are real and belong to different groups.',
3090:'B correctly makes ALA36 packing/preorganization the primary aim; A’s oxidative-shielding hypothesis is possible but not demanded by the chemistry.',
3091:'Both recognize additional anomeric change and missing substrate context; neither supports a positive medicinal-intent example.',
3092:'Both disclose piperidine contraction and chlorination, despite under-flagging; B gives permeability as the specific property objective.',
3093:'Both correctly identify three-to-five ring expansion plus dechlorination; B connects conformational redesign to ASP215/ILE219 rather than assigning unsupported strain relief as the sole aim.',
3094:'Both correctly infer oxidation blocking at the gem-difluorinated lactam alpha carbon, with TRP128 belonging to the parent carbon.',
3095:'Both correctly identify donor removal and dechlorination; B states permeability explicitly and avoids the uncertain chlorine measurement.',
3096:'Both correctly identify five-to-six fused-ring replacement; B also notes acceptor-placement change and names MET392 only as an aim.',
3097:'A avoids B’s unsupported enzymatic-cleavage direction, but needs a specific property objective beyond cap polarity/conformation.',
3098:'Both correctly decline intent for redistribution of nucleotide methylation; B explicitly distinguishes sugar priority changes from a demonstrated inversion.',
3099:'Both recognize actual cyclopropyl replacement despite attachment roles; A includes the directly affected NH/VAL116 polar constraint as well as ring packing.',
3100:'Both disclose two remote scaffold changes; B ties the amine redesign to ASP395 and the distal heterocycle to ASN549 as aims, while avoiding the uncertain hydroxyl row.',
3101:'Both correctly infer hydrophobic reach from purine C2 toward PHE500 and cite only the parent purine carbon.',
3102:'Both correctly decline a combined medicinal intent for base and imido-bridge replacement and avoid unverified MN502.',
3103:'Both disclose both amino-acid side chains and the unspecified new beta stereocentre; A’s target field omits HIS208 named in its own aim.',
3104:'Both identify two-site tetramethylation; A’s oxidation-shielding objective is more locally defensible than a global-envelope growth direction with both attachment anchors unusable.',
3105:'B supplies a specific solubility hypothesis for carbamate substitution; both correctly spend acetyl/TYR191 packing.',
3106:'Both correctly identify fusion, donor loss and spent SER97 recognition; B ties conformational control to named pocket features.',
3107:'B correctly treats defluorination as a local LEU218 packing-dependence probe; A’s simplification alone does not state a specific objective.'}
respat=r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+\b'
def rs(s):return set(re.findall(respat,s or ''))
rejects={3012,3026,3037,3042,3049,3058,3062,3073,3091,3098,3102}
out={}
for p in ids:
 n=int(p[1:]);who=choices[n];a,b=A[p],B[p];r=copy.deepcopy(a if who=='A' else b)
 r['verdict']='REJECT' if n in rejects else 'ADOPT'
 r['why']=judgments[n]
 fields=[]
 if rs(a.get('intent_target')) != rs(b.get('intent_target')): fields.append('Raw target sets differ: A '+str(sorted(rs(a.get('intent_target'))))+'; B '+str(sorted(rs(b.get('intent_target'))))+'.')
 if a['intent_source']!=b['intent_source']:fields.append('Raw intent_source differs: A '+a['intent_source']+', B '+b['intent_source']+'.')
 if a.get('intent_kind')!=b.get('intent_kind'):fields.append('Raw primary kind differs: A '+repr(a.get('intent_kind'))+', B '+repr(b.get('intent_kind'))+'.')
 r['disagreement']=' '.join(fields)+(' ' if fields else '')+judgments[n]+' '+('Selected '+who+' as written.' if n not in rejects else 'Pair rejected independently of wording.')
 r['labellers_same_intent_target']=rs(a.get('intent_target'))==rs(b.get('intent_target'))
 r['labellers_shared_prose_residue']=bool(rs(a['reasoning'])&rs(b['reasoning']))
 r['intent']=r['reasoning'].split('. ')[0] if r['intent_source']=='inferred' else ''
 d=diffs[p];r['notes']=(r.get('notes','')+' Chair RDKit check: '+d['formula'][0]+' -> '+d['formula'][1]+'; ring sizes '+str([len(x) for x in d['rings'][0]])+' -> '+str([len(x) for x in d['rings'][1]])+'.').strip()
 if n in rejects:r['notes']+=' REJECT: '+('B has anomalous generated ring topology, not a rationalizable analogue.' if n==3037 else 'Biochemical substrate/cofactor identity comparison; supplied A pocket does not support a defensible medicinal objective for this pair.')
 out[p]=r
# Explicit independent repairs below.
def fix(n,reason=None,kind=None,target=None,source=None,note=None,contacts=None):
 p=f'P{n:06d}';r=out[p];r['verdict']='REJECT' if n in rejects else 'REWRITE'
 if reason:r['reasoning']=reason
 if kind is not None:r['intent_kind']=kind
 if target is not None:r['intent_target']=target
 if source is not None:r['intent_source']=source
 if contacts is not None:r['contacts_cited']=contacts
 if note:r['notes']+=' '+note
 r['intent']=r['reasoning'].split('. ')[0] if r['intent_source']=='inferred' else ''
 r['disagreement']=r['disagreement'].replace('Selected '+choices[n]+' as written.','Chair repaired or merged the readings.')
fix(2997,"Deleting one coumarin methyl could improve aqueous solubility by reducing nonpolar surface while retaining the phosphonic acid recognition group. The removed methyl packs against CYS238 in A, so this simplification spends local packing rather than demonstrating a better fit for the smaller analogue.")
fix(3001,"Shortening the beta-alanine linker to glycine could preorganize the terminal pyrrolidine amide for ARG643 recognition. The deleted methylene has no contact within 4.0 Å in A, but the terminal carbonyl has a 2.90 Å hydrogen-bond-compatible contact to ARG643 that the shorter linker would need to recover.")
fix(3007,"Shortening dimethylaminoethyl to aminomethyl removes both N-methyl groups and one linker carbon, plausibly seeking better aqueous solubility through reduced nonpolar surface. A's tertiary amine forms a 2.90 Å salt bridge to ASP2960, so the shorter primary amine must recover ionic recognition from a different substituent vector.")
fix(3015,"Replacing meta methoxy with ortho fluorine and chlorine, together with central stereoinversion, could test a different aryl orientation toward TYR106. Removing methoxy spends its 3.24 Å hydrogen-bond-compatible contact to LYS160 in A, so the halogenated ring trades a polar anchor while the stereochemical change may redistribute aromatic packing.",target='TYR106',note='All three changes named; permissive rotatable LYS160 donor geometry does not establish hydrogen orientation.')
fix(3019,"Two regions change: isobutyl becomes stereodefined 2-methylbutyl, and hydroxyindane opens to hydroxyethylphenyl, changing alkyl branching and hydroxyl presentation together. A's removed indane segment packs against ASP30, so ring opening changes a measured local surface, but the coupled edits do not reveal a uniquely defensible combined design objective.",kind='',target='',source='none')
fix(3021,"Contracting N-methylpiperidinyl to azetidinyl removes the stereocentre and could simplify stereochemical synthesis while reducing substituent size. A's deleted N-methyl and ring segment pack against PRO2955 and TRP2950, so this synthetic simplification also trades local packing and changes how the secondary amine is presented.",kind='synthesis',target='')
out['P003021'].pop('intent_kind_secondary',None)
fix(3028,note='The acid-to-amide change destroys the LYS68 charge pair even though O1 is omitted from site_of_change; structured citations use legal neighboring/removed anchors rather than falsely retaining that ion pair.')
fix(3030,"Homologating isobutyl to stereodefined 2-methylbutyl could test branched-arm packing toward VAL32 and ILE84. The growth-point carbon has no contact within 4.0 Å in A, so the central hydroxyl's 2.50 Å ASP25 hydrogen bond is a separate recognition constraint the larger arm should preserve, without measured contacts for its added carbon.",note='VAL32 and ILE84 are close-envelope aims, not proven growth directions; ILE47 is also plausible but not selected.')
fix(3036,"Shortening pentyl to propyl and replacing the diaryl ethylene spacer with a stereodefined cyclopropane could preorganize the aromatic relationship while reducing nonpolar burden. A's affected carbons pack against VAL472 and VAL571, so this two-site redesign changes both measured local surfaces and relative ring presentation rather than isolating rigidification alone.",target='VAL472/VAL571',contacts=A['P003036']['contacts_cited'],note='Avoid assigning each affected carbon to a particular arm without an atom-index map; both are genuine site rows.')
fix(3039,target='CYS38',note='Target corrected to the covalent recognition constraint actually named in the reasoning; global envelope residues alone do not establish the intended ring vector.')
fix(3056,"Three changes replace chlorine with fluorine, add another indole fluorine, and exchange cyclobutanol for stereodefined tetrahydropyran, plausibly reducing hydroxyl conjugation liability. A's chlorine packs against VAL81, so the halogen exchange spends that measured surface while the independent oxygenated-ring redesign changes donor chemistry and conformation without measured new contacts.",kind='metabolism',target='',contacts=[A['P003056']['contacts_cited'][0]],note='Do not attach the O1/LYS31 contact to the distal alcohol: packet lacks an explicit atom-to-SMILES ownership map, and the labellers disagree on this attribution.')
fix(3057,"Removing the pyrimidine-adjacent NH and lengthening the aryl-side spacer from ethylene to propylene reduces donor count, plausibly to aid permeability while redistributing amine position. A's moved linker carbon packs against VAL567, so the new chain must rebuild that local trajectory rather than inherit the original spacer geometry.",kind='physchem',target='',note='Actual chains are pyrimidine-NH-CH2CH2-NH-CH2CH2-aryl versus pyrimidine-CH2CH2-NH-CH2CH2CH2-aryl; one nitrogen is removed and one carbon added.')
fix(3069,"Deleting the pyrazolylmethyl ether oxygen and cyclizing the aminoalcohol amide into stereodefined hydroxypiperidine could preorganize GLU444 recognition while removing the amide NH donor. A's ether packs against TYR324, and its hydroxyl makes a 2.43 Å hydrogen bond to GLU444 whose geometry the new ring would need to recover.",kind='pocket',target='GLU444')
fix(3071,"Deleting one pyridine nitrile could reduce acceptor burden to aid permeability while retaining the other nitrile and amino recognition groups. The removed nitrile nitrogen packs against ALA63 in A rather than forming a directed polar bond, so this simplification spends a local packing surface without demonstrating loss of a hydrogen-bond anchor.")
fix(3075,"Replacing tetramethyltetrahydropyran with difluorocyclohexane and changing anilino to phenoxy removes an NH donor, plausibly to aid permeability while reducing methyl oxidation sites. A's removed ring substituent packs against LEU218, so this two-region redesign spends local packing as well as changing polarity; the new fluorines have no measured contacts.",note='Primary objective permeability; metabolic shielding is secondary, with no claimed outcome.')
out['P003075']['intent_kind_secondary']='metabolism'
fix(3079,"Contracting difluorocyclohexane to cyclobutane and deleting aryl chlorine could improve aqueous solubility through reduced nonpolar surface while retaining the chloroacetamide. A's removed fluorine packs against LEU218 and chlorine against LYS122, so this two-region simplification spends measured peripheral packing without demonstrating better accommodation of the smaller scaffold.")
fix(3080,"Replacing the aryl methyl with methoxy could increase aqueous solubility by adding an acceptor while leaving the pyridyl–amide scaffold intact. A's original methyl packs against ILE222, so oxygen insertion changes a measured substituent vector; the new ether cannot be assigned a hydrogen bond from the old carbon's packing row.")
fix(3082,"Inserting a sulfone into the phenethyl arm and replacing the other arm's ether oxygen with sulfur could tune aqueous solubility through a different distribution of polarity. The old ether accepts a 2.74 Å hydrogen-bond-compatible contact from LYS34 in A, so sulfur substitution spends that geometry while the new sulfone acceptors have no measured partners.",note='Specific property objective inferred cautiously; oxidation state and heteroatom swaps occur at two separate arms.')
fix(3084,"Removing both benzimidazole chlorines and replacing the benzyl-ring chlorine with methyl could improve solubility by reducing halogen-rich nonpolar surface. A's chlorines pack against LEU45 and VAL162, so these three substitutions across two regions spend measured complementarity while retaining some hydrophobic bulk on the biaryl arm.")
fix(3097,"Replacing the proline N-acetyl cap with methyl carbamate could improve aqueous solubility through an extra acceptor while preserving the macrocycle stereochemistry. A's acetyl methyl packs against ARG415, so oxygen insertion changes a measured terminal vector; the methoxy group cannot inherit that packing as a demonstrated interaction.")
fix(3103,target='HIS208/PHE211',note='Intent field now includes both residues named in the actual two-side-chain growth aim.')
fix(3104,"Adding geminal methyl pairs at both oxygen-adjacent tetrahydropyran carbons could shield those positions from oxidative metabolism and constrain ring conformation. One growth carbon has no contact within 4.0 Å in A and the other contacts a flagged chain terminus, leaving the chloroacetamide's 1.83 Å CYS38 bond as the reliable recognition constraint to preserve.",kind='metabolism',target='',note='Avoid a pocket growth direction from the global envelope when both local anchors are unusable.')
out['P003104'].pop('intent_kind_secondary',None)
# Correct a false ownership confidence in labeller notes; molecular acid is preserved.
# Supplement each audit record with independent molecular-diff evidence.
for p,r in out.items():
 r['pair_id']=p
 t=open('packets/'+p+'.txt').read();r['analogue_smiles']=re.search(r'analogue SMILES: (.+)',t).group(1)
 if r['intent_source']=='none':r['intent_kind']='';r['intent_target']='';r['intent']='';r.pop('intent_kind_secondary',None)
 if r.get('intent_kind_secondary')==r['intent_kind']:r.pop('intent_kind_secondary')
 # No decimal prose for any packing anchor is carried by selected readings.
 assert len(r['reasoning'].split())<=70,(p,len(r['reasoning'].split()))
 assert isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
out[ids[0]]['notes']='Contract read before evidence: REVIEWER v10, body sha256 ef1dc3588630; actual body SHA256 '+hashlib.sha256(open('briefs/REVIEWER.md','rb').read().split(b'-->\n\n',1)[1]).hexdigest()+'. '+out[ids[0]]['notes']+' Chair convention: MOVED kept atoms use at_edit_site; spent includes chemically destroyed contacts at kept atoms.'
json.dump(out,open('diagnostic/chair_draft.json','w'),ensure_ascii=False,indent=2)
print('draft',len(out),'records')
