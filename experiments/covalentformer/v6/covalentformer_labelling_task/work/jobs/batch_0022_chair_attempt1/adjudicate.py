import json,re,copy
from pathlib import Path
A=json.load(open('label_out/raw/batch_0022_labA.json')); B=json.load(open('label_out/raw/batch_0022_labB.json')); G=json.load(open('graph_audit.json')); ids=json.load(open('pair_ids.json'))
# Choice is an adjudication of the supplied reading against the independently read page.
choices={2000+int(x):'B' for x in '420 424 429 438 441 442 446 447 450 455 457 460 461 462 463 464 468 472 474 476 478 481 482 485 488 493 498 499 502 505 510 512 513 514 516 517 518 521 523 524 526 527 528'.split()}
judgments='''2418|Both identify the two graph changes and the spent ILE168 packing; a solubility aim is more specific than ionisation tuning alone.
2419|Both correctly distinguish phenethyl growth from the measured SER49 attachment-carbon packing; the phenylalanine-directed aim is plausible, not observed.
2420|Both correctly identify alcohol-to-ester redesign, methyl loss and stereocentre removal; B states the permeability hypothesis and old-atom trade clearly.
2421|Both correctly identify two-carbon truncation and both spent terminal packing contacts; specify solubility as the property hypothesis.
2422|Both identify hydroxyl-to-fluorine replacement and the ASP387 contact; A's reduced conjugation liability is a defensible metabolic hypothesis, while B prioritises polarity.
2423|Both correctly place the F-to-Cl change at the MET221-facing aryl substituent and keep the larger halogen's fit prospective.
2424|Both identify phenoxy/anilino exchange and dimethyl oxygen-ring redesign; B better expresses the basicity objective and predicts preservation of the separate ASN42 anchor.
2425|Both exclude the uncertain chlorine row and use the adjacent PHE327-facing carbon; specify the non-pocket solubility hypothesis.
2426|Both recognise a coupled carotenoid unsaturation/hydroxylation comparison; this is a pigment/cofactor comparison rather than a medicinal analogue design.
2427|Both identify two independent methyl replacements and keep aromatic reach prospective; A additionally records the legal ARG252 boundary anchor.
2428|Both correctly distinguish chain homologation from a measured contact by the new carbon; A's narrower HIS345 target is sufficient and B's ILE347 extension is also plausible.
2429|Both identify isopropyl-to-chlorobenzyl replacement and unspecified edited stereochemistry; B adds the corroborated PHE211 face as an aim.
2430|Both correctly disclose three changes and cite deleted linker and aryl-halogen packing; give the size-reduction hypothesis a specific permeability objective.
2431|Both correctly identify benzotriazole N-regioisomerism and the moved SER148-facing linker atom; A names the adjacent PRO149 face as a plausible aim.
2432|Both identify hydroxypiperidine-to-Boc-piperazine replacement rather than literal oxygen growth; the protected synthesis handle is a coherent objective.
2433|Both identify two distant substituent redesigns; replace the loose aromatic-reach claim with a named preorganisation aim at the amine-ring contact.
2434|Both correctly describe meta carboxamide growth and ASN363 as an aim, with packing measured only on the substituted aryl carbon.
2435|Both correctly treat phenol addition toward GLN309 as prospective and cite the old aryl carbon rather than assigning its row to oxygen.
2436|Both identify N-aryl-to-chiral-fluoroalkyl replacement and spent packing; specify a permeability hypothesis for aromatic-burden reduction.
2437|A correctly describes the nonaromatic imine and generated ring reconstruction; B's diazene wording is wrong because B has N-N=C, not N=N.
2438|Both identify ester-bearing benzyl-to-thienylmethyl replacement and its ARG176/phenyl trade; B correctly classifies ester-hydrolysis liability as metabolism.
2439|Both correctly describe O-ethylation as a conjugation-blocking hypothesis and distinguish the phenolic oxygen's packing from a hydrogen bond.
2440|Both identify N-phenyl-to-ester-side-chain replacement and spent phenyl packing; specify the solubility hypothesis rather than aromatic burden alone.
2441|Both correctly identify aza removal and a noncontacting pyridyl nitrogen; the neighboring TRP128 packing is the legal edit-boundary constraint.
2442|Both identify ether-to-N-methylarylamine replacement; B's ionisation tuning needs a specific solubility hypothesis.
2443|Both correctly identify para ester growth and old-carbon ARG188 packing; their reversed target ordering is the same residue set.
2444|Both identify cyclic-amidine replacement plus fluorination; the clearest evidence supports preorganisation relative to the LEU195-facing old group, without claiming a new interaction.
2445|Both identify benzamide-to-benzimidazole replacement and basic-ring redesign; the deleted amide NH-PHE534 contact is a genuine trade.
2446|Both identify tail truncation and linker homologation; B more clearly states a permeability objective and the spent LYS103/TYR105 contacts.
2447|Both identify cyclopropylamino substitution and stereochemical changes; B explicitly records inversion at both pyrrolidine centres.
2448|Both correctly identify methyl-to-chlorine replacement, a plausible oxidative-soft-spot hypothesis, and spent PHE227 packing.
2449|Both identify cyclopentylmethyl-to-cinnamyl replacement; A's narrower PRO104 aim avoids unnecessary expansion and does not call mapper growth a literal edit.
2450|Both identify fluorophenyl-to-pyridyl replacement and two spent packing features; B states the solubility hypothesis specifically.
2451|Both identify two regions changed; B supplies the secondary-amide donor geometry while A supplies the deleted carbonyl packing, which can be merged without equating donor chemistry with atom deletion.
2452|Both correctly identify methyl-to-fluorine substitution, retained stereochemistry and the spent GLN156-facing methyl.
2453|Both identify CF3-to-iodine substitution plus separate defluorination; B's LEU218 extension is corroborated, while A's two named trade sites are sufficient.
2454|Both correctly describe bromination as a packing aim and cite only the old aryl carbon; A's ASP251 carbon-surface wording is more precise.
2455|Both identify carbonyl-to-methylene reduction rather than simple oxygen deletion; B avoids overstating permeability and explains the basicity hypothesis.
2456|Both correctly describe pyridyl growth from a TYR111-facing aryl carbon; B adds GLY113 as a possible aim, while A's narrower target suffices.
2457|Both identify cyclic-carbamate-to-lactam substitution plus chlorine relocation; specify permeability for the lower-polarity hypothesis.
2458|Both correctly identify ring contraction and NH-to-O exchange; A's covalent retained anchor is secure, while B's ASN42 anchor is also legal.
2459|Both correctly refuse to use the uncertain deleted hydroxyl row and anchor a catechol-liability hypothesis on the separate ARG148 salt bridge.
2460|Both identify diazabicycle formation and donor removal; B avoids extending the target to ASP887 without a necessary second contact claim.
2461|Both identify all three edits; B correctly gives acid neutralisation's LYS68 charge-pair consequence in prose, which A relegates to notes.
2462|Both identify O-demethylation plus N-methylation; B's polarity redistribution is more defensible than a specific metabolic pathway, but needs a permeability objective.
2463|Both identify exocyclic secondary-amide to N-acylazetidine reconnection; B better treats donor removal as a property hypothesis rather than a demonstrated ASN42-directed aim.
2464|Both identify ester hydrolysis and noncontacting deleted ethyl atoms; B correctly makes the remote sulfonyl contact's survival an expectation.
2465|Both identify chlorine-to-nitrile replacement; A's property interpretation is preferable to suggesting a particular HIS41-directed polar interaction from a carbon-facing row.
2466|Both identify oxygen-ring replacement and four methyl additions; A's conformational explanation is stronger than B's unproven oxidative shielding rationale, with a specific property objective added.
2467|Both correctly identify methylthio-to-cyclopropyl replacement, sulfur-oxidation liability and the two spent packing rows.
2468|Both correctly identify entire benzotriazolylacetyl deletion; B describes the histidine contact conservatively and keeps its carbonyl contact separate.
2469|A correctly avoids assigning the mapped O11 row to the methoxy group without an atom-connectivity map; B's ether ownership is not established by this packet.
2470|Both identify aminoethyl shortening and pyridylmethoxy growth; A states the aromatic TYR711 aim and uses its actual carbon boundary.
2471|Both correctly identify aminoalkyl-chain growth as a solubility hypothesis and refuse to infer an amine salt bridge from carbon packing.
2472|Both identify ester-to-amide hydrolysis-resistance design; B uses the legal protein polar partner instead of leaning on the cofactor row.
2473|Both correctly identify two methoxy additions and two TYR98-facing old aryl carbons, with the added ethers kept prospective.
2474|Both identify fused-ring-to-diazepane replacement and its solubility rationale, with real spent ILE219 packing; the anomalous remote covalent row is not needed.
2475|Both identify bromothienyl-to-methoxyphenyl replacement; do not infer geometric inversion solely from changed CIP labels when the sulfur-bearing substituent changes priorities.
2476|Both disclose contraction, primary-amine removal and O-to-N exchange; B specifies reduced basicity and correctly predicts survival of the remote covalent anchor.
2477|Both identify acetyl-to-thienopyridylcarbonyl replacement and the ARG415-facing old methyl; A avoids unnecessary TYR572 target expansion.
2478|Both identify furfuryl-to-butyl replacement plus ring hydrogenation; B better separates the core-boundary packing from the removed furan polar contact.
2479|A gives a specific envelope-supported pocket aim; B's empty pocket target and polarity classification do not explain why a positional isomer was made.
2480|Both recognise a flavin-nucleotide adduct comparison with aryl-amide deletion; A avoids unsupported atom-group ownership, and no medicinal aim is defensible.
2481|Both identify N-methyl-to-carboxyphenyl replacement; B's solubility rationale is more defensible than assuming a favourable acidic interaction toward a backbone oxygen.
2482|Both identify benzothienyl-to-cyclopropylphenyl replacement; B correctly classifies its stated sulfur-oxidation objective as metabolism.
2483|Both correctly describe nitrile growth toward ARG415 as an aim anchored on the old substituted carbon's packing.
2484|Both correctly identify ring replacement rather than simple cyclopropane growth; old mapped carbons provide edit-site anchors only.
2485|Both identify O-demethylation and noncontacting deleted methyl; B's solubility hypothesis does not assume the purpose was metabolite synthesis.
2486|Both correctly separate the spent methyl packing from the kept amino NH hydrogen bond; A's narrower LEU114 aim is sufficient.
2487|Both identify two branch homologations and predict new packing rather than measuring it; symmetry prevents unique branch correspondence.
2488|Both correctly identify imidazole-to-oxazole donor removal and the spent GLU318 NH hydrogen bond.
2489|Both identify linker insertion and distal carbon-to-oxygen replacement; give polarity tuning a specific solubility hypothesis.
2490|Both correctly identify N-phenyl growth and the original triazole nitrogen's ALA36 packing; A avoids unnecessary target expansion.
2491|Both correctly find no protein contact at any modelled atom; the remote cross-chain envelope residue cannot support a contact or an intent.
2492|A supplies a specific corroborated pocket aim; B correctly notes absent local contacts but its generic larger-surface aim and empty target are incomplete.
2493|Both identify the full aryl-pattern replacement; B is explicit about the changed stereochemical presentation and the spent methoxy contact.
2494|Both correctly identify amino-to-hydrazino growth and an ASN390-directed aim without upgrading the original amino packing to an H-bond.
2495|Both identify two nucleotide modification sites and the real deleted methyl contact; this biochemical comparison lacks a defensible combined medicinal aim.
2496|Both identify a two-ended linker reconnection rather than size growth; A names both amide attachment changes more accurately than an exchange between unchanged scaffold nitrogens.
2497|Both identify branch homologation plus hydroxyindane formation; A states a prospective reach aim and does not assert stronger binding.
2498|Both identify morpholine-to-cyclopropyl replacement and its spent carbon packing; B supplies the specific permeability hypothesis.
2499|Both identify pyrrolyl-to-methyl truncation and two spent packing rows; B correctly classifies the stated heteroaromatic oxidation objective as metabolism.
2500|Both correctly identify methyl-to-chlorine substitution and distinguish its metabolic aim from measured TYR604 packing.
2501|Both identify ring expansion and replacement of the terminal alcohol; B correctly assigns HIS64 to the thioether arm and GLN92 to the cycloalkyl boundary, while A reverses these ownerships.
2502|Both correctly identify ester reduction to ether, retained stereochemistry, and removal of a packing oxygen rather than a supported hydrogen bond.
2503|Both correctly identify CF3 growth and a GLY134-facing old carbon; A's oxidation-blocking hypothesis is secondary to the explicit packing aim.
2504|Both identify ring contraction with a noncontacting deleted carbon; avoid predicting a retained geometry on the contracting ring itself and use a remote unchanged constraint.
2505|Both identify two phenol removals and acid addition; B makes the ionisable-solubility hypothesis specific and excludes the uncertain phenol row.
2506|Both correctly identify N-methyl-to-ethyl growth; A avoids treating adjacent donor geometry as measured preservation and keeps the added carbon prospective.
2507|Both disclose ring contraction and NH-to-O exchange with no usable changed-site contacts; the remote covalent anchor is a valid predicted constraint.
2508|Both identify second ortho chlorination and a plausible biaryl-torsion/packing aim without asserting a measured chlorine contact.
2509|Both identify ester hydrolysis and meta-to-para relocation despite the incomplete mapper; A states the solubility hypothesis specifically.
2510|Both correctly identify gem-dimethyl formation and destruction of one stereocentre; B's description of the fused-ring methine is clearer.
2511|Both correctly identify aromatic chlorine growth and old PHE268 packing; A avoids an unnecessary metabolic hypothesis.
2512|Both identify replacement of two phenethyl-ring methoxy groups; B's metabolic-liability rationale is more directly inferable than A's specific ASN1640 polar aim.
2513|Both correctly identify 1-phenylpropylamino growth toward TRP310; B explicitly acknowledges the new unspecified centre.
2514|Both correctly identify bromothienyl-to-halophenyl replacement; A states a metabolic hypothesis without asserting the replacement is oxidation-resistant as a result.
2515|Both correctly identify O-to-NH replacement and noncontacting changed oxygen; the solubility aim and remote covalent constraint are defensible.
2516|Both correctly identify bridge homologation plus stereodefined vicinal diol; B distinguishes the perturbed old ether contact from added hydroxyl aims.
2517|Both identify phenoxyethyl-to-indan-2-yl replacement; B is correct that the symmetric indan-2-yl attachment does not create an unspecified stereocentre, contrary to A.
2518|Both correctly identify bromine-to-fluorine replacement with positional relocation; B spells out the regioisomeric change accurately.
2519|Both correctly identify tert-butyl growth with only old-carbon packing measured; A's narrower GLY132 aim is sufficient.
2520|Both identify NMe2-to-OMe replacement with relocation and stereocentre specification; the old methyl packing is distinct from any new ether interaction.
2521|Both correctly identify benzamide-to-nicotinamide substitution and spent THR183-facing carbon packing; B states the solubility hypothesis specifically.
2522|A preserves the packing anchor correctly; B correctly recognises destruction of thioether acceptor chemistry, so merge that polar trade without crediting new oxygens.
2523|Both identify sulfonamide replacement plus fluorination; B gives the more explicit donor-acidity/polarity hypothesis and does not assign sulfonyl contacts from old atoms.
2524|Both correctly identify annulation and removed methyl; B additionally cites a legal TRP579-facing annulation boundary.
2525|Both identify carboxamide-to-diaminoacid-chain replacement; A's two separate packing rows are defensible and the new charge interactions remain aims.
2526|Both identify two halogen changes plus stereochemical specification; B provides both legal old-site packing anchors.
2527|Both identify two redesigned arms; B's oxidative-liability hypothesis is plausible but A's flexibility argument is stronger, with a specific permeability objective needed.
2528|Both correctly identify basic amino-alcohol growth at a noncontacting site; the separate GLU26 phenol contact is a predicted constraint only.
2529|Both correctly identify tert-butyl growth toward LEU542 and cite only the old aryl-carbon packing.
2530|Both identify base replacement and bridge rehalogenation; missing template context precludes a defensible combined medicinal-design intent.
2531|Both correctly identify heteroaromatic replacement plus real alpha-centre inversion; A provides the separate MET392 boundary constraint without assuming metal geometry survives.
2532|Both identify acetyl-to-imidazolylpyridylcarbonyl replacement; A's narrower ARG415-directed aim is sufficient and no new heteroaryl contact is measured.'''
J={f'P{int(line.split("|",1)[0]):06d}':line.split('|',1)[1] for line in judgments.splitlines()}
assert set(J)==set(ids)
D={}
res=lambda s:set(re.findall(r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+(?:\([A-Za-z0-9]+\))?',s or ''))
for k in ids:
 n=int(k[1:]); source=choices.get(n,'A');r=copy.deepcopy((A if source=='A' else B)[k]);r['verdict']='REJECT' if n in [2426,2437,2480,2491,2495,2530] else 'ADOPT'
 r['why']=J[k];r['disagreement']=f"A target: {A[k].get('intent_target') or '(empty)'}; B target: {B[k].get('intent_target') or '(empty)'}. "+J[k]
 r['labellers_same_intent_target']=res(A[k].get('intent_target'))==res(B[k].get('intent_target'))
 r['labellers_shared_prose_residue']=bool(res(A[k]['reasoning'])&res(B[k]['reasoning']))
 r['intent']=r['reasoning'].split(';')[0].split('. ')[0] if r['intent_source']=='inferred' else ''
 g=G[k];r['notes']=f"Independent packet and RDKit review: formula {g['formula'][0]} -> {g['formula'][1]}; ring sizes {g['rings'][0]} -> {g['rings'][1]}; ring-complete order-sensitive MCS {g['mcs_atoms']} atoms (time-limited search); centres {g['stereo'][0]} -> {g['stereo'][1]}. "+J[k]
 D[k]=r

def rewrite(n,text,kind=None,target=None,contacts=None,changed=None):
 r=D[f'P{n:06d}'];r['reasoning']=text;r['verdict']='REWRITE' if r['verdict']!='REJECT' else 'REJECT'
 if kind is not None:r['intent_kind']=kind;r['intent_source']='inferred' if kind else 'none'
 if target is not None:r['intent_target']=target
 if contacts is not None:r['contacts_cited']=contacts
 if changed:r['changed_group']=changed
 r['intent']=text.split(';')[0].split('. ')[0] if r['intent_source']=='inferred' else ''
rewrite(2418,"Opening the spiroazetidine into an aminoethyl-piperidine linker and replacing the distal ether oxygen with NH could increase ionisation to favour aqueous solubility while changing conformational freedom. The removed spiro-ring carbon packs against ILE168 in A, so this two-site redesign must re-establish that local fit.")
rewrite(2421,"Shortening the aryl pentyl chain to propyl plausibly seeks better aqueous solubility by reducing hydrocarbon content. The deleted terminal carbons pack against VAL472 and ALA475 in A, so this property hypothesis trades against measured nonpolar complementarity at the chain end without establishing how the shorter analogue binds.")
rewrite(2425,"Replacing benzimidazole chlorine with nitrile plausibly tests whether a less lipophilic acceptor-bearing substituent favours aqueous solubility. The adjacent aryl carbon packs against PHE327 in A, providing a local constraint, while the chlorine row is uncertain and cannot establish a contact for the nitrile to preserve.")
rewrite(2430,"Three changes shorten the chloroacetamide linker, contract tetrahydropyran to cyclobutane, and remove aryl chlorine, plausibly testing permeability through reduced size and acceptor count. A's deleted linker carbon packs against ILE168 and chlorine against LYS122, so both measured packing features are at risk in this coupled redesign.")
rewrite(2433,"Two distant redesigns replace methylamino with benzothiophenylmethylamino and dimethylpiperidine with a stereodefined spiroamine, plausibly combining aromatic expansion with preorganisation near TRP431. A's removed amine-ring carbon packs against TRP431, so that ring redesign must recover its local fit independently of any recognition gained by the enlarged aromatic arm.",'pocket','TRP431',B['P002433']['contacts_cited'])
rewrite(2436,"Replacing the N-linked trifluoromethoxyphenyl with a chiral trifluoroalkyl group plausibly tests permeability through reduced aromatic surface and acceptor count. A's removed aryl carbon packs against LEU418 and its ether oxygen against LYS575, so the replacement trades two measured packing features for a different three-dimensional substituent.")
rewrite(2440,"Replacing triazole N-phenyl with methoxycarbonylmethyl plausibly tests aqueous solubility through reduced aromatic surface and added ester polarity. A's deleted phenyl packs against ALA36 and lies against ASP217, so the flexible ester side chain replaces an established local packing surface without a measured carbonyl interaction of its own.")
rewrite(2442,"Replacing the aryloxy linker with N-methylarylamino plausibly tests whether altered ionisation improves aqueous solubility while preserving the acetamide spacing. A's ether oxygen packs against TYR129, so the bulkier nitrogen linker must re-establish local complementarity rather than inherit a hydrogen bond, while the pyridyl amide remains unchanged.")
rewrite(2444,"Replacing phenethylamino with a para-fluorophenyl imidazoline plausibly preorganises the aromatic substituent toward the LEU195 face while changing basicity. A's removed chain carbon packs against LEU195, so cyclic-amidine formation and fluorination require a different local fit and donor presentation rather than establishing a new interaction.",'pocket','LEU195',B['P002444']['contacts_cited'])
rewrite(2451,"Replacing benzamide with naphthylamine and remodelling the spiroamine plausibly tests preorganisation near PHE534 alongside an enlarged aromatic surface. A's secondary-amide NH hydrogen-bonds to PHE534 at 3.11 Å and its carbonyl packs against ARG536, so both donor presentation and the removed acceptor's local packing change in this two-region redesign.",'pocket','PHE534',[B['P002451']['contacts_cited'][0],A['P002451']['contacts_cited'][0]])
rewrite(2457,"Replacing oxazolidinone with pyrrolidinone and relocating a benzyl chlorine plausibly tests permeability through reduced acceptor count alongside a different halogen pattern. A's removed ring oxygen has a 3.50 Å polar contact to LYS105 and the relocated chlorine packs against PHE91, so the two changes revisit distinct recognition regions.")
rewrite(2458,"Contracting cyclohexane to cyclopropane and replacing anilino NH with ether plausibly tests permeability through reduced size and donor count. The edited distal atoms lack reliable local contacts because their rows are noncontacting or terminal-chain contacts, so the separate 1.77 Å CYS38 covalent anchor is the measured constraint the redesign should preserve.")
rewrite(2462,"O-demethylating the aryl methoxy while N-methylating the imidazole redistributes donor capacity at two sites without changing formula, plausibly testing whether blocking the ring NH favours permeability. A's deleted methoxy methyl lies against SER67, so that peripheral packing is spent while the newly methylated nitrogen's local placement must be reassessed.",'physchem','')
rewrite(2463,"Replacing the exocyclic cyclobutyl secondary-amide linkage with an N-acylazetidine plausibly tests permeability by removing an NH donor while constraining the distal amide vector. A's kept boundary carbon lies against ASN42, so the ring reconnection must recover local packing rather than simply preserve the original secondary-amide geometry.",'physchem','')
rewrite(2465,"Replacing the benzyl-ring chlorine with nitrile plausibly tests aqueous solubility through a less lipophilic acceptor-bearing substituent. A's chlorine packs against HIS41, so the substitution trades a polarizable packing contribution for a linear polar vector whose orientation and hydrogen-bond partner cannot be established from the old halogen contact.",'physchem','')
rewrite(2466,"Replacing cyclohexane with tetramethyltetrahydropyran plausibly tests whether an ether improves aqueous solubility while the four methyl groups bias ring shape. Usable local edit-site contacts are absent or involve a chain terminus, so the separate 1.77 Å CYS38 covalent anchor is the measured constraint this distal redesign should preserve.",'physchem','')
# O11 ownership is not established: preserve the separate secure anchor and avoid an invented ether contact.
rewrite(2469,"Replacing 4-methoxypiperidine with stereodefined 3-hydroxypiperidine plausibly tests aqueous solubility through O-demethylation while relocating donor capacity. The packet does not securely associate the mapped changed oxygen with that ether, so the separate aldehyde-derived 1.43 Å LYS122 covalent anchor is the defensible measured constraint the distal redesign should preserve.",'physchem','')
# Changed ligand priorities do not establish an inversion; describe the available stereochemical specification conservatively.
rewrite(2475,"Replacing bromothienyl with ortho-methoxyphenyl plausibly tests a different aromatic shape and acceptor vector toward TYR106, with a changed core stereochemical specification. A's removed sulfur has a 3.21 Å polar contact to TYR106 and bromine packs against ARG13, so the replacement cannot be assumed to preserve either feature.")
rewrite(2479,"Moving morpholinoethoxy from para to meta plausibly redirects the basic arm toward the ARG878/ASP766 region without changing composition. Both mapped relocation atoms lack contacts in A, so a separate oxygen's 2.78 Å polar contact to ARG878 supplies a predicted constraint, rather than evidence for the relocated ether's new geometry.",'pocket','ARG878/ASP766')
rewrite(2489,"Inserting a methylene into the chloroacetamide linker and replacing a distal cyclohexane carbon with oxygen plausibly tests altered electrophile positioning alongside improved aqueous solubility. A's linker growth-boundary carbon packs against ILE168, so that geometry may change; the inserted carbon and new ether have no measured contacts.")
rewrite(2496,"Reconnecting both ends of the spirocyclic linker transfers chloroacetyl onto ring nitrogen and places the distal amide on an aminomethyl arm, plausibly testing preorganisation relative to ARG41. A's moved carbonyl carbon lies against ARG41 as packing, so this equal-formula topology change requires reassessment of the warhead-side junction.",'pocket','ARG41')
rewrite(2501,"Expanding cyclooctyl to cyclododecyl and replacing hydroxyethylthio with carboxyphenethylthio plausibly balances a larger hydrophobic appendage with an ionisable acid for aqueous solubility. A's thioether-arm boundary packs against HIS64 and its cycloalkyl boundary lies against GLN92, so neither enlarged region has a demonstrated new contact.",'physchem','',B['P002501']['contacts_cited'])
rewrite(2504,"Contracting N-cyclohexylmethyl to cyclopentylmethyl plausibly tests aqueous solubility through reduced hydrocarbon content while changing alicyclic shape. The deleted ring carbon has no contact within the stated cutoff in A, while separate TRP414 packing should remain a constraint; no direct measured contact can be assigned to the removed carbon.",'physchem','',B['P002504']['contacts_cited'])
rewrite(2507,"Contracting tetrahydropyran to cyclopropane and replacing anilino NH with ether plausibly tests permeability through reduced scaffold size and donor count. All listed edit-site atoms lack contacts within the stated cutoff in A, so the separate 1.83 Å CYS38 covalent anchor is the measured constraint the distal redesign should preserve.")
rewrite(2514,"Replacing bromothienyl with ortho-fluoro-ortho-chlorophenyl plausibly removes a thiophene oxidation liability while testing a different aromatic torsional profile. A's removed sulfur has a 3.21 Å polar contact to TYR106 and bromine packs against ARG13, so the replacement must recover recognition using different atoms and ring geometry.")
rewrite(2516,"Lengthening the macrocycle bridge by one carbon and introducing a stereodefined vicinal diol plausibly tests aqueous solubility through added hydroxyls while retuning ring conformation. A's kept bridge ether has a 3.06 Å LYS121 polar contact, so that local geometry may be perturbed; neither new hydroxyl has a measured contact.")
rewrite(2522,"Oxidising the phenethyl thioether to sulfone plausibly tests the oxidation product's metabolic stability while increasing polarity. A's sulfur has a 3.58 Å polar contact to GLN89 and packs against LEU197, so oxidation removes the thioether acceptor's chemistry at that junction; neither new oxygen inherits those measured contacts.",'metabolism','',[{'ligand_atom':'S16','partner':'GLN89.NE2','distance_A':3.58,'fate':'spent'},{'ligand_atom':'S16','partner':'LEU197.CD2','distance_A':3.41,'fate':'at_edit_site'}])
rewrite(2527,"Replacing phenoxyethyl with phenethyl and chlorophenylpropanoyl with difluorobenzoyl plausibly tests permeability through ether removal and reduced linker flexibility. A's deleted chlorine packs against ILE38 and a kept boundary carbon against TYR24, so this two-arm redesign trades measured positioning while shortening one acyl vector and removing a separate acceptor.",'physchem','',A['P002527']['contacts_cited'])
rewrite(2455,"Reducing acetanilide to ethylaniline plausibly tests whether removing a carbonyl acceptor favours permeability while changing peripheral nitrogen basicity. A's deleted carbonyl oxygen packs against GLN73, so the reduction changes local polarity and amide rigidity without spending a demonstrated directional oxygen anchor at that position.",'physchem','')
D['P002478']['contacts_cited'].append({'ligand_atom':'C28','partner':'MET785.CG','distance_A':3.59,'fate':'at_edit_site'})
D['P002438']['intent_kind']='metabolism'
D['P002482']['intent_kind']='metabolism'
D['P002499']['intent_kind']='metabolism'
D['P002512']['intent_kind']='metabolism'
D['P002485']['intent_kind']='physchem'
# More precise audit metadata, without altering adopted sentences.
for n in [2421,2430,2436,2440,2458,2466,2489,2504,2507,2516]:D[f'P{n:06d}']['intent_kind']='physchem'
D['P002503']['intent_kind_secondary']='metabolism'
D['P002522']['notes']+=' Kept sulfur acceptor chemistry is spent; its non-directional packing is separately at_edit_site.'
D['P002426']['notes']+=' MOVED convention throughout: at_edit_site records old geometry on kept relocated atoms, without predicting survival.'
D['P002418']['notes']='Contract v10, body sha256:ef1dc3588630; CHAIR_FULL.md read in full. '+D['P002418']['notes']
for n in [2424,2426,2430,2458,2466,2472,2474,2476,2480,2491,2495,2501,2507,2515,2517,2519,2528,2530,2531]:
 D[f'P{n:06d}']['notes']+=' Flagged termini, suspect/uncertain rows and cofactor-only aims were excluded; retained constraints are predictions, not B measurements.'
# Explicit explanatory intent field, not a second prose target.
for k,r in D.items():
 if r['intent_source']=='none':r['intent']='';r['intent_kind']='';r['intent_target']=''
 else:
  m=re.search(r'(?:plausibly |could )(.*?)(?:;|\. |$)',r['reasoning'])
  r['intent']=m[1] if m else r['reasoning'].split(';')[0].split('. ')[0]
 assert r['analogue_smiles']==re.search(r'analogue SMILES: (.+)',Path('packets',k+'.txt').read_text())[1]
 assert len(r['reasoning'].split())<=70,(k,len(r['reasoning'].split()))
 assert isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
Path('chair_draft.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
print('draft records',len(D))
from collections import Counter
print(Counter(r['verdict'] for r in D.values()))
print('same targets',sum(r['labellers_same_intent_target'] for r in D.values()),'shared prose',sum(r['labellers_shared_prose_residue'] for r in D.values()))
