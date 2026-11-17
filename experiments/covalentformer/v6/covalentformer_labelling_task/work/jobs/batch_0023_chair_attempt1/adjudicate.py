import json,re,copy
from pathlib import Path
A=json.load(open('label_out/raw/batch_0023_labA.json'));B=json.load(open('label_out/raw/batch_0023_labB.json'));D=json.load(open('molecular_diagnostics.json'))
# Explicit chair selection, after independent packet and molecular review.
choices='''
2533 A Both correctly withhold an aim for the ring/substituent redesign; A states the measured trade concisely.
2534 B Both correctly identify N-propyl growth at ASN151; B keeps the measured methyl distinct from added carbons.
2535 A A's specific N-dealkylation shielding hypothesis is more informative than B's broad basicity/permeability hypothesis; neither is measured.
2536 B Both identify LEU173 growth; B also correctly predicts preservation of the independently measured VAL123 anchor.
2537 A Both identify the deaza edit and permeability hypothesis; A needs only one retained lactam anchor.
2538 A B abstains from intent; A's donor-removal/permeability hypothesis is chemically plausible and explicitly inferred, with the PRO47 cost preserved.
2539 A Both correctly identify the hydrazino/piperazinyl exchange and solubility hypothesis; A appropriately qualifies donor geometry.
2540 B A proposes solubility whereas B proposes redistribution of packing; B ties that aim more directly to the departing CF3 contacts without assigning them to new groups.
2541 A Both identify dechlorination and relocation of ring basicity; A correctly excludes the terminal peptide as a local design anchor.
2542 A Both support permeability-driven tail simplification and the same two departing polar anchors; A states the full substitution accurately.
2543 B Both identify three substituent changes and ARG250 charge cost; B states the multiple sites explicitly.
2544 A Both support a smaller-halogen packing test at ILE291; neither establishes a binding gain.
2545 A Both infer physicochemical aims from the heteroaryl exchange; A's single solubility hypothesis avoids adding an unnecessary oxidation claim.
2546 A Both correctly flag adduct versus unreacted warhead and decline a forward design aim.
2547 A Both correctly identify methylene insertion and the TYR111 junction; B includes TYR111 in target although its aim clause points mainly toward GLU112.
2548 A Both use a retained anchor because local edited contacts are absent or terminal; A's ILE219 contact is a valid constraint near the redesigned acyl centre.
2549 A Both correctly describe ring expansion and VAL116/ASN118 packing; A names the cycloalkylamino connectivity clearly.
2550 A Both identify succinimide expansion and aminomethyl growth; both alternative site packing anchors are real.
2551 B Both name shortening plus fluorination; B explicitly includes both LEU195 and LEU291 in the inferred preorganisation aim.
2552 A Both describe chiral tryptophanamide growth and use the legitimate retained MET878 anchor; target ordering differs only.
2553 A Both correctly distinguish the LEU162 attachment contact from the added amino donor's intended role.
2554 A Both infer reduced lipophilic burden for solubility and the same TYR240 cost; the extra retained contact in B is optional.
2555 B Both identify esterification and two heteroaryl substitutions; B uses legal changed-site anchors while acknowledging the omitted acid charge chemistry.
2556 B A points at PHE268 and B at TYR129; B's local torsional/packing hypothesis is more directly supported by the chlorine and neighboring sulfur rows.
2557 B Both identify the two redesigned regions and physicochemical/metabolic hypotheses; B's ester oxygen provides a direct departing-site anchor.
2558 B Both correctly identify two base exchanges and geometry-compatible GLN628 contact; B is conservative about polar geometry and replacement recognition.
2559 A Both support benzylamino growth toward TRP310 with the same attachment anchor; neither transfers that contact to new atoms.
2560 A Both identify all three halogen edits; A describes their combined footprint without assigning a retained-group contact to CF3.
2561 B Both infer oxidation shielding and recognise the new stereocentre; B makes the conditional nature of hydroxyl-contact preservation clear.
2562 A Both support an acidic bioisostere and avoidance of carboxylate conjugation; A additionally records LYS75 as the recognition aim named in its prose.
2563 A B offers broad polarity/flexibility balancing; A's synthesis simplification is a plausible specific purpose for replacing the spiro unit with diethyl.
2564 B Both avoid suspect LYS12 and uncertain chlorine rows; B uses two real kept boundaries for the expanded aromatic-group aim.
2565 B Both correctly describe amino/hydroxyl exchange; B explicitly considers keto tautomerism rather than assuming a fixed hydroxyl donor.
2566 B A sees no coherent aim; B plausibly identifies removal of aldehyde reactivity, but the unlisted spent covalent carbon is an audit-map defect.
2567 B Both infer a torsional/packing test toward LEU17; B uses the neighboring aryl anchor rather than A's more distant polar anchor.
2568 A Both support N-arylation at the amide; A names the local LEU932/TYR931 aim while acknowledging the original donor contact may be perturbed.
2569 B Both identify the spiro linker and amide exchange; B correctly spends the old amide contact instead of treating the reorganised covalent vector as undisturbed.
2570 B Both agree on ortho-to-meta chlorine relocation and TYR129 packing; the site mapper omits the moving chlorine in both readings.
2571 A A prioritises reactive-vector placement and B solubility; both are plausible, and A captures the measured linker trajectory as the primary trade.
2572 B Both correctly identify sulfur-to-N-methyl-pyrrole replacement; B adds a genuine adjacent VAL253 boundary contact.
2573 A Both correctly infer polar growth toward TYR204; A avoids needing an extra retained anchor for this single-site growth.
2574 A A abstains and B hypothesises a hydrolysis-resistant probe; the combined nucleotide-state and sugar change lacks a sufficiently specific design interpretation here.
2575 B A emphasises shape at VAL493/HIS496 and B permeability; removal of the cap ether supports B's non-pocket hypothesis without forcing a spatial target.
2576 A Both infer solubility-driven aryl truncation and identify the same deleted phenyl footprint; suspect magnesium rows are excluded.
2577 B Both infer heteroaryl shape tuning; B records both ARG660 and SER693 sites supported by the departing ring atoms.
2578 B Both identify the two-region redesign; B's basicity reduction follows directly from deletion of the tertiary amine, more securely than A's solubility claim.
2579 A Both identify ester contraction and substituted triazine replacement; A spells out all four chemical changes and the same valid pocket trade.
2580 B Both identify malformed generated-looking B connectivity and decline a design aim; B preserves the real GLU199 anchor.
2581 B Both support a flexible butyl projection; B explicitly names both residues contacted by the departing cyclopropyl group.
2582 B Both identify uracil/adenine exchange; B distinguishes the poorly oriented ARG531 approach from an H-bond.
2583 B Both decline an aim for the combined nucleotide base/bridge/stereo change; B anchors both bridge and base consequences without assigning new contacts.
2584 A Both support side-chain rigidification at HIS333/VAL262; A avoids counting the constrained bond geometries as independent lost rotors.
2585 A Both identify phenol removal plus meta pyridyl growth; A's ASN85-centred recognition test is adequate, whereas B adds THR229 as another plausible aim.
2586 A Both identify the two-site scaffold redesign and loss of the lactam oxygen contact; A states the permeability hypothesis specifically.
2587 B Both identify defluorination and gem-dimethyl growth; target sets are identical after ignoring order.
2588 A Both support eliminating an O-dealkylation site and the same two departing packing contacts.
2589 B Both support a proline-derived solubility handle with no measured growth-site contact; B qualifies preservation of the GLU26 anchor.
2590 A Both correctly identify pyridine-to-chlorophenyl redesign and local LEU380/MET434 packing; A uses the strongest direct departing-site anchor.
2591 B Both identify cyclopropyl replacement and phenol addition; B's SER511 target and growth anchor support the second changed site more directly.
2592 B Both identify methyl growth from a MET641 packing boundary without attributing its contact to the new methyl.
2593 B A proposes a metabolic soft-spot aim and B a packing test; B's PHE580-centred shape hypothesis is better grounded than assuming pyrrole oxidation was the objective.
2594 B Both identify neutral N-aryl tetrazole formation; B avoids treating polarity adjustment alone as a demonstrated solubility gain.
2595 A A emphasises packing contour and B size reduction; A links the simpler cap to the measured CYS285/LEU340 footprint.
2596 A Both identify ester growth at the LEU162 boundary; A correctly distinguishes backbone-directed aim from the actual carbon-side packing row.
2597 A Both correctly infer a basic solubility handle and exclude terminal VAL595 contacts; the retained ASN42 anchor is justified.
2598 A A targets HIS496 whereas B targets ARG489; both residues are available, but A's cap-shape aim does not imply observed reach by the new linker.
2599 B A improperly uses ARG404 despite the clash disclosure; B correctly excludes all contacts to that suspect residue and uses the valid departing fluorine row.
2600 B Both identify demethoxylation and Cl/CF3 substitution; B correctly preserves the poor geometry qualification on HIS160.
2601 B Both identify pyridyl nitrogen relocation and the HIS163 anchor at risk; B explicitly distinguishes its legal neighboring ASN142 citation from the omitted moving nitrogen.
2602 B Both infer physicochemical tuning without a local contact; B names solubility as a specific objective and uses the legitimate retained core anchor.
2603 B Both correctly identify the two heteroatom exchanges and unavailable local anchors; B uses the measured covalent constraint conditionally.
2604 B Both infer a larger polar/aromatic projection; B records both GLN234 and VAL175 as the intended recognition region while keeping CF3 contacts separate.
2605 A A and B disagree on atom ownership and spatial targets; neither establishes that the mapped deleted carbon is the methyl rather than a remapped ring atom.
2606 A Both identify ester deletion plus fused-core redesign; A correctly classifies avoiding ester hydrolysis as metabolism rather than B's physchem primary.
2607 A Both identify two changes and the LYS122 chlorine packing cost; A states solubility as a specific inferred purpose.
2608 B Both correctly identify ring-N reorganisation and exocyclic basic amine; B adds a valid neighboring PRO47 boundary constraint.
2609 A Both identify coumarin/lactam and methyl/bromine substitutions; A's hydrolysis-liability hypothesis supplies a specific non-pocket aim without claiming new contacts.
2610 B Both identify three edits; B's reduced chelation/basicity hypothesis is more precise than A's generic nonspecific metal-binding language.
2611 B Both support reduced aromatic burden for solubility; B accurately describes the departing phenoxy footprint.
2612 B Both support methoxy growth toward ILE146 and distinguish new atoms from the attachment row.
2613 A Both support an acidic solubility handle and the LYS361 boundary contact; A gives a complete measured trade without a new acid-contact claim.
2614 B Both identify ring opening, defluorination and amine displacement; B describes the linker extension directly and avoids a cofactor-directed claim.
2615 A Both identify both distant redesigned regions and the same legal HIS41/TYR24 anchors; metal geometry is barred in both readings.
2616 A B infers polar recognition at LEU267/TYR271; A's increased aqueous polarity is a plausible non-pocket purpose and does not infer new H-bonds.
2617 A Both identify two sites and identical target sets; A stresses the conformational aim and both real local constraints.
2618 A Both identify linker replacement and alcohol inversion; A's ILE219-centred geometric test is sufficient without B's additional ASN42 aim.
2619 B Both identify two heteroatom replacements and no reliable local anchor; B uses the unchanged ASN42 donor contact as a conditional preservation constraint.
2620 B Both support masking phenolic conjugation; A adds a TYR591 packing aim, while B keeps the primary metabolic objective separate from boundary evidence.
2621 B A prioritises permeability and B pocket-recognition balancing; B uses valid anchors at both redesigned regions and fully names their substituted ring identities.
2622 B A points toward TRP36 and B toward GLU401; B's neighboring ring contact offers the closer defensible anchor for the poorly modelled distal arm.
2623 B Both infer alternative ASP312 polar recognition for the thiocarboxamide; B makes tautomer and donor geometry limits explicit.
2624 B Both identify two-region shape/stereo redesign; B also states the altered alcohol's real ASP30 contact without falsely retaining its geometry.
2625 A Both identify both regions including methyl relocation, thione and halogen changes; A is explicit about the fluorine relocation and real departing contacts.
2626 A Both identify cyclopropane expansion plus O/NH exchange; A's ILE219 anchor is directly on the heteroatom substitution, while B adds a less certain ring assignment.
2627 B Both correctly describe methoxyethyl homologation and the same target set; B qualifies the original ether as packing.
2628 B Both identify both arm changes; B appropriately calls the fixed-backbone LEU106 interaction an H-bond and keeps the Tyr contact conservative.
2629 A Both decline a specific aim for the internal cyclisation/reduction/stereo transformation; A states that the original anchor geometry cannot be projected into B.
2630 B Both identify alkyl contraction/new centre and alcohol inversion; B records the actual ASP30 contact at risk without a false retained citation.
2631 A Both support the HIS41 nonpolar substituent test and use the departing chlorine's real row.
2632 B A infers solubility whereas B proposes polar recognition toward TYR711/TRP683; B uses a nearby protein anchor rather than assigning the heme row to a protein residue.
2633 B Both support benzothiazole annulation at GLN309 with the same two growth-boundary contacts.
2634 B Both infer blocking phenolic conjugation and recognise the GLU26 donor-contact cost; B explicitly distinguishes nitrile acceptor capacity from hydroxyl donation.
2635 A Both identify ring expansion toward PHE185; A describes the retained sulfonamide donor without inferring new ring contacts.
2636 B Both support the metabolic demethoxylation hypothesis alongside Cl/CF3 exchange; B cites the actual departing methyl as well as ether oxygen and chlorine.
2637 B Both identify two-methylene homologation and identical targets after ordering; B consistently treats distal-arm placement as a prediction.
2638 B Both infer neutralisation for permeability and correctly refuse to call LEU49 acceptor/acceptor proximity an H-bond.
2639 A Both support benzofuran methyl growth at LEU241 with the same measured boundary and polar constraint.
2640 B Both support Cl/methoxy substitution; B adds the real ILE46 attachment-boundary contact and names the peptide chain explicitly.
2641 B Both support nitro growth at SER508; B records the nearby ARG483 acid anchor as conditional recognition to preserve, not a nitro contact.
2642 B Both correctly identify CF3 relocation and the tautomer drawing change; both confront the mapper's omission of the actually moving fluorines.
2643 B Both identify the multisite aryl redesign and identical targets; B names three positions and includes a real ASN50 growth boundary.
2644 B Both identify para-Cl removal and ortho-methoxy growth; B includes a real LEU111 boundary instead of transferring the chlorine's TYR106 contact.
2645 A Both identify two redesigned regions; A includes the benzyl-derived footprint, although its mapped MOVED atom should use the consistent at_edit_site convention.
2646 A A infers local packing tuning and B physicochemical tuning; A's MET766/CYS775 aim is supported without using any unverified residues.
2647 A Both identify the deaza edit and permeability hypothesis; A avoids B's stronger assertion that removal of an incompatible row necessarily removes a real polar mismatch.
'''
out={}
for line in choices.strip().splitlines():
 n,s,comment=line.split(' ',2); k='P'+n.zfill(6);r=copy.deepcopy((A if s=='A' else B)[k]);r.update(verdict='ADOPT',intent=r.get('intent',''),why='Selected labeller '+s+' as written: the molecular edit and A-side contact ownership support this reading.',disagreement=comment)
 if not r['intent']: r['intent']= re.split(r'\. ',r['reasoning'])[0] if r['intent_source']=='inferred' else ''
 r['labellers_same_intent_target']=set(re.findall(r'[A-Z]{3}\d+',A[k].get('intent_target','')))==set(re.findall(r'[A-Z]{3}\d+',B[k].get('intent_target','')))
 r['labellers_shared_prose_residue']=bool(set(re.findall(r'[A-Z]{3}\d+',A[k]['reasoning']))&set(re.findall(r'[A-Z]{3}\d+',B[k]['reasoning'])))
 d=D[k];r['notes']='Chair independent RDKit check: '+d['formula'][0]+' -> '+d['formula'][1]+'; ring sizes '+str(d['rings'][0])+' -> '+str(d['rings'][1])+'; graph/MCS '+str(d['mcs'])+' atoms (bounded search, not proof of a unique atom map); stereo checked against connectivity. '+r.get('notes','')
 out[k]=r
assert set(out)==set(json.load(open('pair_ids.json')))
# Pair-level exclusions: these are evidence limitations, never stylistic penalties.
for n,why in [(2546,'The saturated A terminus is already covalently bonded to cysteine whereas B is its unreacted acrylamide: an adduct/warhead state comparison contradicts a forward analogue-design interpretation.'),(2580,'B loses the original ring system and introduces abnormal conjugated macrocyclic connectivity; RDKit confirms the disclosed generated-ring defect, so no chemically defensible positive design example is available.'),(2583,'The combined nucleotide base, halomethylene bridge and sugar stereochemistry changes are not an interpretable medicinal analogue-design comparison without templating context.'),(2574,'The combined sugar hydroxylation and monophosphate-to-triphosphate substrate-state comparison does not establish a sufficiently specific medicinal analogue-design trade from this packet.'),(2629,'Internal macrocyclic cyclisation, reduction and stereochemical rebuilding prevent treating these as comparable local analogue states; no specific design aim is defensible from A alone.')]:
 r=out['P'+str(n).zfill(6)];r['verdict']='REJECT';r['why']=why;r['notes']+=' Chair rejection is about comparability of the pair, not prose quality.'
# Targeted chair repairs, preserving honest chemistry where the site mapper fails.
def repair(n,reasoning,why,**kw):
 r=out['P'+str(n).zfill(6)];r.update(reasoning=reasoning,verdict='REWRITE',why=why,**kw)
repair(2566,'Expanding N-methylpiperazine to N-methyldiazepane while replacing the aryl aldehyde with methyl could test a less reactive analogue with altered amine geometry. A’s aldehyde-derived carbon is covalently linked to LYS122 at 1.43 Å, so removing its carbonyl chemistry forfeits that anchoring mechanism rather than simply changing ring size.', 'The pair supports a reactivity-control hypothesis, rather than rejection for unclear benefit; the mapper omits the aldehyde change and its spent covalent-contact chemistry.',intent='Test reduced aldehyde reactivity together with altered saturated-amine geometry.',intent_kind='physchem',intent_target='')
repair(2605,'Moving the aminopiperidine methyl from the 3-position to the 2-position relative to ring nitrogen plausibly tests conformational control of the ASP101-binding amine. A’s mapped edited piperidine carbon packs against GLY25, while its amine makes a 2.77 Å ASP101 salt bridge; the altered stereochemical context prevents assuming that donor geometry survives.', 'Both readings overinterpret the nonunique site map; describe the ring-region anchor without asserting that the mapped carbon is necessarily the methyl.',intent='Test conformational control of the amine vector toward ASP101.',intent_kind='pocket',intent_target='ASP101')
# Consistent handling of MOVED atoms: cite their starting contact as at_edit_site.
r=out['P002645'];r['contacts_cited'][1]['fate']='at_edit_site';r['verdict']='REWRITE';r['why']='The chemical redesign is correctly described by A; the mapped MOVED benzyl-derived carbon is an at_edit_site starting-geometry anchor under this file’s convention, not a deleted-atom identity claim.'
r['notes']+=' The MCS can exchange similar aryl fragments; C28 is used only to anchor A’s benzyl-region footprint, not to prove its atom survives in a particular B group.'
# Broader metabolic aim is not necessary where shape comparison alone explains the trade.
# All adopted sentences remain verbatim; notes and audit comments are chair-owned.
out['P002533']['notes']='Contract read before evidence: REVIEWER v10, body sha256 ef1dc3588630; CHAIR_FULL and KNOWN_DEFECTS read in full. MOVED citations use at_edit_site consistently for A-side starting geometry; spent covers deletion or destroyed contact chemistry. '+out['P002533']['notes']
for k,r in out.items():
 r['pair_id']=k;r['analogue_smiles']=re.search(r'analogue SMILES: (.+)',Path('packets',k+'.txt').read_text()).group(1)
 if r['intent_source']=='none':r.update(intent='',intent_kind='',intent_target='')
 assert len(r['reasoning'].split())<=70,(k,len(r['reasoning'].split()))
 assert type(r['labellers_same_intent_target'])==bool and type(r['labellers_shared_prose_residue'])==bool
Path('chair_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('Draft:',len(out),'pairs')
from collections import Counter
print(Counter(r['verdict'] for r in out.values()))
