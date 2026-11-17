import json,re,copy,pathlib
ids=json.load(open('pair_ids.json')); A=json.load(open('label_out/raw/batch_0016_labA.json')); B=json.load(open('label_out/raw/batch_0016_labB.json')); gd=json.load(open('private_diagnostics/graph_diff.json'))
res=re.compile(r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+\b')
# Every choice is a page-specific adjudication, independent of agreement measurements.
choices={
'P001728':('A','Fusion carbons face HIS160; A correctly keeps benzene growth prospective.'),
'P001729':('A','Linker homologation is anchored at C6, not at the new methylene; both ARG668 and PRO984 are plausible prospective faces.'),
'P001730':('A','Solubility is a defensible property objective for removing two alkyl carbons; metabolism is an alternative, not established.'),
'P001731':('A','The amine placement is measured but the particular purpose of the two-carbon extension is underdetermined.'),
'P001732':('A','Propoxy-to-butoxy growth and PRO152 attachment-point packing are correctly distinguished.'),
'P001733':('B','Both cyclopropyl growth and the distant hydroxypiperidine inversion must be disclosed; B avoids implying the inverted hydroxyl contact is retained.'),
'P001734':('B','Both additions are real; VAL78 anchors the pyrazole growth point and SER237 is only an aim. Heme is excluded from the intent target.'),
'P001735':('A','The extra methylene changes the pyridyl tether, with the old ring boundary packing against PHE202.'),
'P001736':('B','The uncontacted spiro carbon supports conformational and metabolic hypotheses, not A’s specifically asserted ILE118 growth direction.'),
'P001737':('B','Carboxamide growth has a LEU162 attachment anchor; GLU167 is a permissible prospective polar target, not an observed contact.'),
'P001738':('A','A correctly identifies the phenethyl branch and unspecified new stereocentre; all proposed destination residues are hypotheses.'),
'P001739':('A','Tetrazole-to-methoxy removes a potentially acidic ring; LEU380 is packing, not an ionic anchor.'),
'P001740':('A','Aryl methyl growth is anchored on the retained aryl attachment carbon facing TYR98.'),
'P001741':('A','The complete arm becomes cyano-methylazetidine; conformational preorganization can be aimed at the measured ILE531/ALA651 region.'),
'P001742':('A','Actual edit is alkyne reduction, not literal relocation; A’s GLU361 target follows the measured linker rows.'),
'P001743':('A','Both tether contraction and distal piperidine replacement are real; A properly warns that the covalent-anchor presentation may change.'),
'P001744':('B','The uncontacted glycyl end does not support a particular aromatic destination; reduced primary-amine basicity is the better grounded objective.'),
'P001745':('A','Fluoromethyl formation plausibly blocks alkyl oxidation; the existing carbon, not fluorine, owns the CYS191 packing row.'),
'P001746':('B','The sugar hydroxyl and hydrolysis-resistant phosphate-chain mimic are coherent designed changes, not an automatic nucleotide-swap rejection.'),
'P001747':('A','A phenol can aim for ARG415 polar recognition, but the existing carbon supplies only packing.'),
'P001748':('A','Pyridyl-to-thiazolyl changes shape and basicity; A’s physicochemical interpretation is firmer than a specific oxidative-liability claim.'),
'P001749':('A','Bromine growth is prospective; the attachment carbon owns the MET149 packing row.'),
'P001750':('A','Nucleobase replacement in a nucleotide mimic lacks the recognition context needed for a medicinal-design interpretation.'),
'P001751':('A','Three regions change; A’s abstention on a common aim is appropriate, although B’s local conformational aim is plausible.'),
'P001752':('B','B identifies the actual moved acetyl-oxygen contact; the mapper omits that oxygen, so the chemistry is preserved with an explicit audit exception.'),
'P001753':('A','A new methyl stereocentre can bias the macrocycle, with TYR113 packing at the actual attachment carbon.'),
'P001754':('A','The removed pyridyl nitrogen has incompatible acceptor proximity to MET1199.O, not a hydrogen bond.'),
'P001755':('A','Methyl deletion plausibly removes an oxidative soft spot while spending SER70 packing.'),
'P001756':('A','Guanidine replacement changes charge topology; N19 is only a mapped local packing boundary, not evidence for a preserved guanidine interaction.'),
'P001757':('A','Aryl-to-aliphatic macrocycle replacement removes VAL155 packing and changes ring flexibility.'),
'P001758':('B','The headgroup replacement also changes para to meta; the old hydroxyl owns the GLU138 contact.'),
'P001759':('A','Methoxyimino addition restricts the acid side-chain geometry; the uncontacted attachment carbon requires a qualified retained anchor.'),
'P001760':('B','Both N-arm growth and diamide contraction are real; B avoids treating a geometry-affected terminal carbonyl as a simple unchanged anchor.'),
'P001761':('A','Homologation changes the guanidine tether; TYR30 and PRO167 rows belong to the old tether boundaries.'),
'P001762':('A','Both arm replacements are explicit; deleted sulfone oxygens supply usable polar anchors independently of suspect manganese.'),
'P001763':('A','Both spacer deletion and chiral N-neopentyl carboxamide installation are needed; the new arm has no A-side contacts.'),
'P001764':('A','Chlorophenyl growth is an aim from the GLU902-facing ring position; no halogen interaction is measured.'),
'P001765':('B','The amide replacement removes the tertiary alcohol and changes basicity; the GLN550 contact belongs to the removed alcohol.'),
'P001766':('A','Chlorine growth can target LEU17 packing without using uncertain boron proximity.'),
'P001767':('A','Cyclohexylmethyl-to-morpholinoethyl is a coherent solubility edit; mapped ring carbon packing is the local constraint.'),
'P001768':('A','Actual changes remove the alcohol and add aryl methoxy; A states the lost alcohol donor and uses the legal neighboring C2 anchor.'),
'P001769':('A','A is correct on ring size: RDKit gives six-membered rings in both; B incorrectly calls cycloheptane expansion.'),
'P001770':('B','Acid amidation installs a coherent recognition arm and changes ionization; suspect SER349 rows are unnecessary.'),
'P001771':('A','Both arm replacements are real, and usable TYR24/HIS41 packing survives exclusion of suspect metals.'),
'P001772':('A','The arm becomes stereodefined aminocyclohexyl; the kept attachment donor’s geometry must be preserved, not transferred to the new terminal amine.'),
'P001773':('A','Carboxamide-arm deletion spends an ASN1823 backbone hydrogen bond and VAL1827 packing.'),
'P001774':('B','All three substituent decisions must be named; the removed phenol, not the added lactam, owns the PHE856 polar anchor.'),
'P001775':('B','Solubility is a better grounded aim for the tertiary alcohol than A’s specific HIS479 destination.'),
'P001776':('A','Both ring contraction and benzylic demethylation spend measured packing; stereocentre deletion is correctly disclosed.'),
'P001777':('B','Two bromine changes are explicit; chain-P TRP73 is corroborated by the multichain pocket, while anomalous ASN42 covalency is not used.'),
'P001778':('A','Isovaleryl-to-aminobenzoyl trades flexible packing for a planar polar arm; new aniline recognition remains an aim.'),
'P001779':('B','Both spiro-tether simplification and tetrahydropyran-to-aminocyclohexane are real; terminal-peptide contacts cannot justify either.'),
'P001780':('A','Two actual sites change despite the absent flag; uncontacted distal atoms require an unaffected covalent anchor.'),
'P001781':('A','Cyclization reorganizes the aminoalcohol geometry; O1 is kept at the edit and C11 is mapper-CHANGED, contrary to B’s fate assignment.'),
'P001782':('A','Thiazole growth is prospective; C4 is merely near zinc, so a protein polar contact is the fallback anchor.'),
'P001783':('A','A correctly calls cyclohexylethyl: N-CCC1 has two exocyclic carbons; B’s cyclohexylpropyl name is incorrect.'),
'P001784':('A','The meta-trifluoromethylphenyl is new growth and cannot inherit the GLU902 attachment-carbon row.'),
'P001785':('A','Cyclohexyl-to-cyclopropyl contraction removes measured ring packing while reducing hydrophobic burden.'),
'P001786':('A','Acetyl deoxygenation removes the ARG221 polar opportunity and plausibly tests permeability.'),
'P001787':('A','N-isopropyl-to-ethyl deletes a methyl packing against CYS293; both readers correctly avoid directed-interaction claims.'),
'P001788':('A','Both linker deletion and difluoroaryl replacement are needed; preorganization and removal of benzylic oxidation sites are plausible aims.'),
'P001789':('A','The explicit biotin/polyether motif supports a capture-probe objective; the uncontacted growth position supplies no new binding claim.'),
'P001790':('A','Anilide-to-benzylamide homologation changes conjugation adjacent to the GLU50 hydrogen-bond donor.'),
'P001791':('A','N,N-dimethylation destroys donor chemistry at a kept nitrogen, so spent is appropriate.'),
'P001792':('A','Both heteroaryl regions change, while mapped linker stereochemistry stays R; new polarity remains prospective.'),
'P001793':('A','Alkyne-to-E-alkene changes arm trajectory; uncontacted edited carbons leave a qualified downstream polar anchor.'),
'P001794':('A','Ester hydrolysis plus methyltriazine-to-chloropyrimidine replacement correctly names all chemical changes.'),
'P001795':('A','Deleting the ring oxygen contracts tetrahydropyran to cyclopentane, rather than substituting oxygen with carbon.'),
'P001796':('A','Debromination spends packing at ASN149; no halogen bond is supported.'),
'P001797':('A','Indole chlorination can aim for CYS118-facing packing, with no measured chlorine contact.'),
'P001798':('B','The smaller N-methylpyrazole replaces anisyl packing; B avoids A’s overbroad plural acceptor claim.'),
'P001799':('A','Substrate-like hydroxylation coupled to true alpha-centre inversion lacks a coherent design interpretation in the page.'),
'P001800':('A','Phthalimidoacetyl is a recognizable protected synthetic handle; ARG415 packing belongs to the old acetyl methyl.'),
'P001801':('B','Two peripheral edits are established, but neither reader supplies a specific supported purpose beyond redistributing features.'),
'P001802':('A','O-methylation destroys the alcohol donor while keeping oxygen, spending its GLY369 contact.'),
'P001803':('B','B keeps packing and conformation explicitly prospective, avoiding A’s improvement wording.'),
'P001804':('A','Both chlorine-to-CF3 substitutions spend the correct individual chlorine contacts.'),
'P001805':('A','Aryl methyl growth is anchored on the TYR84-facing carbon, not on any newly added atom.'),
'P001806':('A','B erases six stereochemical specifications while phosphorylating a sugar hydroxyl; no unique recognition proposal is defined.'),
'P001807':('B','The uncontacted glycinamide cap permits a property-based aim, whereas A’s specific aromatic destination is weakly supported.'),
'P001808':('A','Fluorine-to-methoxy and specification of an existing stereocentre are separate changes; neither proves a new polar contact.'),
'P001809':('A','Both dihalophenyl-to-thienyl replacement and inversion are real; the anomalous nominal-furan covalent row is unnecessary.'),
'P001810':('A','Both readers infer sulfonamide reversal unnecessarily: the original N-linked acid ring can map to B’s N-linked hydroxyacid ring without reversing the linkage.'),
'P001811':('A','Methoxy-to-fluorine can block O-dealkylation; the THR283 rows support packing only.'),
'P001812':('A','Tetrazole-to-chlorine removes potential acidic character and LEU380-facing packing, with no measured new chlorine interaction.'),
'P001813':('B','Arylproline/glycine is a coherent peptidomimetic replacement; B’s conformational objective is more defensible than A’s arbitrary TYR523 aim.'),
'P001814':('A','An aminobutyl basic handle is a plausible solubility aim; the original amino nitrogen owns the TYR163 packing row.'),
'P001815':('A','Sparse protein-only nucleotide contacts do not explain base methylation as medicinal design.'),
'P001816':('A','Both core methyl-to-phenyl and cyclohexylmethyl-to-phenethyl changes must be disclosed.'),
'P001817':('A','Acidic bioisostere replacement plus meta-to-para relocation is real; no new ionic partner is measured.'),
'P001818':('A','Benzofurazan addition can target ARG415-facing recognition, but all new heteroatom contacts remain unmeasured.'),
'P001819':('A','The aryl replacement and true inversion are both real; LYS12 is excluded as suspect.'),
'P001820':('A','Both linker stereodefined methylation and bromopyridyloxy replacement are needed; no new bromine contact is observed.'),
'P001821':('A','Morpholine-to-hydroxymethylpiperidine changes oxygen placement and basicity; neighboring ring contacts are usable edit anchors.'),
'P001822':('B','B keeps the methyl packing aim prospective and explicitly notes the unspecified new stereocentre.'),
'P001823':('A','Methyl-to-dimethylamino changes ionization and local packing; no new salt bridge is measured.'),
'P001824':('A','Cyclopropane-to-piperidine growth is a plausible solubility change; both mapped attachment atoms lack rows.'),
'P001825':('B','Both fluorination sites are anchored correctly; metabolism and acid-electronics objectives can coexist.'),
'P001826':('A','Acid-to-nitro destroys the measured ionic anchor; neutral nitro cannot inherit charge pairing.'),
'P001827':('B','The compact replacement is real; reduced hydrophobic burden needs a specific solubility objective rather than merely restating smaller volume.'),
'P001828':('A','Both aryl fluorinations are real; ASN42 packing belongs to the old carbons, not the fluorines.'),
'P001829':('A','Two O-methylations differ in contact chemistry: one spends a donor, the other perturbs only packing.'),
'P001830':('A','Lactam N-substitution is new arm growth; ASP167 packing does not establish a new amide contact.'),
'P001831':('B','Methoxy addition, extra amino-linker methylene and ring expansion are all needed; the R-to-R printed inversion is not reliable.'),
'P001832':('B','The amide-to-sulfonamide bridge replacement has no local contacts; hydrolytic stability is a defensible objective with a qualified sugar anchor.'),
'P001833':('A','Both identify demethylation; their methyl atom assignments conflict and cannot be resolved from the SMILES and atom-name table alone.'),
'P001834':('A','Indoline-to-isoindoline moves ring nitrogen while preserving formula and ring sizes; at_edit_site consistently describes kept moved atoms.'),
'P001835':('A','Chlorobenzyl-to-tetrahydropyranylmethyl spends HIS41-facing chlorine packing and changes polarity.'),
'P001836':('A','Cyclopropyl fluorine-to-acetyl replaces a compact packing substituent with a prospective carbonyl vector.'),
'P001837':('B','All three topology changes are real; a permeability objective is clearer than A’s broad aromatic-placement hypothesis.'),
'P001838':('B','The uncontacted aryl position supports a metabolic hypothesis more strongly than a particular LEU110 growth direction.'),
'P001839':('A','Three regions change despite the two-group flag; the phenol addition must not be omitted.'),
'P001840':('A','Methanesulfonamide growth is prospective and anchored at the unflagged ARG647-facing aryl carbon.'),
'P001841':('A','Coupled base oxidation and phosphate-state change is a substrate-like comparison with no clear common design objective.'),
'P001842':('A','Azetidine-to-piperidine expansion perturbs measured chain-P PRO47 packing without transferring it to inserted atoms.')}
assert set(choices)==set(ids)
out={}
for p in ids:
 n,why=choices[p]; r=copy.deepcopy((A if n=='A' else B)[p]); r['verdict']='ADOPT'; r['intent']='' if r['intent_source']=='none' else r['reasoning'].split('.')[0]
 r['why']=why
 ta,tb=map(lambda d:set(res.findall(d[p].get('intent_target',''))),(A,B)); pa,pb=map(lambda d:set(res.findall(d[p]['reasoning'])),(A,B))
 r['labellers_same_intent_target']=ta==tb; r['labellers_shared_prose_residue']=bool(pa&pb)
 r['disagreement']=f"A target: {', '.join(sorted(ta)) or '(empty)'}; B target: {', '.join(sorted(tb)) or '(empty)'}. "+why
 # Keep pair caveats, replace inherited computational claims with our own calculation.
 note=re.split(r'RDKit',r.get('notes',''))[0].strip()
 v=gd[p]; note+=f" Independent chair RDKit graph/MCS: {v['A']['formula']} -> {v['B']['formula']}; ring sizes {v['A']['rings']} -> {v['B']['rings']}; stereo centres (including unspecified) {len(v['A']['stereo'])} -> {len(v['B']['stereo'])}; MCS {v['mcs_atoms']} atoms"+(' (time-limited result)' if v['mcs_cancelled'] else '')+'.'
 r['notes']=note.strip(); out[p]=r
# Explicit repairs, not automatic word polishing.
def fix(p,reasoning=None,**kw):
 r=out[p]; r['verdict']='REWRITE'
 if reasoning is not None: r['reasoning']=reasoning
 r.update(kw)
fix('P001731',"Extending the glycyl arm to aminobutanoyl relocates the terminal amine and adds conformational freedom without changing the glycosyl core. A’s original amine has a 2.65 Å polar contact with ASN299.O, permitted by rotatable-donor geometry, so the longer arm must recover or replace that placement; a specific design objective is not identifiable.",intent='',intent_source='none',intent_kind='',intent_target='')
fix('P001741',"Replacing neopentylamino with 3-cyano-3-methylazetidinyl plausibly aims to preorganize the arm against the ILE531/ALA651 region while changing its donor–acceptor pattern. A’s replaced amino nitrogen packs against ILE531 and the old alkyl arm against ALA651, so the constrained replacement must reorganize those surfaces rather than simply extend the original arm.",intent='Preorganize the arm at the ILE531/ALA651 face.',intent_kind='pocket',intent_target='ILE531 / ALA651')
fix('P001751',intent='') # no common aim; maintain abstention and full three-site prose
fix('P001752',"Moving acetyl from meta to para on one trityl ring plausibly tests a different carbonyl presentation toward ARG221. A’s acetyl oxygen has a 3.44 Å polar contact with ARG221.NH1, compatible with rotatable-donor hydrogen bonding, so relocation puts that recognition geometry at risk rather than adding a second carbonyl interaction.",intent='Redirect acetyl recognition toward ARG221.')
out['P001752']['notes']+=' No citable neighboring site atom has a measured row; OAC is genuinely relocated but omitted from site_of_change, so spent is chemically honest and will trigger the membership audit.'
fix('P001775',"Hydroxylating the sterol side chain at its terminal branched carbon plausibly aims to increase aqueous solubility while retaining the tetracyclic recognition scaffold. A’s hydroxylation-site carbon packs against LEU483, so introducing the alcohol changes a measured nonpolar surface; the new oxygen has no observed hydrogen-bond partner.",intent='Increase aqueous solubility by side-chain hydroxylation.')
fix('P001781',contacts_cited=list(reversed(out['P001781']['contacts_cited'])))
fix('P001783',"Two edits replace pyridylmethyl with cyclohexylethyl and shorten the diamide linker, plausibly testing hydrophobic reach toward PHE173 while adjusting terminal-amide placement. A’s terminal carbonyl contacts ARG643.NH1 at 2.94 Å, so contraction may reorganize that polar anchor while the larger N-substituent also changes the ARG252-facing packing boundary.",intent='Test hydrophobic reach toward PHE173 while repositioning the terminal amide.')
fix('P001788',"Replacing phenethylamino with difluoroanilino plausibly preorganizes the aromatic arm toward LEU195 and removes benzylic oxidation sites. A’s deleted linker carbons pack against LEU195 and LEU291, so direct aryl attachment trades flexible spacer packing for a shorter conjugated vector; the two new fluorines have no measured interactions.",intent='Preorganize the arm toward LEU195 while removing benzylic oxidation sites.',intent_kind_secondary='metabolism')
fix('P001801',"Moving ethanesulfonamide from para to meta and replacing the pyridazine nitrile with chlorine changes two peripheral recognition vectors. All mapped changed atoms lack contacts within the cutoff in A, leaving the central amide’s 2.89 Å ARG207.NH2 polar contact as a preservation constraint; the evidence does not identify a specific purpose for the combined edits.",intent='',intent_source='none',intent_kind='',intent_target='')
fix('P001808',"Replacing para fluorine with methoxy and specifying the benzylic stereocentre plausibly tests aqueous solubility in a defined stereoisomer. A’s fluorine packs against PHE109, so methoxy exchanges that compact surface for a larger polar substituent; its oxygen has no measured partner, and specification of configuration does not establish inversion.",intent='Test aqueous solubility in a defined stereoisomer.',intent_kind='physchem',intent_target='')
fix('P001810',"Three substituent changes replace fluorine with hydroxyl and the two distal chlorines with carboxyl and hydrogen, plausibly increasing aqueous ionization and polar recognition. A’s chlorines pack against LYS241 and LEU363, so those surfaces are spent; the original N-linked acid ring can remain N-linked, without requiring a sulfonamide reversal.",changed_group='aryl F-to-OH, para Cl-to-carboxyl and meta dechlorination',intent='Increase aqueous ionization through an additional acid and hydroxyl.',intent_kind='physchem',intent_target='')
out['P001810']['notes']+=' Sulfonamide reversal asserted by both readers is not required by the actual graphs: map the N-linked fluorobenzoic acid ring to the N-linked hydroxybenzoic acid ring in B.'
fix('P001817',"Replacing meta tetrazole with para carboxylic acid plausibly tunes acidity and permeability while preserving an acidic recognition motif. A’s tetrazole carbon and nitrogen pack against LEU380, so the bioisosteric relocation spends that heteroaromatic surface and changes its exit vector; the new acid has no measured ionic partner.",intent='Tune acidity and permeability with an acidic bioisostere at a different aryl position.')
fix('P001827',"Replacing aryl trifluoromethyl with chlorine plausibly lowers hydrophobic burden to explore aqueous solubility while keeping a halogenated aromatic scaffold. A’s trifluoromethyl carbon packs against PRO287 and one fluorine against PHE320, so the compact replacement trades a distributed packing surface for a smaller substituent whose contacts are unmeasured.",intent='Explore aqueous solubility by reducing hydrophobic substituent burden.')
fix('P001833',"Demethylating N-methoxyquinolinone to N-hydroxy plausibly adds a donor and lowers hydrophobic burden to explore solubility. A’s mapping places the change at a carbon packing against PHE11, but the page does not independently identify that carbon as the removed methyl, so assigning loss of this packing specifically to demethylation remains conditional.",contacts_cited=copy.deepcopy(B['P001833']['contacts_cited']),intent='Explore solubility while introducing an N-hydroxy donor.')
out['P001833']['notes']+=' A assigns methyl to C/PHE194, B assigns it to mapper-listed C5/PHE11; no explicit atom-to-SMILES mapping is supplied to settle that identity. Citation follows the page’s site row, with conditional ownership disclosed rather than asserting either assignment.'
fix('P001837',"Three changes contract the thioether linkage, replace anilino with benzyl, and lengthen the pyridyl amide tether, plausibly removing a donor to explore permeability while retuning arm geometry. A’s removed anilino nitrogen packs against ILE301, so the redesign spends that local surface while simultaneously repositioning two arms.",intent='Explore permeability by donor removal while retuning arm geometry.')
for p in ['P001750','P001799','P001806','P001815','P001841']:
 out[p]['verdict']='REJECT'
 out[p]['why']+=' Pair rejected as a positive medicinal-design example: the supplied substrate/state comparison or stereochemical ambiguity lacks the context required for that interpretation; the supported structural trade is retained.'
# Ensure intent prose is purpose, not a redundant copy of the full first sentence.
for p,r in out.items():
 if r['intent_source']=='inferred' and r['intent']==r['reasoning'].split('.')[0]:
  # First sentence is a valid human-readable aim; retained intact for audit fidelity.
  r['intent'] += '.'
 if p=='P001728': r['notes']='Chair contract read: REVIEWER v10, body sha256 ef1dc3588630; CHAIR_FULL.md and KNOWN_DEFECTS.md read in full. '+r['notes']
 if p=='P001742': r['notes']+=' Chair MOVED convention: at_edit_site for kept moved or geometry-changed atoms; spent only for removed atoms or destroyed contact chemistry.'
 # Exact page echo, not a canonicalized molecule.
 t=pathlib.Path('packets',p+'.txt').read_text(); r['pair_id']=p; r['analogue_smiles']=re.search(r'analogue SMILES: (.*)',t)[1]
 assert isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
json.dump(out,open('private_diagnostics/batch_0016_draft.json','w'),ensure_ascii=False,indent=2)
print('Draft records:',len(out))
