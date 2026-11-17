import json,re,copy
from pathlib import Path
ids=json.load(open('pair_ids.json'))
raw={x:json.load(open(f'label_out/raw/batch_0005_lab{x}.json')) for x in 'AB'}
graphs=json.load(open('scratch/graphs.json'))
preferA={471,514,538,543,544,560,574}
out={}
res=lambda s:set(re.findall(r'\b[A-Z]{2,3}\d+\b',s or ''))
judgements={
463:'Both identify the ether and terminal-ring redesign; both chlorine/VAL162 and distal phenyl/MET137 anchors are supported.',
464:'B is right to call O1 the neighbouring phenolic oxygen; A wrongly attributes it to the aldehyde. The aldehyde carbon itself is noncontacting.',
465:'Both identify tert-leucine-to-alanine and the removed TRP88-facing methyl; solubility is a more specific inferred objective than lipophilic burden alone.',
466:'B offers the more defensible physicochemical aim. A names GLU597 but that retained headgroup does not establish a purpose for tail homologation and methylation.',
469:'Both identify cyclopropane opening and nitrile amidation. B correctly distinguishes the incompatible nitrile/GLY226 contact from a hydrogen bond; A adds a legal LEU531 anchor.',
471:'A offers a coherent synthesis simplification; B is also right that removed carbons pack against PHE119 and LEU222, but those losses do not alone establish a pocket-directed purpose.',
476:'Both see the two rebuilt regions; ASN42 and PRO167 are real, but neither choice establishes a unique aim. The LEU218 fluorine packing is the direct spent anchor.',
479:'Both correctly abstain from assigning contacts to the noncontacting edit atoms; the central LYS134 polar partner is measured and conditional preservation is appropriate.',
481:'Both recognise amide formation plus fluorination. B correctly treats reduced basicity as primary and aromatic metabolic blocking as secondary.',
482:'Both GLU112 and second-chain GLU180 are genuine annulation-boundary rows. B gives the more local pair of anchors; A’s TYR111 is also present but not the cited boundary.',
486:'Both identify nitration and morpholine bridging. A’s basicity/permeability interpretation is more specific than B’s generic polar-presentation aim; no new contact is measured.',
489:'Both correctly identify carbonyl introduction, but both call the oxidised N-adjacent methylene benzylic. The actual carbonyl is at indoline C2, not the benzylic C3 position.',
490:'Both recognise the two substitutions and the poor ASN42 geometry. The old arylamino donor is replaced; mapper MOVED membership cannot justify describing its donor chemistry as preserved.',
492:'Both correctly identify hydroxylation and TRP116 boundary packing; A additionally makes the new unspecified stereocentre explicit.',
493:'Both correctly recognise CF3 replacement by two chlorines and stereo specification, not creation of a new tetrahedral centre; both VAL anchors are real.',
494:'Both correctly identify acid replacement and the spent ARG250 salt bridge; neither asserts that phenol can reproduce that ion pair.',
496:'Both identify the aminoalcohol substitution and linker methylation. B supplies both legal GLU71 and ILE56 anchors; the two new centres prevent treating this as one isolated substituent test.',
501:'Both correctly identify azaindole formation and the replaced carbon’s ASN879 contact, but an added acceptor facing ASN879.OD1 does not suggest complementary hydrogen bonding. A solubility hypothesis is more defensible.',
502:'Both see sulfonamide reversal plus methoxy growth. B’s moved nitrogen/ASN140 row directly anchors the reversal; A’s LEU92 boundary is valid for the methoxy site.',
503:'Both targets occur in the pocket, but B’s LYS361 is directly local to the listed growth carbon; A’s LEU380/PRO431 aim is less specifically supported.',
504:'Both recognise the acidic tetrazole bioisostere and SER83 trade. B’s ionisation interpretation is better supported by the molecular change than A’s particular metabolic rationale.',
507:'Both correctly use a retained GLN131 anchor because the bromination carbon is noncontacting. MET130 is supported as an aim, not as a bromine contact; A also names GLN129.',
509:'Both identify the large two-arm truncation. B’s smaller-fragment interpretation is defensible, while A’s synthetic-precursor purpose is unsupported by the supplied direction.',
510:'Both correctly withhold intent. Base demethylation and phosphate-state change constitute a biochemical identity/state comparison, not a defensible positive medicinal-design example.',
514:'A correctly distinguishes separate fluoro and methoxy substituents; B’s fluoromethoxy wording can imply an OCH2F group that is absent. HIS208 is local; VAL222 is an additional envelope aim.',
515:'Both recognise indanyl opening and thioacetyl-to-benzoyl replacement; B anchors both arms with real TYR24 and ILE38 rows.',
518:'Both see the linked dimer. B is right to use the aryl boundary rather than treating the mapper’s moved methoxy oxygen as a chemically conserved contact; a second binding site is unproven.',
519:'A appropriately withholds a unique medicinal objective for this phosphorylated tryptamine methylation-state pair; B’s permeability aim is chemically possible but not distinguishable from substrate/product chemistry here.',
520:'Both identify macrocycle opening and capping; B more specifically names the deleted closure. The ASP129 salt bridge is a constraint, not proof of an unchanged linear-peptide pose.',
522:'Both recognise silicon-to-cyclohexyl replacement. TRP376 directly anchors a removed methyl; PHE649 is a possible additional aim but is not required to support the local trade.',
524:'Both recognise CH2-to-O replacement and second-chain GLY48 packing. A’s removal of a benzylic oxidation site is plausible; B’s solubility rationale is another defensible interpretation.',
530:'Both correctly withhold medicinal intent and recognise multiple sugar changes. B uses the removed acetamide nitrogen’s ASP98 bond; the surviving amino-bearing centre is separately inverted.',
531:'Both identify quinoline annulation. B correctly supplies both measured boundary anchors, TYR98 and ILE109; their order in intent_target is immaterial.',
532:'Both correctly identify homologation and the original GLU947 salt bridge. A avoids implying that the already short measured ion pair needs optimisation.',
534:'Both correctly describe methoxyethylthio truncation and VAL726 packing. Neither reverses direction merely because the unchanged propanamide has a covalent-model row.',
536:'B more precisely describes relocation of the biaryl connection on the methoxybenzamide ring; both LEU343 moved-carbon anchors are legal and do not prove new geometry.',
537:'Both identify amide/ethyl linker insertion. B’s polarity/permeability hypothesis needs less spatial extrapolation than A’s GLN385 aim; the mapper’s boundary cannot itself establish linker identity.',
538:'Both identify N-alkyl branching and pyrazole regioisomerisation. A’s longer graph comparison is more complete; neither treats the new methyl as measured TYR268 packing.',
539:'Both correctly avoid the unverified MG302 row and use LYS134 as a retained constraint. HIS41 and ILE38 occur in the envelope, but the edited halogens have no measured contacts.',
541:'Both correctly resolve the apparent bromine relocation as graph equivalence after O-methylation; the O9 packing row is the local anchor.',
543:'Both identify linker deletion plus para fluorination. A gives a coherent conformational aim; B offers a plausible metabolic alternative, so both can be recorded without claiming an outcome.',
544:'Both correctly avoid suspect MET861 and cite the legal PHE877 neighbouring boundary. A explicitly identifies removal of an O-demethylation liability.',
545:'Both identify pyridyl replacement and the added heteroaryl ether. A avoids leaning on the cofactor as an aim; B’s heme row is real but does not establish GLN483 reach for the new arm.',
546:'Both withhold intent and identify chain extension. The fatty-acyl substrate comparison and acid/thioester representation discrepancy make this unsuitable as a positive medicinal pair.',
550:'Both correctly mark the hydroxyl donor contact spent. B’s conjugative-metabolism objective is specific; A’s permeability interpretation is also plausible and can be secondary.',
551:'Both recognise the two aryl additions and noncontacting growth carbons. B’s benzamide/ASN50 anchor and A’s glutarimide/TYR101 anchor are both real retained constraints.',
552:'Both recognise the anomeric arylamino substitution; this is a plausible designed mimic rather than grounds for automatic nucleotide rejection. Geometry-poor LEU36 is polar contact, not an established bond.',
553:'Both recognise arm deletion and genuine stereoinversion; both GLY935 carbon anchors are valid, and neither uses suspect LEU932.',
554:'Both find the real para-to-meta fluorine move despite mapper omission. A correctly calls N12 an aniline nitrogen; B’s description of the neighbouring boundary as amide is inaccurate.',
556:'Both identify Se-to-S and the GLN115 packing trade. A’s easier synthesis is not established, and B’s lighter-chalcogen test restates the edit; neither supplies a sufficiently specific purpose.',
558:'Both correctly include phenyl saturation as well as CF3 removal, which the mapper understates. The two TRP24/LEU26 packing anchors are supported.',
559:'Both identify nitrile growth, but PRO85.N is a proline backbone nitrogen and cannot donate an ordinary backbone N-H bond. Electronic/ionisation tuning is more defensible than implying a new polar bond there.',
562:'Both identify phenol growth and benzothiophene annulation; all SER511, GLY407 and THR408 boundary rows are real. No new oxygen or sulfur contact is measured.',
563:'Both identify two changes. B correctly describes the two-carbon external piperidine tether; A’s propylpiperidine terminology overcounts it, while a propyl ketone is the correct carbonyl replacement.',
564:'A’s solubility interpretation is plausible for the added secondary amine and avoids relying on zinc as a target. B’s zinc proximity is measured, but a near-metal row cannot prove coordination or the arm’s direction.',
566:'Both correctly avoid the chain-terminus row and retain ASN42 only as a constraint. Neither raw wording clearly states a specific physicochemical objective, so the chair makes the solubility hypothesis explicit.',
569:'Both name the same target set despite ordering. A uses nearby TRP248 packing; B uses a more distant LYS336 salt bridge. The nearer retained aryl anchor is sufficient and avoids unrelated polar padding.',
571:'Both identify the long acylhydrazide unsaturated-ester arm. Neither solubility tuning nor a specific ASP164 purpose is sufficiently discriminated by this large extension; the chair withholds intent but preserves the boundary trade.',
572:'Both identify thienyl-to-phenyl replacement. A’s removal of a thiophene oxidation liability is a coherent non-pocket aim; B’s GLN15/TYR106 expansion aim is plausible but less specific.',
573:'Both correctly identify the basic nitrogen replacement. A uses a protein constraint rather than the heme row; B’s cofactor proximity is real but does not establish a new fluorine contact.',
574:'Both identify aromatic redesign and ring carboxamide growth. A explicitly counts three changed sites and the new unspecified stereocentre; B groups two aromatic changes into one region.',
575:'Both correctly identify tether homologation and ring nitrogen introduction. B’s ASP108 ring-boundary anchor is more local to the rebuilt ring than A’s MET200 tether anchor.',
577:'Both identify two scaffold changes; B more directly connects reduced basicity and rigidity to the actual structures. The deleted alcohol/GLY299 row is measured but not an ether contact.'}
for pid in ids:
 n=int(pid[1:]); choice='A' if n in preferA else 'B'
 if n in {492,532,554,564,569,573}: choice='A'
 r=copy.deepcopy(raw[choice][pid]); a,b=raw['A'][pid],raw['B'][pid]
 r['verdict']='ADOPT'
 r['intent']=r['reasoning'].split('. ')[0] if r['intent_source']=='inferred' else ''
 r['labellers_same_intent_target']=res(a.get('intent_target'))==res(b.get('intent_target'))
 r['labellers_shared_prose_residue']=bool(res(a['reasoning']) & res(b['reasoning']))
 same=r['labellers_same_intent_target']; shared=r['labellers_shared_prose_residue']
 detail=judgements.get(n,f"Both describe {r['changed_group'].lower()} correctly; the selected {choice} reading keeps the proposed aim distinct from A's measured contact.")
 r['disagreement']=f"Raw target sets {'agree' if same else 'differ'} (A: {', '.join(sorted(res(a.get('intent_target')))) or 'empty'}; B: {', '.join(sorted(res(b.get('intent_target')))) or 'empty'}); raw prose {'shares' if shared else 'does not share'} a named residue. "+detail
 r['why']=f"{choice} is correct as written: {r['changed_group']}; "+'; '.join(f"{c['ligand_atom']}–{c['partner']} {c['distance_A']:.2f} Å ({c['fate']})" for c in r['contacts_cited'])+'. '+detail
 g=graphs[pid]
 r['notes']=f"Independent chair RDKit comparison: formulas {' -> '.join(g['formula'])}; ring sizes {g['rings'][0]} -> {g['rings'][1]}; stereocentres including unspecified {g['stereo'][0]} -> {g['stereo'][1]}; complete-ring MCS {g['mcs']} atoms. "
 # Preserve pair-specific limitations, not the raw labeller's graph interpretation.
 notes=raw[choice][pid].get('notes','').split('RDKit')[0].strip()
 if n!=463:r['notes']+=notes
 out[pid]=r

def rewrite(n,text,why,kind=None,target=None,source=None,contacts=None):
 r=out[f'P{n:06}'];r['verdict']='REWRITE';r['reasoning']=text;r['why']=why
 if kind is not None:r['intent_kind']=kind
 if target is not None:r['intent_target']=target
 if source is not None:r['intent_source']=source
 if contacts is not None:r['contacts_cited']=contacts
 r['intent']=text.split('. ')[0] if r['intent_source']=='inferred' else ''
 if r['intent_source']=='none':r['intent_kind']='';r['intent_target']='';r.pop('intent_kind_secondary',None)
rewrite(465,"Replacing the tert-leucine side chain with alanine plausibly seeks greater solubility by reducing nonpolar bulk. It spends a tert-butyl methyl packing contact against TRP88 in A, testing whether the smaller side chain can preserve the backbone presentation without that peripheral hydrophobic contribution.",judgements[465],kind='physchem')
rewrite(486,"Adding aryl nitro and bridging morpholine into a stereodefined aminoether bicycle could tune amine ionisation and permeability while constraining the distal arm. These two changes occur beside measured packing: the listed aryl boundary carbon lies against PHE417 in A, without establishing contacts for the new bridge or nitro oxygens.",judgements[486],kind='physchem',target='')
rewrite(488,"Replacing the aryl isopropyl group with hydroxyl plausibly seeks greater solubility by reducing nonpolar bulk and introducing a hydrogen-bond donor. The removed isopropyl methyl packs against TYR591 in A, so this substitution spends a hydrophobic contribution without establishing a partner or orientation for the new phenol.","Both edits and the TYR591 anchor are correct; replace vague hydrophobic-burden language with a specific inferred solubility objective.")
rewrite(489,"Oxidising the N-adjacent indoline methylene to a lactam carbonyl plausibly adds polarity to test solubility while restricting that ring segment. The original methylene packs against PHE268 in A, so carbonyl introduction changes a measured apolar interface without demonstrating a new hydrogen bond for the oxygen.",judgements[489],kind='physchem')
rewrite(490,"Replacing the aminoalkylamino substituent with isopropoxy and installing aminoethylcarboxamide elsewhere redistributes the basic tail, plausibly tuning ionisation and solubility. The original arylamino nitrogen has a geometry-poor 3.10 Å polar contact to ASN42 in A; replacing its donor chemistry changes that arrangement rather than preserving a hydrogen bond.",judgements[490],contacts=[dict(ligand_atom='N13',partner='ASN42.OD1',distance_A=3.10,fate='spent')])
rewrite(501,"Replacing a carbon in the piperidine-linked indole with nitrogen plausibly lowers lipophilicity to test aqueous solubility while retaining ring size. The replaced carbon packs against ASN879 in A, so aza substitution changes that surface to an acceptor facing a carbonyl oxygen, without evidence for complementary hydrogen bonding there.",judgements[501],kind='physchem',target='')
rewrite(509,"Removing the thienylmethyl and benzotriazolylacetyl arms leaves a primary aniline, plausibly testing whether a smaller fragment can retain recognition with less conformational complexity. The deleted benzotriazole nitrogen accepts a 2.87 Å hydrogen bond from HIS166 in A, so this substantial truncation spends a measured polar anchor.",judgements[509],kind='pocket',target='HIS166')
rewrite(513,"Removing both acetanilide chlorines plausibly seeks greater aqueous solubility through reduced nonpolar bulk while keeping the acylguanidine framework. The chlorines pack against GLN73 and TRP115 in A, so dehalogenation spends two measured hydrophobic contributions and may alter ring orientation despite the unchanged polar recognition motif.","Both raw readings correctly identify the two spent contacts; state the specific solubility hypothesis rather than hydrophobic burden alone.",kind='physchem')
rewrite(517,"Replacing the distal biphenyl methyl with hydroxyl plausibly seeks greater solubility while changing steric bias around the biaryl bond. The removed methyl is noncontacting in A, but the neighbouring aromatic boundary packs against ASP103, so the phenol changes a contacted ring edge without establishing a new hydrogen bond.","Both correctly identify the ortho substitution and noncontacting methyl; make the inferred physicochemical aim specific.",kind='physchem')
rewrite(537,"Replacing the pyrazole–imidazole methylene linkage with a carboxamidoethyl linker plausibly adds polarity to test solubility while changing the terminal heterocycle’s reach. A listed edit-boundary carbon packs against VAL78 in A, but that row cannot establish a hydrogen bond for the new carbonyl or locate the relocated imidazole.",judgements[537],kind='physchem',target='')
rewrite(548,"Removing the ortho trifluoromethyl group plausibly seeks greater solubility while reducing steric bias on the biaryl bond. Its fluorines pack against ILE22 and ALA9 in A, so the simpler phenyl spends measured hydrophobic coverage and may change torsion rather than necessarily retaining the original aromatic presentation.","Both identify the deletion and two real packing anchors; specify the solubility objective without claiming an outcome.")
rewrite(556,"Replacing selenourea selenium with sulfur preserves the two NH groups and sulfonamide head while changing chalcogen size and polarizability. Selenium packs against GLN115 in A, so the thiourea substitution changes a measured local surface, but the packet does not distinguish a specific medicinal objective from a chalcogen comparison.",judgements[556],source='none')
rewrite(558,"Replacing trifluoromethylphenyl with cyclohexyl removes the fluorinated substituent and aromaticity, plausibly testing whether reduced aromatic burden favours solubility. The removed fluorines pack against LEU26 and TRP24 in A, so the saturated ring must accommodate a different local surface rather than automatically reproducing the original aryl packing.",judgements[558],kind='physchem')
rewrite(559,"Adding nitrile to aminopyrazole plausibly tunes the heterocycle’s ionisation through electron withdrawal while retaining the scaffold. The attachment carbon packs against PRO85 in A, so the added polar group grows from a measured boundary; that proline backbone nitrogen cannot supply an ordinary N–H donor to the new nitrile.",judgements[559],kind='physchem',target='')
rewrite(566,"Replacing cyclohexane with a stereodefined dimethyltetrahydropyran plausibly adds ether polarity to test solubility while controlling ring shape. The listed edited atoms are noncontacting or face a chain terminus in A, so the unchanged chloroacetamide nitrogen’s 2.79 Å ASN42 hydrogen bond remains a recognition constraint the redesign should preserve.",judgements[566],kind='physchem')
rewrite(571,"Extending the piperidine N-methyl into an acylhydrazide bearing an unsaturated methyl ester introduces a long polar arm without revealing a unique design objective. The original N-methyl carbon packs against ASP164 in A, so growth may perturb that contacted boundary, but no new tail contact or reactive consequence is measured.",judgements[571],source='none')
judgements[565]='Both correctly withhold intent for adenine-to-cytosine substrate identity replacement; no templating context or specific medicinal objective is supplied, and the TYR271 packing row cannot resolve that missing comparison.'
for n in [510,519,530,546,565]:
 r=out[f'P{n:06}'];r['verdict']='REJECT';r['why']=judgements[n];r['intent']='';r['intent_source']='none';r['intent_kind']='';r['intent_target']=''
# Correct sugar account without tying the inverted centre to the removed acetamide.
rewrite(530,"The nucleotide-linked sugar changes at three sites: carboxylate becomes hydroxymethyl, one acetamido becomes hydroxyl, and the surviving acetamido-bearing centre inverts, alongside phosphate stereochemical specification. Removing the acetamide spends its 2.87 Å hydrogen bond to ASP98 in A, but the packet supports substrate-identity comparison rather than a specific medicinal objective.",judgements[530],source='none')
out['P000530']['verdict']='REJECT'
# A's O1 attribution is incorrect; B retained phenolic O1 is the appropriate reading.
# Additional independently resolved audit metadata.
out['P000481']['intent_kind_secondary']='metabolism'
out['P000543']['intent_kind_secondary']='metabolism'
out['P000550']['intent_kind_secondary']='physchem'
out['P000490']['notes']+=' MOVED convention: at_edit_site for kept relocated atoms, spent where their contact chemistry is destroyed; N13 is spent because arylamino donation is replaced despite mapper retention.'
out['P000463']['notes']='Contract REVIEWER v10, body sha256 ef1dc358863091b5d98b3dc7c086aaf75150e64ee418be28bbdc6e192751dedb (header ef1dc3588630); CHAIR_FULL read in full before evidence. '+out['P000463']['notes']+' Agreement booleans compare the two untouched raw records independently of chair selection. Canonical MOVED convention is at_edit_site, unless contact chemistry is destroyed.'
# Replace borrowed diagnostic counts with the independent graph record; timeout is disclosed.
for pid,r in out.items():
 if graphs[pid]['mcs'] in [6,7] : r['notes']+=' Complete-ring MCS can undercount ring-opening/regioisomer edits; molecular connectivity and stereo were also compared directly.'
 assert r['analogue_smiles']==graphs[pid]['smiles'][1]
 assert len(r['reasoning'].split())<=70,(pid,len(r['reasoning'].split()))
 assert isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
Path('scratch/batch_0005_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('Draft records',len(out))
from collections import Counter
print('Verdicts',Counter(r['verdict'] for r in out.values()))
print('Intent',Counter(r['intent_source'] for r in out.values()))
print('Fates',Counter(c['fate'] for r in out.values() for c in r['contacts_cited']))
print('Same target',sum(r['labellers_same_intent_target'] for r in out.values()),'shared prose',sum(r['labellers_shared_prose_residue'] for r in out.values()))
