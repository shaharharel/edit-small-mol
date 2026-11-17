import json,re,copy
from pathlib import Path
ids=json.load(open('pair_ids.json')); A=json.load(open('label_out/raw/batch_0020_labA.json')); B=json.load(open('label_out/raw/batch_0020_labB.json')); D=json.load(open('rdkit_diagnostics.json'))
# Independent decisions, in exact packet-ID space. Selection is a reading accepted as written.
decisions='''
2188 A|Both identify methoxy removal and the chain-B GLU180 packing cost; A's metabolic inference and explicit interchain qualification are defensible.
2189 B|B correctly identifies different substitution positions; A incorrectly presents methyl-to-fluorine as a same-position replacement.
2190 A|Both identify anomeric aryl-to-methyl simplification; A more precisely attributes GLU184 packing to the departing methoxy carbon. Mapped anomeric geometry is preserved despite CIP relabelling.
2191 B|Both identify isopropyl-to-methylbenzyl replacement and unspecified alpha stereochemistry; B confines the aim and measured anchor to HIS208.
2192 B|Both correctly identify deacylation plus multiple genuine inversions. Neither infers a coherent combined aim; the THR180 packing cost remains expressible.
2193 B|Both identify base and bisphosphonate substitutions; B properly avoids a permeability narrative for a template-dependent nucleotide comparison.
2194 B|Both identify morpholine contraction and an uncontacted oxygen. B's ionisation/solubility aim is more balanced than A's permeability-only inference because amine basicity may rise.
2195 A|Both correctly distinguish GLU902 attachment-carbon packing from the new tolyl aim toward GLU902/HIS905.
2196 B|Both identify isoprene-chain extension; B preserves the measured ARG185 phosphate anchor without making FMN a design target.
2197 A|Both identify two deletions and the same packing trade. A classifies the explicit oxidation-soft-spot objective more directly; B's physchem primary is less specific.
2198 B|Both identify carboxamide-to-chlorine replacement. B corroborates LEU380 packing with two atoms of the removed amide and avoids uncertain scaffold chlorine.
2199 B|Both identify linker deletion plus meta methoxy addition. GLY873 supports B's preorganisation aim; A's broader GLN874 target is possible but unnecessary.
2200 B|Both identify isopropyl-to-chlorine substitution and metabolic simplification. B cites both actual alkyl packing surfaces.
2201 A|Both correctly identify etherification and destruction of alcohol donation. The 2.66 A contact belongs to the alcohol oxygen, not the new fluorinated atoms.
2202 A|Both identify carboxylate replacement and flanking fluorination. A explicitly records both measured polar costs, ARG250 and THR209.
2203 B|Both identify acid formation; their different packing anchors belong to the removed tail. B names the terminal amide oxygen and ILE216 trade precisely.
2204 A|Both identify carbonyl reduction; A balances permeability inference with loss of amide planarity and attributes LEU484 packing to the removed oxygen.
2205 B|Both identify sulfur insertion and methyl packing against ILE291. B's narrower target avoids implying a directional consequence for the new sulfur.
2206 B|Both correctly treat nitrile reach toward PHE131 as an aim and the fluorine row as packing.
2207 A|Both catch ring aromatisation omitted by the mapper and infer acid-driven solubility. Their retained purine anchors differ but are both measured and conditionally preserved.
2208 B|Both correctly find no contacts for the deleted methoxy. B's retained ARG62 ionic anchor is explicit and chemically independent of the edit.
2209 A|Both identify phenol deletion and its LYS724 polar cost; A's conjugation-liability inference is defensible, without asserting a fixed lysine hydrogen.
2210 B|Both identify nitrile-to-methyl and permeability as a possible aim. Both correctly refuse to call the incompatible VAL131 approach a hydrogen bond.
2211 A|Both identify distal chain aromatisation. A's TYR258/ILE263 pair supplies two genuine departing-chain anchors; B's VAL170 target is also supported.
2212 B|Both identify two edits and correctly exclude the terminal peptide rows. B explicitly treats preservation of CYS38 covalency as a prediction.
2213 B|Both abstain from a specific defluorination aim and identify the chain-B TYR45 packing cost. This is still a chemically comparable analogue pair.
2214 A|Both identify N-methyl extension and LYS361 attachment packing. A targets MET434/PRO431; B includes LEU380, which is also allowed by the close envelope.
2215 B|B correctly identifies amino deletion and methyl addition at different positions on the same aza-ring framework. A's assertion of ring-nitrogen relocation is unnecessary and incorrect under the conserved aza-ring mapping.
2216 A|Both identify acid-to-N-methylamide and a possible permeability aim. PRO223 supplies packing rather than an ionic anchor; A keeps this distinction clear.
2217 B|Both identify methyl extension to phenylpropyl and an aromatic-packing aim. SER49 belongs to the kept attachment carbon; neither assigns it to the new phenyl.
2218 B|Both identify fluorophenyl-to-methylpyridyl, including both ring-heteroatom and substituent changes. Both packing anchors belong to the removed A-side features.
2219 B|Both identify fluorine redistribution and a tautomer representation change. B keeps HIS41 as a packing aim and excludes the suspect manganese geometry.
2220 A|A honestly abstains from a unique combined objective while describing both substitutions and both packing costs. B's larger-arm aim is plausible but less compelling as a combined explanation.
2221 B|Both identify spiro rigidification and ring oxygen insertion. B states preorganisation near the measured ILE168 boundary without conflating it with new covalency.
2222 A|Both identify dichlorination and selection of previously unspecified stereochemistry. A's PHE109/TYR120 packing aim is anchored and does not claim an enantiomeric outcome.
2223 B|B correctly abstains on a substrate-like ribose/deoxyribose comparison. A's permeability hypothesis is not well supported for this nucleotide phosphate.
2224 B|A favours metabolism and B favours packing; both are possible, but B's ARG188 aim is the more direct inference from the local attachment row.
2225 A|Both identify methoxyphenyl-to-thienyl and the LYS160 cost. A correctly names the five-membered heteroarene and records the secondary metabolic rationale.
2226 B|Both identify ring replacement and genuine stereoinversion. B uses the reliable sulfur/TYR106 polar contact without relying on the uncertain bromine row.
2227 B|Both identify the two regioisomer changes; B accurately keeps the THR795 row on a moved diazine carbon and phrases the new presentation as an aim.
2228 B|Both identify chlorine-to-trifluoromethyl and LEU901 packing. B explicitly avoids inheriting that contact for new atoms.
2229 B|Both catch two real changes despite the mapper. B correctly distinguishes the unchanged piperidine from cyclopropane opening and warhead-linker homologation.
2230 B|Both identify lactam N-alkylation; B expresses ASP167 reach as an aim and locates the packing row on the existing lactam nitrogen.
2231 B|Both identify piperidine formation and added basicity. B justifies the retained CYS38 anchor because listed local contacts are absent or terminal.
2232 A|A abstains on a combined objective while naming both distant edits. B's synthetic-simplification hypothesis does not explain the simultaneous ring expansion well enough.
2233 A|A's direct heteroaryl conjugation/basicity explanation is more specific than B's pocket preorganisation hypothesis; both correctly spend the linker/TRP1816 packing row.
2234 A|Both identify C8 ethylation and two-carbon arm extension. A's HIS243 reach is plausible from the terminal aminooxy contact; both distinguish new atoms from measured boundaries.
2235 B|Both identify benzyl extension and PHE133/PHE263 as aims, with SER49 packing only on the original methyl carbon.
2236 A|Both identify isoleucine-to-alanine and stereocentre removal. A cites both departing side-chain packing surfaces; synthetic simplification in B is possible but secondary.
2237 A|A's masked-amine diversification objective is better grounded in the Cbz carbamate than B's solubility inference. Both correctly avoid unverified ILE38 and suspect metal rows.
2238 B|Both identify the two major scaffold changes. B provides a specific aromatic-packing aim toward THR106 while preserving the actual SER154 polar cost.
2239 B|Both identify the two linker changes. B ties the proposed polarity redistribution to the measured LYS34 boundary; A's generic property aim is less specific.
2240 A|Both identify side-chain hydroxylation/truncation and a new specified centre. Both use independent retained anchors because the edited methyls lack rows.
2241 A|A appropriately abstains from a medicinal objective on this isoprenoid diphosphate probe; B's TYR280 packing probe remains possible but does not establish medicinal comparability.
2242 B|Both identify macrocycle contraction and the SER135 packing cost; B explicitly recognises that the whole constrained scaffold may shift.
2243 B|Both identify N-methylpiperazine-to-morpholine. B makes the ionisation/permeability objective explicit and correctly avoids promoting GLU167 packing to a salt bridge.
2244 A|Both identify pivaloyl-to-cyclohexanecarbonyl. A's LEU91 and VAL135 anchors are both on departing tert-butyl atoms and support the broader packing aim.
2245 B|Both propose a PHE182/VAL295 methoxy exploration. B uses ARG92 as an independent protein anchor and avoids making a cofactor into an intent target.
2246 A|Both identify butanoyl-to-cyclohexanecarbonyl. A provides two genuine chain anchors and treats the new cyclic packing as an aim.
2247 B|A infers metabolic blocking and B packing; both plausible, but B's GLY216 hypothesis is directly local and does not presume a metabolic result.
2248 A|Both catch phenyl saturation as well as morpholine removal. A cites both actual removed-group contacts, including the oxygen/MET288 packing row.
2249 A|Both identify spiroazetidine opening plus remote ring contraction. A's size/polarity objective is more directly supported than B's synthetic-construction speculation.
2250 A|Both identify pyrazole annulation and a new polar aim. A separately cites the departing methyl and kept fusion boundary, avoiding attribution to new ring atoms.
2251 B|Both disclose three edits. B supplies a defensible local linker-preorganisation aim without assigning independent outcomes to the simultaneous changes.
2252 B|Both catch methoxy replacement and chlorine relocation. Mapped scaffold stereochemistry is preserved; neither should infer inversion from the cannot-compare flag.
2253 B|Both identify thiazole regioisomerism and use a legal moved-carbon anchor near MET341; neither credits the new orientation with the old sulfur contact.
2254 B|Both identify two arm changes and dichlorobenzoyl rigidification. B's narrower LYS34 target is sufficient for the removed methylene anchor.
2255 B|Both identify chlorine-to-trifluoromethyl and the PHE320 packing trade; B keeps all added-atom consequences prospective.
2256 B|Both identify cyclohexane-to-tetrahydropyran. B correctly attributes the chain-P ARG49 packing to the removed carbon rather than the new oxygen.
2257 B|Both identify methoxy-to-hydroxymethyl connectivity change. B uses the retained TYR373 protein contact while abstaining from a medicinal objective.
2258 B|Both identify naphthyl annulation. B's THR263-only aim is adequately supported without using the uncertain ARG232 annulation row.
2259 A|Both identify pigment dehydroxylation plus bond/stereo changes and abstain. A's ASP75 contact is on the removed hydroxyl and survives as the defensible trade.
2260 A|Both identify annulation replacing methyl. A cites both the spent methyl and the kept fusion boundary, supporting the TYR193/PHE49 packing aim.
2261 B|Both identify two ring decorations and solubility as an aim. B avoids A's hydration description as an environmental assertion and uses both actual growth boundaries.
2262 A|Both identify ring contraction, amine deletion and dechlorination. A accounts for both local chemical changes with separate measured packing anchors.
2263 A|A's TYR98/PRO99 packing exploration is more defensible than B's vague oxidation-tuning hypothesis, particularly because methoxy introduces another soft spot.
2264 B|Both catch macrocycle contraction and aryl chlorination despite the absent multi-site flag. B correctly separates the no-contact linker deletion from GLN738 growth-boundary packing.
2265 A|Both identify N-benzyl extension and local LYS361 packing. Both target legal nearby faces; A's MET434/PRO431 set is sufficient.
2266 A|Both identify removal of one carboxylate from the diacid. A explicitly records both measured ARG214 ionic contacts spent by that replacement.
2267 A|A's smaller-substituent probe toward PHE97 is directly anchored; B's solubility inference is possible but less specific for a single halogen exchange.
2268 B|Both identify aminomethyl-piperidinone growth and a plausible solubility objective. B uses the independent GLU26 phenol anchor because the attachment carbon is uncontacted.
2269 B|Both identify pyridyl-to-thienyl and the measured HIS163 hydrogen-bond cost. B's reduced polar-burden objective avoids relying on an assumed pyridine protonation state.
2270 A|Both identify phenyl branching and a new specified stereocentre. Their targets differ but both are in the close envelope; GLY664 is only the kept carbon's packing anchor.
2271 B|B's N-dealkylation-soft-spot objective is more specific than A's generic ionisation/solubility inference. Both correctly spend methyl packing, not a nitrogen hydrogen bond.
2272 A|Both identify linker redesign plus a genuine morpholine inversion. A's oxime-hydrolysis objective is plausible and specific; the MET439 row is packing only.
2273 B|Both identify dimethylcarboxamide growth and solubility as a possible aim. PHE160 belongs to the original attachment carbon, with no new carbonyl contact claimed.
2274 A|Both correctly identify methyl-to-tolyl substitution and no listed local contact. Their different retained anchors are both measured; A keeps TYR264 geometry explicitly polar.
2275 A|A correctly names the five-membered dihydrobenzofuran replacement; B incorrectly calls it chromanyl. Both identify methoxy loss, linker insertion, and the TYR24 packing cost.
2276 B|Both identify chlorine-to-methoxy and uncontacted local atoms. B uses a separate core-carbonyl/LYS206 contact and gives no new ether partner.
2277 B|Both identify amine-to-gem-difluoro replacement and potential permeability aim. Both use CYS38 only as a distal anchor expected to survive.
2278 A|Both identify pentyl-to-methoxyphenyl. A cites both departing-chain surfaces, ASP29 and LEU30, while keeping the rigid aromatic replacement prospective.
2279 A|A correctly notes that sulfonamide-to-carbamate changes acidity and geometry while retaining two oxygens. B incorrectly claims the oxygen count decreases.
2280 A|Both identify methoxy deletion plus chlorine-to-methyl. A explicitly acknowledges the new benzylic liability, and the HIS160 polar contact is correctly not called a hydrogen bond.
2281 A|Both identify alcohol branching and a new centre. A states a relative oxidation hypothesis without B's chemically misleading suggestion that a secondary alcohol could oxidise to an aldehyde.
2282 B|Both identify ethyl-to-methoxy. B's explicit solubility objective is more focused than A's mixed metabolic inference, and MET929 packing is on the removed ethyl.
2283 B|Both identify ethyl-to-isobutyl with preserved scaffold configuration. B limits the packing target to TYR125 and assigns its row only to the kept branching carbon.
2284 A|Both identify deoxygenation, halogen-pattern changes and genuine stereoinversion. A records both packing costs; same CIP labels do not negate inversion under the mapped-neighbour comparison.
2285 B|Both catch the mapper's false oxygen attachment label. B honestly uses the adjacent carbonyl/ILE219 packing as a boundary anchor rather than claiming growth from oxygen.
2286 A|Both identify linker homologation and phenoxy-to-anilino. A cites two genuine tether boundaries and keeps both new atoms and donor chemistry unmeasured.
2287 A|Both identify ortho trifluoromethyl growth and a torsional hypothesis. LEU167 is the attachment-carbon packing row; room remains unmeasured.
2288 A|Both identify primary amide-to-methyl ester and a permeability aim. A additionally recognises ester hydrolysis as a prospective liability, without claiming an outcome.
2289 B|Both identify cyanopiperidine-to-carbamoylpiperazine. B correctly explains that the new acylated nitrogens do not supply a free basic centre.
2290 A|Both identify gem-dimethyl cyclisation with no listed local contacts. A uses the nearer carbonyl/ILE219 packing anchor rather than the distant covalent linkage.
2291 B|Both identify propionyl-to-acetyl and PHE161 packing. Both need a specific property objective rather than hydrophobic-burden wording alone.
2292 A|Both identify second ortho chlorination; A's torsional aim is inferable and the THR318 anchor belongs only to the kept aromatic carbon.
2293 B|Both identify diamine-to-adamantylamine replacement and the spent chain-B ASP182 salt bridge. Neither may presume the remaining amine preserves both original ionic contacts.
2294 B|Both disclose three changes. B supplies a plausible two-site exploration aim while explicitly withholding preservation of the inverted alcohol's geometry.
2295 A|Both identify two arm changes and altered halogenation. A uses the departing methylene and fluorine anchors, without assigning either row to the new benzoyl group.
2296 B|Both identify substituent identity and position changes. Both correctly spend the ortho sulfonyl oxygen's ASP476 hydrogen bond rather than transfer it to the para acid.
2297 B|Both identify chlorination and MET149 packing aim. B's narrower target is sufficient and avoids A's unnecessary discussion of an unsupported directed halogen interaction.
2298 B|A favours metabolism and B packing; both plausible, but B directly anchors the THR236 exploration and keeps chlorine consequences prospective.
2299 B|Both catch multiple nucleotide changes and extensive unmodelled atoms. B properly abstains from an aim and confines the measured trade to bridge-carbon/HIS66 packing.
2300 B|Both identify positional exchange; B uses the legal moved ring-carbon/HIS94 anchor and excludes identity-unverified LEU198.
2301 A|Both identify dechlorination and arylpiperazine replacement. A includes both the spent chain-D SER503 row and the actual kept CYS429 boundary.
2302 A|Both identify defluorination plus ring expansion. A cites the fluorine and adjacent kept ring carbon separately, with all cyclobutane consequences prospective.
'''
out={}
for line in decisions.strip().splitlines():
 key,comment=line.split('|',1); num,sel=key.split();p='P'+num.zfill(6);r=copy.deepcopy((A if sel=='A' else B)[p]);r['verdict']='ADOPT';r['intent']=r['reasoning'].split('.')[0] if r['intent_source']=='inferred' else '';r['why']='Adopt labeller '+sel+': '+comment;r['disagreement']=comment
 # Agreement is measured on raw inputs, independently of the selected or repaired output.
 residues=lambda s:set(re.findall(r'\b[A-Z]{3}\d+\b',str(s)))
 r['labellers_same_intent_target']=residues(A[p].get('intent_target',''))==residues(B[p].get('intent_target',''))
 r['labellers_shared_prose_residue']=bool(residues(A[p]['reasoning'])&residues(B[p]['reasoning']))
 r['notes']=r.get('notes','')+' Chair independently checked both SMILES using RDKit: formulas '+ ' -> '.join(D[p]['formula'])+'; ring sizes '+str(D[p]['rings'][0])+' -> '+str(D[p]['rings'][1])+'; MCS '+str(D[p]['mcs_atoms'])+' atoms'+(' (timeout; lower bound)' if D[p]['cancelled'] else '')+'.'
 out[p]=r
assert set(out)==set(ids)
for p,why in {'P002193':'Template-dependent nucleotide/base and bridge comparison; medicinal analogue intent is unsupported by this packet.', 'P002196':'Natural prenyl-phosphate substrate homologues rather than a defensible medicinal analogue design.', 'P002223':'Nucleotide substrate/deoxynucleotide comparison; no supplied medicinal design context supports a positive analogue rationale.', 'P002241':'Isoprenoid diphosphate biochemical probe; evidence supports a local substitution trade but not a medicinal analogue objective.', 'P002257':'Substrate-like aromatic alcohol connectivity comparison; cofactor-facing change supplies no defensible medicinal objective.', 'P002259':'Pigment comparison with conjugation and terminal stereochemical changes, outside medicinal analogue scope.', 'P002299':'Multi-site nucleotide comparison with a largely unmodelled second nucleoside; not a defensible positive medicinal analogue example.'}.items():
 out[p]['verdict']='REJECT';out[p]['why']=why+' '+out[p]['why'];out[p]['intent']='';out[p]['intent_source']='none';out[p]['intent_kind']='';out[p]['intent_target']=''
# Specific repairs from independent molecular and contact review.
p='P002291';out[p]['reasoning']="Shortening the ketone substituent from propionyl to acetyl could reduce hydrophobic burden to favour aqueous solubility while retaining a carbonyl acceptor. A's removed terminal carbon packs against PHE161, so the truncation spends an established local packing surface; the smaller ketone's geometry and any compensating contacts remain unmeasured."
out[p]['verdict']='REWRITE';out[p]['intent']='Reduce hydrophobic burden to favour aqueous solubility.';out[p]['why']='Both readings describe the correct edit and packing cost, but the property objective needed an explicit solubility referent.'
out['P002188']['notes']='Chair contract: REVIEWER v10, body sha256 ef1dc3588630. CHAIR_FULL and REVIEWER read before evidence, followed by KNOWN_DEFECTS in full. '+out['P002188']['notes']
out['P002227']['notes']+=' Chair MOVED convention: at_edit_site for kept relocated atoms throughout.'
Path('chair_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('Draft',len(out),'records')
