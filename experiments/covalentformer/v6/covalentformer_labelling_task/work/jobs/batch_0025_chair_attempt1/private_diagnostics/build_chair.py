import json,re,copy,hashlib
from pathlib import Path
ids=json.load(open('pair_ids.json'))
A=json.load(open('label_out/raw/batch_0025_labA.json'));B=json.load(open('label_out/raw/batch_0025_labB.json'));G=json.load(open('private_diagnostics/graphs.json'))
useA={2763,2764,2770,2771,2772,2777,2779,2783,2784,2786,2793,2795,2801,2805,2809,2814,2819,2821,2826,2830,2834,2836,2850,2851,2854,2856,2860,2865,2866,2868,2869,2870,2874,2876}
reject={2777:'The methylthio nucleoside/diaminoacid adenosyl comparison is cofactor-like; the measured sulfur-side packing survives as information, but the packet supplies no defensible medicinal analogue objective.',2788:'B has a wholesale generated-looking ring reconstruction: 3 rings become 5, including multiple large rings and N=N linkages. This is not a defensible medicinal analogue design.',2795:'There is no measured A-side contact for any atom; only an uncorroborated distant cross-chain envelope remains. No honest structured contact citation can be supplied.',2808:'A sparse carbohydrate-phosphate comparison with no measured recognition of the edited sugar and no defensible medicinal objective; only the unchanged phosphate is anchored.',2818:'This is a dinucleotide base swap with extensive unmodelled nucleoside atoms and additional stereochemical specification; the evidence cannot support a full medicinal recognition trade.',2827:'Simultaneous nucleotide-base replacement and phosphate-bridge halogen exchange are not interpretable as a medicinal design from the supplied protein-only geometry; base-selection context is absent.',2840:'The ethyltriazole arm carries a measured covalent bond unexplained by its written saturated chemistry. Its wholesale replacement by fluorine leaves no reliable medicinal aim; the measured linkage is nevertheless recorded.',2862:'B introduces a generated-looking conjugated macrocyclic N=N topology and loses the central aromatic ring. Parsing succeeds but does not make this a credible medicinal analogue.'}
judgements='''2763|Both correctly identify methyl relocation and TYR1060 packing; A supplies a concise complete reading, and neither claims B geometry.
2764|Both correctly infer a solubility aim and the MET225 cost; A additionally uses the genuine untouched benzylamine/VAL162 anchor as a prediction.
2765|A assigns O4's LYS34 contact to the removed ether without sufficient atom-ownership support; B's deleted-methylene anchor is defensible. The ALA20 versus LYS34 aims are alternatives, with the local LYS34 reading better anchored.
2766|Both identify linker opening and O-to-NH exchange; B avoids suggesting that conserving warhead identity alone preserves its spatial linkage.
2767|Both describe both heteroaromatic changes and the solubility hypothesis; B's regional packing language avoids overassigning individual benzyl versus fused-ring contacts.
2768|Both identify linker shortening plus stereodefined ring methylation; A cites both removed linker carbons, while B's single citation is sufficient. Neither establishes equivalent warhead placement.
2769|Both correctly describe ortho-to-meta methoxy relocation and PHE306 packing; their differences are stylistic rather than chemical.
2770|Both correctly include homologation and the changed amino-acid configuration; A's qualified carboxylate-geometry discussion is supported, without claiming B salt bridges.
2771|Both recognise the lactam replacement and uncontacted edited atoms; A states the solubility hypothesis without B's unnecessary claim about reduced ether-like flexibility.
2772|Both recognise acid amidation and the redesigned chlorinated acyl arm; A explicitly accounts for three chemical changes and cites both relevant deleted groups.
2773|Both correctly identify methyl-to-benzyl carbamate growth; TYR191 is the measured attachment-point anchor, with PHE133 only an inferred extension aim.
2774|Both correctly identify benzofuran annulation and the PRO38/ALA33 aim; B's single fusion-boundary citation supports its reading without assigning new oxygen contacts.
2775|Both include the alkyl homologation and independent alcohol inversion; B avoids A's improvement wording. The omitted O08 contact is real, but is not marked retained.
2776|Both describe pyrrole C-methyl growth with the NH kept; the LEU353 boundary supports the aim, not a measured methyl contact. Neither asserts room despite the caveat.
2777|Both honestly decline an objective; their sulfur/PHE327 anchors are valid. Pair rejection follows the cofactor-like comparison, not either writer's form.
2778|A points the propyl at LEU173/THR183 without local directional evidence; B's ASP184-facing-end formulation is more defensible beside the actual amine salt bridge.
2779|A's hydrolysis-resistant phosphate-mimic hypothesis follows the methylene bridge chemistry; B is appropriately cautious but needlessly discards that specific chemical aim. Both include the sugar hydroxylation.
2780|Both identify sulfur removal, fluorination and chlorine relocation; both support an oxidative-soft-spot hypothesis and correctly refuse a hydrogen bond at the poor-geometry sulfur contact.
2781|Both identify the three aryl substitution changes and the carboxyl/TRP99 cost; B's permeability objective and atom-owned citation are defensible.
2782|Both infer solubility from the morpholinopropyl arm; B correctly anchors on the old N-methyl carbon and treats hinge preservation as a constraint.
2783|Both identify three regions; A makes the chemically destroyed LYS68 salt bridge explicit and correctly avoids labelling its oxygen retained.
2784|Both correctly identify nitrile deletion and the incompatible VAL131 approach; A provides the explicit permeability objective missing from B's acceptor-burden wording.
2785|Both recognise cyclopentane formation; B uses the immediate GLY664/ARG647 linker environment instead of A's more remote ARG668/PRO984 extension hypothesis.
2786|Both anchor the removed phenol on GLU26; A's polar-contact description is more cautious than B's hydrogen-bond claim because the acidic partner's state is not known.
2787|Both identify the pyridine-to-phenyl and linker/ring reconstruction; B's geometric amine-placement hypothesis is more directly supported than A's permeability inference. The S-to-S flag is not evidence of inversion.
2788|Both correctly flag corrupt B topology and no intent; neither atom-group assignment for CAL is secure enough to retain, so the chair describes the changed scaffold region instead.
2789|Both identify meta methoxy growth; B's GLY134 aim is supported locally, whereas A also names SER165 without a site-specific directional constraint.
2790|Both correctly describe bromobenzyl-to-methyl truncation and packing costs; a specific solubility objective is supplied in the chair wording rather than leaving hydrophobic-burden reduction as the purpose.
2791|Both identify the cyclopropyl/chloro-to-trifluoromethoxy/carboxamide redesign; B describes one aryl substitution pattern rather than implying two different aryl regions.
2792|Both correctly identify cyanothienyl growth and ARG415 boundary packing; added nitrile recognition is only an aim.
2793|Both exclude terminal VAL595; A's non-pocket interpretation is preferable to B's unsupported PRO167 intent target, which is absent from B's own prose.
2794|A's phosphate-recognition hypothesis is chemically plausible for a synthetic methylene-linked nucleotide mimic; B's abstention is not compelled by the evidence. The chair retains the hypothesis cautiously and discloses phosphorus stereochemical specification.
2795|A correctly declines an aim; B's resistance-to-processing hypothesis has no supporting pocket evidence. Both correctly leave contacts empty rather than invent an anchor.
2796|Both identify the phenol, extra methyl and inverted alcohol centre; B's two growth aims are locally supported and do not assume the ASN549 alcohol geometry survives.
2797|Both identify two substituted regions and the nitrile/ARG794 cost; B's enol-ether liability hypothesis is chemically specific, but belongs primarily to metabolism rather than its recorded physchem category.
2798|Both correctly identify azole exchange and stereochemical specification; both avoid the uncertain row and use the replaced azole carbon's THR297 packing.
2799|A leans on a cofactor-facing carbon, whereas B uses the independent untouched LYS241 polar anchor. B's retained anchor is justified because the only mapped growth row faces the barred cofactor.
2800|Both identify cyclopropane-to-methylene and methyl-to-amide changes; B's GLY535 anchor avoids assigning other deleted atoms without need.
2801|Both correctly identify annulation; A adds the genuine carbonyl/ASN1873 measurement with at_edit_site, capturing the geometric constraint better than B's packing-only citation.
2802|Both identify ring contraction and loss of chirality; both justify the retained neighboring NH anchor because the deleted methylene is explicitly uncontacted.
2803|Both identify ortho halogen deletion and meta CF3 growth; B's wording is supportable, but the chair records both deleted halogen anchors and the unrelated carboxylate/covalent inconsistency.
2804|Both identify the serinol-derived substitution and solubility aim; B correctly keeps the old methyl packing separate from the new diol's possible contacts.
2805|Both correctly mark the kept nitrogen spent because its donating H is removed; A's donor-removal/permeability objective is less speculative than B's specific conjugation route.
2806|Both describe N-cyclopropyl-to-methyl; a specific solubility objective is needed beyond reducing hydrophobic burden. Suspect SER108 is excluded in both.
2807|Both correctly identify demethylation, benzylic oxidation hypothesis and PHE268 packing cost; B's qualified orientation statement is valid.
2808|Both decline a medicinal aim and correctly fall back to the unchanged phosphate; A additionally notes newly specified sugar stereochemistry. Rejection concerns the pair's interpretability.
2809|A offers a specific proteolytic-recognition hypothesis, while B forces a pocket target onto a distant retained amide. The chair instead uses the donor-removal/permeability rationale and keeps macrocycle-wide pose uncertainty explicit.
2810|Both identify methyl relocation; A's PHE268 reading is supported and B's PHE319 is a possible new-position aim rather than a measured consequence.
2811|Both include acyl methylation, replacement of the benzazepine and two new stereocentres; B correctly calls this extensive redesign rather than a matched-pair change.
2812|Both identify para CF3 growth; B's ARG188 attachment-point wording avoids treating metabolic blocking as established.
2813|Both identify two chlorine-to-methyl substitutions and the two packing partners; B does not claim the new methyls inherit those contacts.
2814|Both recognise cycloheptyl truncation and furfuryl replacement; A's metabolism classification matches the actual furan-liability hypothesis better than B's physchem field.
2815|Both describe the ring/aryl-linker redesign and new stereochemistry; B anchors on a real deleted ring carbon, avoiding A's uncertain ownership of the aryl-linking oxygen row.
2816|Both identify chlorination and mesylation; B's metabolic-masking hypothesis is specific and its N17 packing anchor is valid, with no new sulfonyl bond asserted.
2817|Both identify dihydrobenzofuran annulation and PRO38 boundary packing; B's shape-probe aim remains qualitative.
2818|Both correctly describe two base swaps and incomplete coordinates; neither invents a medicinal aim. B's rejection recommendation is warranted by the missing full recognition context.
2819|A's linkage-geometry hypothesis is supported by the two sulfonyl oxygen rows; B's chemical-stability hypothesis is possible but less directly constrained. The chair states both the planar-ester replacement and removed aryl methyl.
2820|Both identify anilino-to-phenoxy plus para chlorination; B's metabolism rationale is specific, and C07 is only a growth-boundary anchor.
2821|Both identify ethyl-to-propyl growth at PHE131; A's concise aim and exact boundary citation are correct, without claiming room.
2822|Both identify fluorination and tetrahydropyranyl addition with new stereochemistry; B avoids overassigning the symmetry-equivalent attachment rows to individual additions.
2823|A proposes proteolytic susceptibility, B permeability; both are plausible, but donor-count reduction makes B's objective more directly grounded in the actual N-methyl edit.
2824|Both identify 4-nitrile removal and 3-hydroxyl installation with new stereochemistry; B correctly avoids implying a same-position bioisostere or inherited hydrogen bond.
2825|Both identify spiroazetidine formation and distal O insertion; both correctly mark N03 spent because cyclisation destroys its donor H.
2826|Both identify butyl replacement and fluorination; A's secondary metabolism field captures the second stated aim, and its two deleted ring citations support the distributed packing cost.
2827|Both decline intent and identify both nucleotide changes; A's extra bridge-fluorine packing anchor is valid, but B's pair-level rejection is warranted.
2828|Their proposed extension targets differ; B's ASN42/ILE219 formulation follows the acyl-arm context, while both correctly use the untouched ARG41 carbonyl anchor because insertion atoms lack contacts.
2829|Both identify isopentyl truncation and basic-arm growth; B's solubility objective and VAL1827 cost are supported, without assigning the new arm an A-side contact.
2830|Both correctly identify hydroxymethyl-to-aminobutanamide substitution and no changed-site contacts; A's retained other-ribose polar anchor is valid, but the chair clarifies the exact hydroxyl-to-amide replacement.
2831|Both identify para nitrile growth and ARG188/GLN189 as aims; B correctly calls the old aryl-carbon row packing rather than an acceptor interaction.
2832|Both identify tether shortening and O-to-NH replacement; B correctly separates the ILE168 truncation cost from the uncontacted ether.
2833|A's hydrolysable-handle hypothesis is chemically possible; B's polar aim toward backbone-rich PRO83/GLY113 is speculative. The chair keeps the ester-handle interpretation without claiming an existing polar partner.
2834|Both identify N-methyl replacement by hydroxypropylphenyl; A additionally cites the actual NH/LEU114 bond at the edit, giving the fuller local trade.
2835|Both identify extensive linker reorganisation; A makes redistribution of the acyl attachments explicit, while B usefully notes restoration of an NH donor. The chair combines these points without asserting new NH binding.
2836|Both identify S-hexyl-to-phenylbutyl replacement; A cites both terminal packing partners, and neither gives the new phenyl measured contacts.
2837|Both detect that F45, the actual relocated atom, is omitted from the map; B's LEU714 aim and neighboring C39/MET641 audit anchor are honest, with the mapper gap disclosed.
2838|Both identify N-alkyl shortening and hydroxyindane formation; B properly avoids treating a CIP change across altered substituents as proof of a simple geometric inversion.
2839|Both identify chlorine replacement and the second methyl addition; the LEU901 contact belongs to the deleted chlorine in both readings.
2840|Both correctly decline intent and preserve the actual CYS5 geometry without inventing a warhead; B's pair-level rejection is warranted by the unexplained covalent chemistry.
2841|Both identify uncontacted distal N-methylation and a permeability hypothesis; B correctly phrases HIS286 preservation as a prediction.
2842|Both identify para methyl growth and GLU382 carbon-side-chain packing; B keeps added-methyl packing predictive.
2843|Both identify oxygen insertion rather than new CF3 addition; the chair uses both linkage-boundary rows to avoid B's unnecessarily specific claim that C16 must be the CF3 carbon.
2844|Both identify Cl-to-benzylthio; B's LEU198 aim is locally supported, whereas A's additional PHE131 target is a less constrained extension possibility.
2845|Both identify ortho cyclopropyl growth; B avoids A's improvement vocabulary and keeps the ALA126 contact on the aryl boundary.
2846|Both identify methoxy homologation to ethoxy at SER67; B correctly treats added-carbon packing as unmeasured.
2847|Both identify N-acetyl hydroxylation and a hydration objective; B's TYR112 packing belongs to the old methyl, not the new OH.
2848|Both identify methyl-to-cyclopropylamino replacement; the ASN678 donor-seeking aim is plausible, and neither assigns the old carbon a hydrogen bond.
2849|Both identify the full fluorinated-aryl-to-benzamidomethyl replacement; B avoids reducing this to merely OCF3 deletion and uses the real deleted ether packing row.
2850|Both identify dimethylphenyl growth; A's precise 2,6-dimethylphenyl name is preferable to B's ambiguous ortho-dimethylphenyl wording.
2851|A offers a specific metabolism hypothesis, B a distant VAL155 pocket target; the chair favours donor-independent conformational/permeability tuning over either an unproven protease route or an assigned growth direction.
2852|Both identify para demethylation and a benzylic oxidation hypothesis; B's measured packing cost is correctly atom-owned.
2853|Both identify naphthyl replacement and suspect zinc; the chair retains B's packing anchor but makes solubility the specific inferred objective rather than hydrophobic-burden reduction alone.
2854|Both identify three edits; A's non-pocket classification is more honest than B's LYS122 target, which is a spent chlorine contact rather than a new-growth direction.
2855|Both include aryl replacement and changed stereochemistry; B correctly excludes suspect LYS12 and uncertain bromine while citing the removed methoxy/TYR39 row.
2856|Both identify pyridyl-to-carboxybenzyl substitution; A's whole-group description is chemically clearer than B's phrasing of a nitrogen being replaced by an entire phenyl substituent.
2857|A proposes metabolism and B hydrophobic-burden reduction; neither establishes a specific metabolic benefit. The chair uses the modest solubility hypothesis, retaining the valid VAL192 packing cost.
2858|Both correctly identify N-ethylation and an uncontacted edited nitrogen; B's retained ASP69 polar anchor is legal and predictive.
2859|Both identify methoxy growth at GLN473; B distinguishes the new acceptor aim from the original carbon packing.
2860|Both identify methylpyrazinyl replacement; A names LEU141 where the changed carbon actually packs, whereas B's HIS163 preservation is only an additional design constraint.
2861|Both identify OCF3-to-dichloro redesign; B lists the distributed packing partners correctly, and new chlorine contacts remain unmeasured aims.
2862|Both correctly recognise generated-looking B topology and decline intent; their propargyl ownership is unnecessary, so the chair anchors on the changed scaffold region without a specific atom-group assignment.
2863|Both identify ring expansion and NH-to-O exchange with no changed-site contacts; the chair makes the donor-removal/permeability objective explicit and retains the independent ARG41 anchor.
2864|Both identify isovaleryl-to-methoxyphenoxyacetyl replacement; B's PRO273/THR306 aims are locally supported and not represented as new measured bonds.
2865|Both identify NH deletion with actual ring contraction; A's distant covalent anchor is less sensitive to the ring change than B's neighboring chlorine-pose prediction.
2866|Both identify indole fluorination and piperazinylethyl replacement; A records metabolism as a secondary aim and both exclude cofactor-based targeting.
2867|Both identify the two additions and correctly distinguish retained alcohol configuration from the separate inverted analogue; B's aims are properly limited to new-group hypotheses.
2868|A's solubility objective is supported by ether-to-alcohol chemistry; B's asserted direction farther toward ASN42 is not established by the old oxygen position.
2869|Both identify the two redesigned arms; A explicitly includes the three chemical decisions, including chlorine-to-difluoro redistribution, and correctly uses nondirectional sulfur packing.
2870|Both identify outer-ring deletion and the PHE640 cost; A states the explicit solubility objective that B's hydrophobic-burden reduction leaves implicit.
2871|Both identify methyl-to-methoxy substitution at TYR604; B correctly separates the new oxygen's possible role from the old methyl packing.
2872|Both identify chlorination at an uncontacted carbon and a metabolic-blocking hypothesis; both legitimately use the neighboring retained sulfonyl/ASP476 anchor.
2873|Both identify para chlorination; B's ARG647 carbon-face packing aim is supported and avoids suggesting an ionic interaction.
2874|Both identify methyl-to-phenyl replacement; A's cumyl naming is chemically precise, while B's dimethylbenzyl term is ambiguous. Both assign the old methyl contact correctly.
2875|Both identify methylene insertion and the PHE103 acceptor constraint; B correctly uses at_edit_site for the kept oxygen and does not assert preservation.
2876|Both identify ring contraction and dechlorination; A supplies the explicit permeability objective and correctly separates the uncontacted ring atoms from chlorine's LYS122 cost.
2877|Both identify both arm changes; B's methylene packing anchor avoids assigning the ambiguous O5 row to a particular ether and keeps ether-cleavage avoidance as an inference.'''
judge={f'P{int(line.split("|",1)[0]):06d}':line.split('|',1)[1] for line in judgements.splitlines()}
assert len(judge)==115
out={}
res=lambda s:set(re.findall(r'\b(?:ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+\b',s or ''))
for pid in ids:
 n=int(pid[1:]); selected='A' if n in useA else 'B'; src=A[pid] if selected=='A' else B[pid]; rec=copy.deepcopy(src)
 rec['verdict']='REJECT' if n in reject else 'ADOPT'
 rec['why']=reject.get(n,f"{selected}'s reasoning is defensible as written: the molecular edit, inferred objective and cited A-side anchor agree with the packet. "+judge[pid])
 rec['disagreement']=f"Raw intent targets: A={A[pid].get('intent_target','') or '(empty)'}; B={B[pid].get('intent_target','') or '(empty)'}. "+judge[pid]
 rec['labellers_same_intent_target']=res(A[pid].get('intent_target',''))==res(B[pid].get('intent_target',''))
 rec['labellers_shared_prose_residue']=bool(res(A[pid]['reasoning'])&res(B[pid]['reasoning']))
 g=G[pid]
 caveat=src.get('notes','').split('RDKit')[0].strip()
 if n==2763:caveat='Contract v10; body sha256 ef1dc358863091b5d98b3dc7c086aaf75150e64ee418be28bbdc6e192751dedb. Chair and reviewer contracts and known defects read before evidence; all 115 packets read before both raw labeller files. Deposition order is only three days apart.'
 rec['notes']=caveat+f" Independent chair RDKit comparison: {g['formula'][0]} -> {g['formula'][1]}; ring sizes {[len(r) for r in g['rings'][0]]} -> {[len(r) for r in g['rings'][1]]}; MCS {g['mcs_atoms']} atoms/{g['mcs_bonds']} bonds"+(' (2-second search lower bound)' if g['timeout'] else '')+f"; stereocentres (RDKit index,CIP including unspecified) {g['stereo'][0]} -> {g['stereo'][1]}."
 if n==2769:rec['notes']='Convention throughout chair file: kept MOVED atoms use at_edit_site; CHANGED atoms use spent, and kept atoms losing essential contact chemistry also use spent. '+rec['notes']
 if rec['intent_source']=='none':rec['intent']='';rec['intent_kind']='';rec['intent_target']=''
 else:
  r=rec['reasoning'];m=re.search(r'(?:plausibly |could |potentially )(.+)',r);rec['intent']=(m.group(1) if m else r).split(';')[0].split('. ')[0].strip().rstrip('.')
 out[pid]=rec

def rewrite(n,text,intent=None,kind=None,target=None,contacts=None,why=None):
 r=out[f'P{n:06d}'];r['reasoning']=text
 if r['verdict']!='REJECT':r['verdict']='REWRITE'
 if intent is not None:r['intent']=intent;r['intent_source']='inferred' if intent else 'none'
 if kind is not None:r['intent_kind']=kind
 if target is not None:r['intent_target']=target
 if contacts is not None:r['contacts_cited']=contacts
 r['why']=(why or judge[f'P{n:06d}'])+' Chair wording repairs the aim, atom attribution or scope while retaining the defensible A-side trade.'

a=lambda atom,partner,d,f:{'ligand_atom':atom,'partner':partner,'distance_A':d,'fate':f}
rewrite(2788,"B rebuilds A’s compact heteroaromatic and piperidine framework into a multiply bridged system containing large conjugated rings and N=N bonds, without a coherent medicinal design aim. A’s changed scaffold region packs against MET212, but that measurement cannot rationalise the generated-looking topology or establish a viable analogue relationship.",intent='',kind='',target='')
rewrite(2790,"Truncating the bromobenzyl ether to methoxy plausibly reduces aromatic burden to aid solubility while retaining an ether linkage. It spends the pendant ring’s packing against TYR586 and the bromine’s packing against TYR598, so the smaller substituent trades measured peripheral complementarity without establishing that the fused lactam keeps its pose.",intent='Reduce aromatic burden to aid solubility.',kind='physchem',target='',contacts=[a('CAC','TYR586.CE2',3.89,'spent'),a('BR1','TYR598.OH',3.05,'spent')])
rewrite(2793,"Contracting cyclohexane to cyclopropane plausibly reduces hydrophobic burden to aid solubility while changing conformational preferences. The deleted ring atoms offer only a barred terminal-peptide contact, so the useful measured constraint is preserving the unchanged chloroacetamide’s 1.77 Å CYS38 covalent linkage despite the smaller central ring.",intent='Reduce hydrophobic burden to aid solubility.',kind='physchem',target='')
# Synthetic methylene-linked nucleotide mimic: no base swap or regenerated warhead.
out['P002794']=copy.deepcopy(out['P002794']);out['P002794']['contacts_cited']=copy.deepcopy(A['P002794']['contacts_cited'])
rewrite(2794,"Inserting a phosphate into the guanosine methylene-diphosphonate chain could test phosphate-chain recognition near ARG143 and GLY22 while preserving the nonhydrolysable carbon bridge. The moved phosphorus packs against GLY22 in A, so the longer chain and newly specified phosphorus stereochemistry require reorganised recognition rather than assumed preservation of the original oxygen network.",intent='Test longer phosphate-chain recognition near ARG143 and GLY22.',kind='pocket',target='ARG143, GLY22')
rewrite(2797,B['P002797']['reasoning'],kind='metabolism',intent='Remove the potentially labile enol ether while redistributing polar and hydrophobic substituents.')
rewrite(2803,B['P002803']['reasoning'],contacts=[a('BR18','ARG13.NE',3.31,'spent'),a('CL13','TYR106.OH',3.30,'spent')])
rewrite(2806,"Replacing the ring N-cyclopropyl substituent with methyl plausibly reduces hydrophobic burden to aid solubility. The original cyclopropyl carbons pack against PHE106 and SER217, so truncation spends that local complementarity while leaving the sulfonamide core’s polar recognition as a constraint on any altered binding orientation.",intent='Reduce hydrophobic burden to aid solubility.',kind='physchem',target='',contacts=copy.deepcopy(A['P002806']['contacts_cited']))
rewrite(2809,"Replacing a macrocyclic glycine unit with stereodefined proline plausibly lowers donor burden to favour permeability while restricting the peptide backbone. Both cyclisation atoms lack contacts within 4 Å in A, so the unchanged guanidinium’s 2.80 Å ASP129 salt bridge is a measured constraint whose preservation depends on compatibility with the new backbone conformation.",intent='Reduce donor burden to favour permeability and restrict backbone conformations.',kind='physchem',target='')
rewrite(2819,"Replacing the sugar tosylate with benzoate exchanges a tetrahedral sulfonate for a planar ester and removes the aryl methyl, plausibly tuning presentation toward HIS158 and TRP181. The removed sulfonyl oxygens pack against those residues in A; the benzoate carbonyl has no measurement demonstrating replacement of that local complementarity.",intent='Tune the aromatic appendage and polar linkage presentation toward HIS158 and TRP181.',kind='pocket',target='HIS158, TRP181')
rewrite(2830,"Replacing one nucleoside hydroxymethyl hydroxyl with an aminobutanamide introduces a basic terminus, plausibly to aid aqueous solubility. The exchanged hydroxyl and its attachment carbon lack contacts within 4 Å in A, while the other ribose’s 2.68 Å GLU123 polar contact should remain a recognition constraint if the appended chain preserves the overall pose.",intent='Introduce a basic terminal amine to aid aqueous solubility.',kind='physchem',target='')
rewrite(2833,"Extending the aryl methoxy to methoxycarbonylmethoxy could introduce a hydrolysable ester handle for subsequent solubility tuning. The original methoxy carbon packs against PRO83 in A, so the extension changes a measured local boundary; neither its added carbonyl nor its terminal methoxy has a demonstrated replacement interaction.",intent='Introduce a hydrolysable ester handle for subsequent solubility tuning.',kind='physchem',target='')
rewrite(2835,"Rebuilding the spiroazetidine/piperidine as an aminomethyl spirocyclobutane/piperidine redistributes the acyl attachments and restores a chloroacetamide NH, plausibly to alter presentation toward ASN42. A’s moved ring carbon packs against ASN42, so this connectivity redesign perturbs measured linker support without establishing a new NH interaction or preserved warhead geometry.",intent='Alter linker conformation and amide presentation toward ASN42.',kind='pocket',target='ASN42',contacts=copy.deepcopy(B['P002835']['contacts_cited']))
rewrite(2843,"Inserting oxygen between the pyridone and trifluoromethyl could redirect the fluorinated group toward THR144 and ARG141 while changing torsional freedom. A’s linkage-boundary atoms pack against THR144 and MET366, so oxygen insertion perturbs that local geometry without establishing an ether hydrogen bond or the new fluorine positions.",intent='Redirect the fluorinated group toward the THR144/ARG141 face.',kind='pocket',target='THR144, ARG141',contacts=copy.deepcopy(A['P002843']['contacts_cited']))
rewrite(2851,"Replacing a macrocyclic glycine with stereodefined valine could tune conformational preferences and the hydrophobicity–permeability balance. The edited backbone carbon lacks contacts within 4 Å in A, so the unchanged guanidinium’s 2.80 Å ASP129 salt bridge is a measured recognition constraint, whose preservation cannot be assumed after changing the macrocycle’s backbone preferences.",intent='Tune backbone conformational preferences and permeability.',kind='physchem',target='')
rewrite(2853,"Replacing naphthyl with nitropyridylamino plausibly reduces fused aromatic burden and adds polar functionality to aid solubility. A’s removed naphthalene carbons pack against HIS231 and LEU109, so the new arm trades measured aromatic complementarity without establishing replacement hydrogen bonds; the suspect zinc rows provide no safe coordination argument.",intent='Reduce fused aromatic burden and add polarity to aid solubility.',kind='physchem',target='')
rewrite(2854,"Three edits expand cyclopropane to cyclopentane, exchange anilino NH for oxygen and remove para chlorine, plausibly reducing donor burden to favour permeability while redistributing ring bulk. The deleted chlorine packs against LYS122 in A, so that support is spent; the uncontacted NH and ring-growth sites supply no measured compensating interaction.",intent='Reduce donor burden to favour permeability while redistributing ring bulk.',kind='physchem',target='')
rewrite(2857,"Shortening quinolinone N-ethyl to N-methyl could modestly reduce hydrophobic burden to aid solubility while keeping the lactam and sulfonamide framework. A’s removed ethyl carbon packs against VAL192, so truncation spends that peripheral complementarity without demonstrating that the smaller substituent preserves the original ring placement.",intent='Modestly reduce hydrophobic burden to aid solubility.',kind='physchem',target='')
rewrite(2862,"B reconstructs the propargyl benzamide region and central aryl topology into a conjugated N=N-containing macrocyclic system while retaining an indazole appendage, without a coherent medicinal design aim. A’s changed scaffold region packs against MET142, but that measurement cannot rationalise the generated-looking ring closure or establish viable replacement recognition.",intent='',kind='',target='')
rewrite(2863,"Expanding cyclobutane to cyclopentane and exchanging anilino NH for oxygen could reduce donor burden to favour permeability while changing ring shape. Every mapped edit atom lacks contacts within 4 Å in A, so the unchanged chloroacetamide carbonyl’s 2.64 Å ARG41 polar contact is the measured constraint, with preservation dependent on the redesigned scaffold’s pose.",intent='Reduce donor burden to favour permeability while changing ring shape.',kind='physchem',target='')
# Preserve classification of secondary objectives actually expressed in the selected prose.
out['P002812']['intent_kind_secondary']='metabolism' if False else 'pocket'
out['P002812'].pop('intent_kind_secondary')
# Explicit reject explanations must survive wording repairs.
for n,why in reject.items():
 r=out[f'P{n:06d}'];r['why']=why+' '+judge[f'P{n:06d}']
# Own notes on nontrivial ownership gaps rather than silently making a false retained claim.
out['P002765']['notes']+=' O4 ownership is not established by its role alone; deleted ether is not credited with that polar row. The C19 linker contact is used instead.'
out['P002799']['notes']+=' Changed-site row faces a * cofactor; independent retained polar anchor is used, without making the cofactor an intent target.'
# Field-agreement means residue SET equality, prose overlap is independently measured above.
assert set(out)==set(ids)
for pid,r in out.items():
 assert r['pair_id']==pid and r['analogue_smiles']==G[pid]['smiles'][1]
 assert r['reasoning'] and len(r['reasoning'].split())<=70,(pid,len(r['reasoning'].split()))
 assert isinstance(r['labellers_same_intent_target'],bool) and isinstance(r['labellers_shared_prose_residue'],bool)
 if r['intent_source']=='none':assert r['intent_kind']==r['intent_target']==r['intent']==''
Path('private_diagnostics/chair_draft.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
from collections import Counter
print('Draft',len(out),Counter(r['verdict'] for r in out.values()),Counter(r['intent_source'] for r in out.values()))
