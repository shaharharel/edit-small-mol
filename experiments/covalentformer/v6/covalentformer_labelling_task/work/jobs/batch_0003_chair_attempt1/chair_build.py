import json,re,copy
from pathlib import Path
ids=json.load(open('pair_ids.json'))
raw={l:json.load(open('label_out/raw/batch_0003_lab'+l+'.json')) for l in 'AB'}
rd=json.load(open('diagnostic_rdkit.json'))
# Independently adjudicated selection and evidence-based resolution, in manifest order.
decisions='''
233 B Both correctly identify hydroxyl acetylation and donor masking; B states the permeability hypothesis and GLU138 trade more directly.
234 B Both correctly identify benzylic methyl deletion; the metabolism hypothesis is plausible and ILE222 belongs to that methyl.
235 A A's abstention is preferable: two halogen deletions do not uniquely identify a property objective; both packing anchors are real.
236 B B correctly avoids a unique purpose for this nucleotide mimic; A's hydrolysis-resistance inference is possible but insufficient to establish medicinal design.
237 B Both identify the hydroxylated aromatic tail replacement and terminal alkyl contacts; B also accurately discloses unspecified alcohol stereochemistry.
238 A Both identify branch shortening and indane opening; A avoids suggesting the changed alcohol retains ASP30 recognition.
239 B Both identify chlorine-to-phenol exchange and the second-chain TRP73 anchor; the property aim needs a specific objective.
240 B Both identify ring expansion and NH/O exchange; B's cautious metabolic hypothesis is preferable to A's unsupported ASN42-directed ring aim.
241 B B is right that symmetry of the resulting adjacent methoxy groups permits correspondence without an independent bromine relocation; A overcounts the edits.
242 B Both identify phenol deletion and sulfur-ring contraction; B's phenol-conjugation objective is more specific than A's speculative THR347 preorganisation.
243 B Both identify sugar O-demethylation and additional stereochemical specification; ALA134 belongs to the removed methyl.
244 B Both identify bromobenzyl-to-ethyl truncation; B records the departing aryl packing as well as bromine packing.
245 B B's property interpretation is more defensible than A's specific TRP683/TYR593 growth direction, which lacks local corroboration.
246 A Neither proposed objective is sufficiently specific: A's GLY104 aim is weakly localised and B's fluorinated-tail dependence restates chemistry.
247 B Both correctly distinguish LEU137 attachment-carbon packing from hypothetical cyanophenyl recognition.
248 B Both avoid the non-citable sulfur row; B's sulfur-liability hypothesis provides a specific non-pocket objective.
249 A Both correctly identify fluorine migration and the mapper's missing fluorine; A confines the aim to MET221 and uses a legal neighboring anchor.
250 B Both correctly identify deamination and stereocentre loss, with no amine contact; the untouched indole is a defensible retained anchor.
251 A Both identify indole attachment relocation and imidazole NH redistribution; A explicitly distinguishes tautomer representation from established population.
252 A Both correctly identify the four-to-two methylene contraction and its HIS160/VAL162 packing cost.
253 B Both correctly identify methylthio oxidation and ASN62 sulfur packing; B keeps the metabolic objective focused on the edited group.
254 B A's LYS46 direction is possible but not established; B's ester-handle interpretation needs a concrete synthetic purpose.
255 B Both correctly identify methoxy-to-fluorine exchange, O-demethylation liability and the two departing contacts.
256 B Both correctly refuse a MET366 hydrogen bond because fixed-donor geometry excludes it; the new heteroaryl arm remains an aim.
257 A A is correct that both cited branch contacts are on chain A; B incorrectly says different chains and offers only a broad property objective.
258 A A's property direction is more defensible than aiming an acceptor at PHE327; a specific solubility objective is needed.
259 B Both identify distal N/O exchange, two methyls and para chlorine; the LYS122 row belongs to the kept aryl growth carbon.
260 A Both identify pyridyl-to-methoxyphenyl exchange; A's ionisation/permeability objective avoids asserting a particular new GLN15 polar interaction.
261 B Both identify the two pyrazole decorations; B supplies both real attachment-point anchors and leaves new ether contacts hypothetical.
262 B Both identify both regions and exclude uncertain chlorine geometry; reducing basic content requires a specific property purpose.
263 A A confines the inferred cap-growth aim to the locally supported ARG415 face; B adds TYR572 without a growth-specific directional basis.
264 B Both correctly identify phenyl hydroxylation and distinguish GLN309 carbon packing from a hypothetical phenol hydrogen bond.
265 A Both correctly identify one chlorine deletion; A accurately names chain B whereas B calls it the second-chain face despite ligand chain B.
266 A Both correctly identify cyclic-to-acyclic amine replacement and TYR217 packing; A avoids naming the barred terminus in the training prose.
267 B Both identify ring expansion and aryl methoxylation; B anchors both separate growth sites instead of just the small ring.
268 B Both correctly identify phenylacetyl growth from the acetyl methyl and treat new phenyl packing as an aim.
269 B Both identify aromatic-spacer replacement; B's property rationale is reasonable but needs a specific solubility objective.
270 A Both identify both locations and the new stereocentre; A explicitly avoids assigning A contacts to the relocated fluorinated arm.
271 A Both identify branching, extension and ether addition; A also discloses the unspecified new branch stereocentre.
272 B Both correctly infer an ionisable solubility handle and use a remote retained anchor because the actual attachment point is uncontacted.
273 A Both identify linker rigidification and cyclopropyl-to-sulfone exchange; A more explicitly distinguishes the two packing trades.
274 B Both correctly identify ring-nitrogen insertion and chlorine/CF3 replacement with the real HIS41 and ARG188 rows.
275 B Both identify basic-nitrogen removal and topology change; B correctly treats the ASN42 nitrogen contact as incompatible with hydrogen bonding.
276 B Both identify S/O bioisosterism; neither establishes an outcome, and the non-pocket purpose needs to be made specific.
277 B Both identify both edits; B's ether-liability interpretation is plausible and the fluorine's ILE38 row is a valid local anchor.
278 B B is right to abstain on purpose for this base/phosphate substrate comparison; A infers bridge resistance but does not resolve the base swap.
279 B Both identify the substantial side-chain replacement and ASN557 contact; the inferred property objective needs to be explicit.
280 B B's amine/basicity interpretation is preferable to A's uncorroborated GLU902/HIS905-directed aromatic growth.
281 A Both identify the omitted aldehyde-to-methyl change and cannot justify a combined aim; A additionally retains the ring's real ASN42 trade.
282 A Both correctly identify para bromination and ARG188 packing only at the original aryl carbon.
283 A A correctly calls A's carbon methoxy; B's 'fluorinated growth-point carbon' incorrectly assigns B's fluorination to A.
284 A Both identify nitrile/chlorine exchange and separate phenyl fluorination; A names the aromatic oxidation objective more specifically.
285 A Both identify the aminopyridyl-to-lactam-bearing phenyl reconstruction and the spent VAL1008 donor; A supplies an explicit local aim.
286 B Both identify C6 carbamoylation; B limits its inference to the local PRO417 face rather than A's additional GLN430/SER372 direction.
287 B B's basicity hypothesis is more defensible than A's unsupported ALA302/THR306 direction; heme coordination is a measured constraint, not an intent target.
288 A Both identify all three regions; A gives a local ASP30 aim for ring opening instead of B's unspecified metabolic purpose.
289 B Both correctly identify tether homologation and refrain from inventing a covalent bond absent from this packet.
290 A Both correctly identify both edits; A separates the fluorination aim from the uncontacted departing chlorine.
291 B Both identify desmethylation and stereocentre removal; B supplies the specific synthetic-simplification hypothesis.
292 B A's VAL280 target is not established by the chlorine's cofactor-facing row; B correctly avoids a residue-specific target but needs an honest purpose decision.
293 B Both correctly identify ring contraction and the second-chain PRO47 contact; B does not add an uncorroborated GLY48 aim.
294 B Both identify cyclopropyl formation and distant inversion; B supplies both alkyl contacts and excludes uncertain alcohol geometry.
295 B Both identify the N-substituent replacement and unspecified new stereocentre; LYS361 is a packing aim, not an ionic claim.
296 B Both correctly identify the terminal C/N exchange and infer a solubilising amine; GLY472 belongs to the removed carbon.
297 A A correctly distinguishes donor hydrogen count from donor-site count; B incorrectly implies one donor site is lost by primary-to-secondary amine methylation.
298 B Both correctly abstain on this nucleobase comparison and identify the departing ASN390 carbonyl contact.
299 B Both identify the heterocycle and linkage reconstruction; B enumerates ring N/C exchange, added amine and phenoxy/anilino exchange explicitly.
300 B Both correctly avoid an invented purpose for simultaneous base, bridge-halogen and sugar-stereo changes; B enumerates the two sugar inversions.
301 A Both identify amino-to-carbon-linked-piperidine replacement; A correctly reserves ASP887 as the prospective target and PHE890 as the old packing anchor.
302 B B correctly notes the bridgehead stereocentre is unspecified in both structures; A incorrectly calls it newly introduced.
303 B Both identify alkyne formation and three inversions; B explicitly counts four affected sites and avoids retained polar-contact claims.
304 A Both identify the benzylthiomethyl replacement and reject the misleading S-to-S inversion flag; A names the local aromatic region explicitly.
305 B Both identify annulation and chlorine removal; B additionally discloses the nitrile's changed position within the rebuilt arene.
306 B Both correctly identify N-isobutylation and the still-possible donor; GLN133 geometry does not measure the added alkyl contacts.
307 B Both recognise charge neutralisation and the omitted ionic atoms; neither structured packing citation is actually described in its prose, so merge the honest charge trade with that anchor.
308 B B most clearly describes acid relocation, gem-dimethyl insertion and scaffold reconstruction; lack of a unique aim alone is not grounds to reject medicinal scaffold hopping.
309 B B correctly avoids inferring a medicinal objective or resistance in the wrong direction for this phosphorothioate-to-oxophosphate comparison.
310 B Both identify cap reconstruction and donor loss; B explicitly includes linker relocation, additional carbonyl and bromination.
311 A Both identify pyridyl nitrogen relocation and the missing mapped nitrogen; A avoids overemphasising the incompatible polar-contact distance.
312 A Both correctly identify two growth/replacement sites; A supplies explicit residue-directed aims and keeps the new groups hypothetical.
313 A A correctly describes loss of acceptors as a permeability hypothesis; B wrongly calls ethynyl an acceptor vector.
314 B Both identify pigment hydroxylation and alkyne formation; no medicinal design purpose is supported, and double-to-triple conversion should not be presented as an independent E/Z edit.
315 B Both correctly identify ethyl-to-methoxy exchange; the property objective needs to be made specific rather than only reducing hydrocarbon burden.
316 A Both identify stereodefined branching; A frames added packing as an aim and avoids B's unsupported 'productive' geometry qualifier.
317 A Both identify complete ether-to-glycinamide reconstruction; A avoids treating the arbitrarily mapped oxygen as chemically conserved recognition.
318 A Both correctly identify ortho methylation and PHE163 attachment packing; A clearly keeps complementarity unmeasured.
319 B Both correctly identify donor-to-ether substitution and the spent fixed-donor PRO47 hydrogen bond.
320 B Both identify three sites; B supplies the concrete benzylic oxidation objective and anchors each changed carbon.
321 B Both identify both substituent replacements and exclude suspect rows; B explicitly confirms that the central configuration is preserved.
322 B Both identify CF3 deletion and its two packing faces; the non-pocket objective needs specificity.
323 B Both identify defluorination and heteroarene contraction; B documents both local packing contributions.
324 A A correctly avoids B's incorrect spiroheptane ring size, but neither selectivity nor metabolism is established as the primary purpose of abandoning flavin capture.
325 B Both recognise acid neutralisation and linker opening; the main ionic oxygen is omitted from sites and the carbonyl may still accept, so use a real linker anchor without asserting an amide interaction is measured.
326 B Both correctly identify methoxy homologation; B limits the aim to the locally supported PRO83 region.
327 B Both identify furyl-to-thiazolyl exchange and oxidation liability; B provides the real cofactor-facing oxygen anchor as well as ring-edge packing.
328 A Both identify three growth regions; A states their count and focuses the aim on the best-supported ASP377 site rather than assigning directions to every added group.
329 B Both correctly identify aryl C/N exchange; a solubility purpose is more specific than the raw property wording.
330 B Both correctly identify second chlorination and PHE184 attachment-point packing, with no measured chlorine gain.
331 B Both correctly identify the new basic piperazine cap; B supplies both removed methyl packing anchors.
332 B B's tethered chemical-handle interpretation is more defensible than A's specific THR301/PRO247 reach for a long flexible arm.
333 B Both identify the chiral phenylglycinol cap; B names it precisely and supplies both departing methyl contacts.
334 A Both correctly identify cyclopentylamino growth; A confines the aim to SER927 rather than adding B's PRO984 target.
335 B Both identify core chlorination; B confines the aim to the actual ASN367 boundary instead of adding ASN364 without a local row.
336 A A's conformational hypothesis is preferable to B's vague metabolism aim, but the alcohol direction should be explicit and all three regions must remain disclosed.
337 B Both identify linker deletion plus new chiral amide arm; B's hydroxyl solubility purpose avoids A's uncorroborated acidic-residue reach.
338 B B precisely identifies the aniline methyl shift as well as furan/pyridazine exchange; A describes the same region less specifically.
339 A Both correctly identify aryl chlorination and PHE268 packing; A provides concise growth-aim wording.
340 A Both correctly identify N-demethylation and tert-butyl cap replacement; A explicitly aims new donor recognition at ASP167.
341 B Both identify ether-arm removal and pyridyl replacement; the property objective needs specificity while preserving the real TYR106 cost.
342 A A correctly calls this chlorine addition beside bromine; B incorrectly says a second chlorine is added.
343 A Both recognise linker reconstruction and amide topology change; A's electrophile-repositioning aim is better supported than an assumed synthetic simplification.
344 A Both identify both regions; A's constrained-ether hypothesis is preferable to B's implication that tert-butyl itself is a flexible group.
345 B Both correctly identify the acylurea cap and the old ARG415 methyl packing; all new polar/aromatic contacts remain hypothetical.
346 B Both identify a chemically plausible saturated cyclododecyl tail, not a corrupt ring; B explicitly distinguishes tail reconstruction from measured growth.
347 A Both identify cap reconstruction; A supplies the specific permeability hypothesis and uses a justified retained covalent anchor.
'''
D={}
for line in decisions.strip().splitlines():
 n,l,msg=line.split(' ',2);D['P'+n.zfill(6)]=(l,msg)
assert set(D)==set(ids)
out={}
res=lambda s:set(re.findall(r'\b[A-Z]{3}\d+\b',s or ''))
for p in ids:
 l,msg=D[p];v=copy.deepcopy(raw[l][p]);a,b=raw['A'][p],raw['B'][p]
 v['verdict']='ADOPT';v['intent']='' if v['intent_source']=='none' else v['reasoning'].split('.')[0]
 ta,tb=res(a.get('intent_target','')),res(b.get('intent_target',''));pa,pb=res(a['reasoning']),res(b['reasoning'])
 v['labellers_same_intent_target']=ta==tb;v['labellers_shared_prose_residue']=bool(pa&pb)
 v['why']=msg
 v['disagreement']=('Raw targets A='+(', '.join(sorted(ta)) or 'empty')+'; B='+(', '.join(sorted(tb)) or 'empty')+'. Raw intent A='+a['intent_source']+'/'+a.get('intent_kind','')+', B='+b['intent_source']+'/'+b.get('intent_kind','')+'. '+msg)
 v['notes']='Independent chair RDKit audit: formulas '+ ' -> '.join(rd[p]['formula'])+'; ring sizes '+str(rd[p]['rings'][0])+' -> '+str(rd[p]['rings'][1])+'. '+raw[l][p].get('notes','').split('RDKit')[0]
 v['pair_id']=p;v['analogue_smiles']=rd[p]['b']
 out[p]=v
# Repairs change the reasoning or audited purpose; they are never ADOPT.
def fix(n,reason,intent=None,kind=None,target=None,changed=None,notes=None):
 p='P'+str(n).zfill(6);v=out[p];v['verdict']='REWRITE';v['reasoning']=reason
 if intent is not None:
  v['intent']=intent;v['intent_source']='inferred' if intent else 'none'
  if not intent:v['intent_kind']='';v['intent_target']='';v.pop('intent_kind_secondary',None)
 if kind is not None:v['intent_kind']=kind
 if target is not None:v['intent_target']=target
 if changed:v['changed_group']=changed
 if notes:v['notes']+=' '+notes
fix(239,'Replacing the aldehyde ring’s chlorine with hydroxyl could increase aqueous solubility by adding a polar handle while retaining the aldehyde. A’s chlorine packs against TRP73 on chain P, so that halogen contribution is exchanged for a phenol whose hydrogen bonding and placement remain unmeasured.', 'Increase aqueous solubility through a phenolic polar handle.','physchem','')
fix(240,'Expanding cyclopropane to gem-difluorocyclohexane and replacing anilino NH with ether changes ring shape and removes a donor, without a uniquely supported purpose. The listed edit atoms have no usable contacts in A, so preservation of the remote 1.78 Å CYS38 covalent linkage is the defensible pocket constraint.', '')
fix(245,'Homologating aryl aminomethyl to aminoethyl could tune amine ionisation and aqueous solubility by separating the basic nitrogen from the aromatic ring. Neither the listed attachment carbons nor terminal amine contacts protein within 4 Å in A, making preservation of the aminoquinoline’s 2.65 Å TRP592 polar contact the measured constraint.', 'Tune ionisation-dependent aqueous solubility by homologating the primary amine.','physchem','')
fix(246,'Replacing fluoroethoxy with isopropoxy removes fluorine and branches the ether side chain, without a uniquely supported design aim. Both listed edit atoms lack contacts within 4 Å in A, while the kept ether oxygen packs against GLY104; that neighboring packing may be perturbed by branching rather than proving an interaction for the new methyl.', '',notes='The ether oxygen is outside site_of_change but lies next to the reconnected side chain; its retained citation predicts continued packing, not unchanged geometry.')
fix(254,'Alkylating triazole nitrogen with a methoxycarbonylmethyl arm could provide an ester handle for subsequent hydrolysis or amide diversification. The substituted nitrogen packs against ALA36 in A, establishing the measured boundary of the edit; neither the added ester nor its prospective derivatives has a measured protein interaction.', 'Install an ester handle for hydrolysis or amide diversification.','synthesis','')
fix(258,'Replacing benzimidazole chlorine with methoxy could increase aqueous solubility by introducing an ether oxygen while retaining the core. The chlorine row is uncertain and cannot anchor a trade, but the neighboring aryl carbon packs against PHE327 in A; the new methoxy has no measured polar interaction.', 'Increase aqueous solubility through an ether substitution.','physchem','')
fix(262,'Two regions change: purine chlorine becomes fluorine, and pyridylmethyl becomes chlorobenzyl, plausibly reducing basicity to favour membrane passage. A’s departing pyridine nitrogen packs against LEU380, so that ring-edge chemistry changes; the purine chlorine row is uncertain, and neither new halogen has a measured compensating interaction.', 'Reduce basic heteroatom content to favour membrane passage.','physchem','')
fix(265,'Deleting one chlorine from the dichlorobenzamide could lower lipophilic burden to favour aqueous solubility while retaining the stereodefined sulfur-containing head. The removed chlorine packs against ILE45 on chain B in A, so this property-oriented simplification spends a measured packing contribution without establishing compensation by the remaining chlorine.', 'Reduce halogen-associated lipophilic burden to favour aqueous solubility.','physchem','')
fix(269,'Replacing the macrocycle’s meta-xylyl spacer with a propylene segment could reduce aromatic hydrophobic burden to favour aqueous solubility, while contracting the ring. A departing aryl carbon packs against VAL155 in A, so that packing contribution is spent; the changed macrocycle cannot be assumed to preserve its original peptide-contact geometry.', 'Reduce aromatic hydrophobic burden to favour aqueous solubility.','physchem','')
fix(276,'Replacing thiadiazole sulfur with oxygen gives an oxadiazole, plausibly lowering lipophilic burden to favour aqueous solubility while retaining the linker topology. A’s sulfur packs against ASN549, so this smaller heteroatom exchange changes the chemistry at a measured packing surface; no new directed oxygen interaction is established.', 'Lower lipophilic burden to favour aqueous solubility.','physchem','')
fix(279,'Replacing dichloropyridylethoxy with methoxyethylamino removes an aromatic ring and two chlorines while adding an NH donor, plausibly favouring aqueous solubility. A’s departing pyridine nitrogen has a 2.94 Å polar contact to ASN557, so truncation spends that recognition point; the new amine and ether have no measured replacement contacts.', 'Reduce aromatic and halogen burden to favour aqueous solubility.','physchem','')
fix(292,'Exchanging aryl chlorine for methyl tests a carbon-based substituent without changing the urea-linked glutamate framework, but a unique design purpose is not inferable. A’s chlorine contacts the nicotinamide cofactor, so the substitution changes that measured cofactor-facing arrangement; neither methyl placement nor compensation is established by the packet.', '')
fix(307,'Replacing guanidine with urea could reduce persistent positive charge to favour permeability, but neutralisation should spend A’s 2.80 and 2.79 Å ASP129 ion pairs. The mapped departing nitrogen separately packs against VAL155, providing a legal local anchor without pretending that its packing row measures the charge loss.', 'Reduce persistent positive charge to favour permeability.','physchem','',notes='Ionic contacts belong to N1 and N2; legal structured anchor belongs to N. The mapper omits the charge-changing atoms, so the prose and structured anchor necessarily describe different facets of this same edit.')
fix(314,'The carotenoid gains a stereodefined hydroxyl on its opposite terminal ring and a second alkyne in the conjugated chain. A’s mapped growth boundary packs against chlorophyll, but this pigment comparison supplies no defensible medicinal design objective and no measured interaction for the new hydroxyl or altered unsaturation.', '')
fix(315,'Exchanging para ethyl for methoxy could favour aqueous solubility by reducing hydrocarbon burden and adding an ether acceptor while retaining the sulfonamide head. A’s departing ethyl carbon packs against LEU198, so that alkyl contribution is spent; the new oxygen has no measured protein contact and cannot inherit sulfonamide recognition.', 'Reduce hydrocarbon burden and add an ether acceptor to favour aqueous solubility.','physchem','')
fix(322,'Removing the phenyl trifluoromethyl group could favour aqueous solubility by reducing fluorinated lipophilic burden. Its fluorines pack against LEU26 and TRP24 in A, so truncation spends those measured contributions; retaining the acid and diaminopyrimidine chemically does not establish that their original geometry survives the smaller aryl substituent.', 'Reduce fluorinated lipophilic burden to favour aqueous solubility.','physchem','')
fix(324,'Replacing N-methylpropargylamine with a gem-difluoro azaspirocycle removes the reactive propargyl motif while retaining a constrained basic amine. A’s terminal propargyl carbon forms a 1.53 Å covalent bond to FAD601, so the edit should abandon that adduct; the packet does not distinguish a selectivity, metabolic, or reversibility objective.', '',changed='N-methylpropargylamine to gem-difluoro azaspiro[3.5]nonane',notes='B has four- and six-membered spiro rings, not azaspiroheptane. Warhead removal does not itself establish a direction conflict; no unreacted warhead is newly introduced in B.')
fix(325,'Two changes convert the acid to carboxamide and open the chiral pyrrolidine-containing linker into an acyclic aminoether, plausibly reducing charge to favour permeability. Neutralisation should spend A’s 2.77 Å LYS68 ion pair, while the deleted ring carbon packs against MET163; the new amide may accept hydrogen bonds but cannot preserve carboxylate ionic chemistry.', 'Reduce acid-associated charge to favour membrane passage.','physchem','',notes='LYS68 salt bridge belongs to O1, omitted from site_of_change; cite the real deleted linker carbon instead. Do not equate mapper deletion of carbonyl O with chemical loss of all acceptor capacity.')
out['P000325']['contacts_cited']=[{'ligand_atom':'C13','partner':'MET163.CE','distance_A':3.59,'fate':'spent'}]
fix(329,'Replacing one carbon of the piperazinylphenyl ring with nitrogen could favour aqueous solubility by lowering lipophilic burden and adding an acceptor. A’s replaced aryl carbon packs against TYR96, so pyridine formation changes that ring-edge chemistry; the carbon’s packing row provides no evidence for a new nitrogen hydrogen bond.', 'Lower lipophilic burden and add a ring acceptor to favour aqueous solubility.','physchem','')
fix(336,'Three regions change: the N-alkyl arm contracts to isobutyl, the benzyl ring gains two fluorines, and hydroxyindane opens to hydroxyethylphenyl. Ring opening could test a less constrained alcohol presentation toward ASP30, but a departing indane carbon packs against GLY48 in A; neither the new alcohol geometry nor fluorine contacts is measured.', 'Test a less constrained alcohol presentation toward ASP30.','pocket','ASP30')
fix(341,'Replacing ortho-isopropoxyphenyl with pyridyl removes an ether arm and adds a ring acceptor, plausibly favouring aqueous solubility through reduced hydrophobic burden. A’s ether oxygen has a 3.04 Å polar contact to TYR106, so simplification spends that recognition point; the differently placed pyridine nitrogen cannot be assigned the same contact.', 'Reduce hydrophobic burden to favour aqueous solubility.','physchem','')
# Pair-level rejection is separate from sentence quality.
reject={236:'Nucleotide sugar/phosphate mimic comparison lacks a defensible medicinal design context; retain the actual deoxygenation trade without manufacturing an aim.',278:'Simultaneous nucleobase and phosphate-bridge substrate comparison; not a positive medicinal analogue rationale from the available context.',298:'Nucleotide substrate/base swap without evidence for a medicinal design decision.',300:'Nucleobase choice plus phosphate-bridge and sugar changes lacks the missing nucleotide-recognition context needed for a medicinal rationale.',309:'Biochemical phosphorothioate/oxophosphate comparison; no defensible medicinal objective in the supplied direction.',314:'Natural pigment comparison, not a medicinal-chemistry analogue design example.'}
for n,why in reject.items():
 v=out['P'+str(n).zfill(6)];v['verdict']='REJECT';v['why']+=' '+why;v['intent']='';v['intent_source']='none';v['intent_kind']='';v['intent_target']='';v.pop('intent_kind_secondary',None)
# Explicit short intent audit, not a whole first sentence copied as a purpose.
for p,v in out.items():
 if v['intent_source']=='inferred' and v['verdict']=='ADOPT':
  s=v['reasoning'].split('.')[0];v['intent']=s
 v['notes']+=' Chair choice: '+D[p][0]+(' as written.' if v['verdict']=='ADOPT' else '; repaired or pair-level adjudication recorded in why.')
 if p=='P000233':v['notes']='Contract v10, body sha256 ef1dc3588630. '+v['notes']
 if p=='P000241':v['notes']+=' Chair MOVED convention: at_edit_site for kept relocated/mapped boundary atoms throughout; spent only for removed atoms or destroyed contact chemistry.'
# Private draft only. Final save occurs after review.
Path('chair_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('Draft pairs',len(out))
print('Words max',max(len(v['reasoning'].split()) for v in out.values()))
print('Verdicts', {x:sum(v['verdict']==x for v in out.values()) for x in ['ADOPT','REWRITE','REJECT']})
