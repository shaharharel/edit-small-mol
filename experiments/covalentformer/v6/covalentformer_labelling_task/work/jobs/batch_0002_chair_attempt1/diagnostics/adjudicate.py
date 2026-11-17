import json,re,copy
from pathlib import Path
ids=json.load(open('pair_ids.json')); raw={l:json.load(open('label_out/raw/batch_0002_lab'+l+'.json')) for l in 'AB'}; rd=json.load(open('diagnostics/rdkit.json'))
# Independent page review: selected reading and pair-specific basis.
choices='''117 B Methoxy growth is an aim along GLU190, not polar recognition already measured on the new ether.
118 B Ring contraction constrains the ring but makes the exocyclic ether more adjustable; B is more precise than A about this distinction.
119 B Carbonyl reduction and N-isopropylation introduce a plausible basic solubility handle; both correctly distinguish packing from the poor nitrogen contact.
120 A Both edits and the removed amino nitrogen's LEU218 packing are correctly assigned; A avoids B's unsupported accessibility prediction.
121 A Both cage-growth aims are plausible; A includes both actual cap boundary anchors rather than only ARG489.
122 A Both distinguish the two additions and the A-side boundary; A states both measured ring-carbon anchors explicitly.
123 B Two sites are correctly disclosed; solubility from the new piperidine is a plausible objective and chlorine packing is the spent anchor.
124 A Both describe furazan annulation and dimethylamino addition; A is concise and correctly acknowledges the multichain packing.
125 A Both disclose the thienyl replacement and genuine inversion; A additionally captures the chlorine surface being removed.
126 A Both identify N-demethylation, sulfur-alkyl extension and fluorination; A provides both protein boundary anchors and does not make the cofactor an aim.
127 B B correctly avoids assuming a sugar epimerization from a mapping-dependent flag and anchors on an actually removed guanine carbon.
128 B B's TRP73 aim is better localized by the annulation boundary rows than A's PRO167 aim; neither new ring has measured contacts.
129 B Both identify ring/exocyclic-amine reorganization and new OH stereochemistry; the hydration objective is plausible and the linker owns the ASN267 contact.
130 B Both correctly spend the morpholine oxygen contact; B's ASN42/ILE168 aim is more local to this ring replacement than A's broader PRO167 choice.
131 B Both correctly describe a headgroup replacement, not azetidine growth alone; the original lactam NH is the ASN140 donor being spent.
132 A Both disclose demethylation plus trifluoromethylation; A cleanly distinguishes the deleted methyl from the fluorinated kept carbon.
133 A Both correctly spend the amide donor contact despite retention of the nitrogen atom; permeability is a plausible aim.
134 B Both recognize loss of a stereocentre and alcohol-to-ester chemistry; B's permeability hypothesis is more directly connected to donor removal than synthesis alone.
135 A Both support a TRP310 packing aim; A additionally makes the unspecified new stereocentre explicit without treating metal as intent_target.
136 A Both capture the sulfur/oxygen and chlorine/fluorine substitutions; sulfur oxidation is a plausible aim and both deleted atoms face ILE38.
137 B Both identify ring N replacement plus the aminoalkyl arm; B names its substitution correctly and does not invent an ionic partner.
138 B Both capture cap replacement and sulfur-linker reorganization; B avoids claiming that both CIP descriptor changes independently prove stereoinversion.
139 B Both support solubility from the new piperazine nitrogen and correctly assign the old ethyl packing to GLN85.
140 B Both identify fluorination of the dioxopyrimidine carbon; electronic and metabolic probing is plausible, with only the old carbon measured near SER144.
141 A Neither raw positional description is correct: the methyl changes from para to ortho relative to pyridyl, not either raw stated migration.
142 B Both correctly identify N-acetyl extension through sulfur to an ortho-carboxyphenyl group; only the acetyl carbon owns the A contact.
143 A Both identify methyl-to-chlorine substitution and plausible removal of a benzylic oxidation site; LEU901 packing is the cost.
144 A Both acknowledge inversion and replacement of isopropoxy with the two ortho halogens; A's ether-cleavage objective is chemically specific.
145 A Both support an aromatic-extension aim; A distinguishes the CF2 attachment carbon from the deleted fluorine and cites both actual owners.
146 A Both describe terminal trifluorination of N-ethyl correctly and avoid interpreting CYS220 packing as directional sulfur recognition.
147 B B's abstention is better supported than A's assigned pocket target: base electronics may be tested, but a specific design objective is not established.
148 B Both recognize loss of the original GLU1820 salt bridge; B's presentation aim at that acidic region is anchored more specifically than A's solubility-only reading.
149 A Both support broader aromatic packing; A distinguishes the deleted vinyl carbon and retained benzylic growth boundary.
150 A Both capture cap replacement and stereocentre removal; A includes actual fluorine anchors at both TYR580 and ARG489.
151 B Both correctly use the neighboring TYR84 boundary rather than invent protein recognition on the cofactor-facing replaced carbon.
152 B Both support a GLY216-facing methoxy exploration; B correctly keeps ether contribution prospective.
153 A Both describe ethoxy to thiazolylmethoxy; the terminal methyl owns the TRP683 packing and no heteroatom gain is measured.
154 B Both support a polarity/flexibility experiment and avoid the suspect manganese rows; B describes a specific solubility hypothesis.
155 A Both identify sugar methylation and sulfamide NH-to-O exchange; donor/polarity tuning is supported more directly than B's specific cleavage-resistance proposal.
156 A Both capture the two ortho bromine deletions and exclude the uncertain bromine; A supplies the specific solubility objective lacking in B's property-only phrasing.
157 B Both disclose ring replacement and tether homologation; B makes the solubility objective explicit without predicting new cysteine geometry.
158 B Both aims are plausible; B uses the local LYS122 packing vector, while A favors metabolic blocking without evidence to distinguish it.
159 B Both use the original phenyl growth carbon correctly and keep distal nitrile recognition prospective.
160 B Both support replacing bromine by a three-dimensional packing group along GLU435; neither credits cyclopropyl with measured contact.
161 B Both describe branch shortening and creation of a specified centre; B ties the shape experiment directly to the measured chain-B ILE50 contact.
162 A Both are plausible; deletion of the benzyl carbon supports A's specific soft-spot-removal objective, while LEU418 packing is still spent.
163 B Both disclose the two distant ring changes; B gives a specific ASP377 polar-recognition aim rather than generic hydration alone.
164 B Both recognize the methyl-to-OH replacement; B's soft-spot hypothesis is specific, but its secondary polar aim needs an explicit target audit.
165 B Both correctly describe neutralization and donor change; polar language is appropriate because the acid/backbone typing is state-dependent.
166 B Both correctly identify cyclohexane-to-cyclopropane and NH-to-O changes; B makes the permeability aim explicit.
167 B Both support testing a smaller GLU435-facing packing substituent without asserting retention of the bromine contact.
168 B Both identify chlorine-to-ester replacement; B keeps proposed THR245 hydrogen bonding explicitly prospective.
169 A Both identify two distant edits; A's ARG415 target is supported by the actual aryl growth boundary, whereas B prioritizes ionization.
170 A Both correctly spend the primary-amine salt bridge and distinguish the less basic aniline from the original benzylamine.
171 B B correctly finds the additional para-to-meta amide/biaryl relationship change omitted by A.
172 B Both support abstention and identify base and sugar changes; this substrate-base swap lacks the templating context needed for a design interpretation.
173 B Both use retained anchors because neither edit atom contacts protein; B gives an explicit solubility aim and a correctly qualified core polar contact.
174 A Both disclose ethyl deletion and both chlorine deletions; the specific solubility aim needs to be made explicit rather than only lowering lipophilic burden.
175 A Both recognize bromophenyl-to-pyridyl substitution; A includes both changed-site surfaces, but a specific physicochemical aim should replace generic hydration.
176 A Both see fluorine deletion plus chlorine relocation; A also preserves the omitted moved chlorine's measured packing in prose and notes the mapper gap.
177 A A's abstention avoids overstating an uncertain unified purpose for alkene relocation and ester elaboration; both recognize the HIS887 donor is moved.
178 B Both support a LEU45-facing polarizable packing aim; B avoids adding an unnecessary metabolic explanation.
179 A Both capture inversion and heteroaryl replacement; A includes both deleted halogen surfaces, but the solubility/permeability objective needs a specific formulation.
180 B Both correctly assign CYS4 proximity to the kept carbon and treat fluorinated growth as an experiment rather than cysteine chemistry.
181 B Both are plausible; B's local ILE291 enlargement aim is directly anchored, whereas metabolism is an alternative inference rather than a measured result.
182 B Both support an additional hydroxyl directed toward SER135 and correctly avoid transferring the carbon's contact to it.
183 B B's honest abstention is preferable to A's specific SER378 aim on a extensively remapped heterocycle; the donor pattern still must be disclosed accurately.
184 B Both alternatives are plausible; B names the GLU475 polar-recognition experiment rather than relying solely on removal of an N-dealkylation site.
185 B No edited atom contacts protein; B's physicochemical hypothesis is preferable to A's weakly localized TYR268 aim.
186 A Both identify the N-acetylpiperazine arm; A's partial-basicity wording is preferable to an unqualified basic solubility handle.
187 B Both correctly recognize carbonyl reduction and lack of an ALA233 hydrogen bond; B's solubility objective is explicit.
188 B Both describe the same nitrogen scan and correctly spend a VAL53 packing surface rather than a hydrogen bond.
189 B Both appropriately warn that the new secondary alcohol centre can perturb the neighboring polar contact; their oxidation claim needs correction.
190 A Both support aromatic growth; A keeps the aim at the directly measured THR212 face rather than extending the audit target unnecessarily.
191 B Both aims are possible; the cyclic urea supports B's local polar-recognition exploration, anchored on the deleted methoxy oxygen's packing.
192 B Both disclose thiophene fusion reorganization in addition to propyl deletion; B assigns the packing-shape experiment to MET452.
193 B B correctly identifies the chemically changed kept oxygen as the local boundary; A's retained fate is inappropriate for that changed donor chemistry.
194 B Both capture the heteroaryl contraction; a specific solubility objective is needed instead of generic polarity tuning.
195 A Both identify ring expansion, O-demethylation and a new stereocentre; A avoids treating metabolic resistance as the established purpose.
196 B Both correctly describe indole-to-naphthalene donor removal; B uses a specific permeability aim rather than an unsupported desolvation explanation.
197 B Both describe one coherent amidation despite the large atom delta; B correctly keeps benzyl accommodation unmeasured.
198 A Both capture the large ring contraction; the physicochemical purpose needs a specific solubility hypothesis instead of size reduction alone.
199 A Both disclose the two-site redesign and carbonyl relocation; A avoids raw atom identifiers in prose, but needs a specific physicochemical objective.
200 B Both identify the aminocyclohexyl-to-ether-ring replacement plus aryl chlorination; B makes the permeability hypothesis explicit.
201 B Both acknowledge uncontacted edited chain atoms; B avoids the chemically mis-typed indole NH acceptor and anchors on the ether's polar approach.
202 A Both use the replaced carbon's ARG188 packing; A explicitly notes that backbone oxygen cannot donate to a pyridyl acceptor, but needs a specific solubility aim.
203 A Both correctly use the neighboring kept methylene because the replaced ring carbon has no contact.
204 A Both identify methylene insertion and the GLN256 donor constraint; A cites the moved ring carbon as well as the kept nitrogen.
205 B Both correctly describe aryl fluorination as prospective metabolic blocking and cite the original VAL53-facing carbon only.
206 A A correctly identifies that bromine deletion and methoxy addition occur at different positions; B incorrectly describes a single-site replacement.
207 A Both identify a metal-head exchange; A uses the chemically defensible hydroxamate oxygen coordination instead of emphasizing B's unusual nitrogen coordination assignment.
208 B Both disclose the pendant-ring replacement and tautomer depiction; B's permeability hypothesis is plausible and the LYS129 polar anchor belongs to the removed carbonyl.
209 B Both correctly describe the appended carboxyphenyl arm as an ARG415-directed aim, not an observed ion pair.
210 B Both correctly avoid terminal-residue anchors; the local pocket direction is too weak to prefer B's LEU218 aim or A's ARG41 aim confidently.
211 A A's abstention is preferable to B's GLU82 aim because the added carbonyl and base tautomer do not establish a specific design objective.
212 B Both recognize homologation and unspecified rather than destroyed chirality; neither raw prose actually names a defensible polar aim, so repair it explicitly.
213 B Both describe acylation and a perturbed amino donor; B's physicochemical objective is more direct than A's generic metabolic masking.
214 B B correctly includes secondary-to-tertiary chloroacetamide formation omitted in A's prose; both local packing anchors are valid.
215 A Both correctly identify methyl-to-nitrile bond-order chemistry hidden by the growth role; A avoids asserting physical atom identity beyond the mapping.
216 B Both describe two methyl additions and a TYR98 packing aim; B avoids A's claim that both positions are ortho to the thiazole junction.
217 B Both recognize both distant changes, including amino relocation; B's tail anchor belongs to the actual deleted alkyl carbon.
218 A Both describe ring expansion and methylene insertion; A captures both the original ring packing and the amino donor constraint.
219 A Both correctly spend phenol donor chemistry despite retaining oxygen; conjugative-metabolism blocking is a specific plausible aim.
220 B Both correctly identify a generated ring-closure artifact; no medicinal explanation can repair this pair.
221 A Both support a HIS49/MET635-directed cap experiment; A includes both removed-site packing anchors without inventing polar contacts.
222 A Both disclose linker and ring contractions; A states that the uncontacted ring oxygen cannot supply a local measured consequence.
223 A Both capture both cap regions; A explicitly counts the three chemical decisions rather than hiding heteroatom replacement inside a broad cap label.
224 A Both incorrectly imply donor removal from primary-to-secondary amide methylation; one donor remains, so rewrite the purpose as amide presentation and permeability testing.
225 B Both identify the ring replacement and avoid the uncertain bromine; B's TYR106 acceptor-presentation aim is more specific than generic polarity.
226 A Both correctly assign the SER508 contact to the original ring carbon; metabolic blocking and acid-arm geometry are plausible aims only.
227 B Both identify the ring-oxygen-to-exocyclic-ether redesign; B clearly distinguishes acceptor relocation from an established LEU218 hydrogen bond.
228 B Both use a retained nearby carbonyl anchor because mapped attachment atoms are uncontacted; the specific direction of ring growth is not established confidently.
229 B Both capture alcohol-to-carboxymethyl elaboration and correctly avoid interpreting CIP changes as physical inversions.
230 B Both correctly identify ring/linker change and spend the GLU93 salt bridge; permeability is a coherent alternative to preserving charge recognition.
231 A Both identify the acidic bioisostere; the stability objective should be narrowed to avoiding carboxylate conjugation rather than generic metabolic handling.
232 B Both correctly describe enlargement at both halogen positions and use the actual chlorine packing rows as spent anchors.'''
out={}
for line in choices.splitlines():
 n,l,why=line.split(' ',2); p='P'+n.zfill(6); a,b=raw['A'][p],raw['B'][p]; r=copy.deepcopy(raw[l][p]); r.pop('why',None)
 r.update(verdict='ADOPT',intent=r['reasoning'].split('. ')[0],why=why,disagreement=f"A: {a.get('intent_kind','') or 'none'} [{a.get('intent_target','')}]; B: {b.get('intent_kind','') or 'none'} [{b.get('intent_target','')}]. {why} Selected {l}.")
 residues=lambda s:set(re.findall(r'\b[A-Z]{3}\d+\b',s))
 r['labellers_same_intent_target']=residues(a.get('intent_target',''))==residues(b.get('intent_target',''))
 r['labellers_shared_prose_residue']=bool(residues(a['reasoning'])&residues(b['reasoning']))
 v=rd[p]; r['notes']=f"Independent RDKit: {' -> '.join(v['formula'])}; ring sizes {[sorted(map(len,x)) for x in v['rings']]}; chiral centres {v['stereo']}; ring-constrained MCS {v['mcs_atoms']} atoms"+(' (timed out; not guaranteed maximal).' if v['mcs_canceled'] else '.')
 out[p]=r
assert list(out)==ids
Path('diagnostics/chair_draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
