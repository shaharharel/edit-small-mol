import json,re
from pathlib import Path
rows={}
for line in Path('draft_rows.tsv').read_text().splitlines():
 pid,group,kind,target,cts,reason=line.split('|')
 cc=[]
 for c in cts.split(';'):
  if c:
   a,p,d,f=c.split(',');cc.append(dict(ligand_atom=a,partner=p,distance_A=float(d),fate=f))
 rows[pid]=dict(pair_id=pid,analogue_smiles=re.search('analogue SMILES: (.*)',Path('packets/'+pid+'.txt').read_text())[1],reasoning=reason,changed_group=group,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=cc,direction_conflict=False,notes='')
notes={
'P002303':'Contract v10, body sha256 ef1dc3588630. Independently compared both SMILES with RDKit graph/MCS, formula, rings and stereochemistry for every pair. B also creates an unspecified stereocentre at the diazepane carboxamide-bearing carbon.',
'P002304':'MOVED convention: use at_edit_site for kept moved atoms throughout this file. The only modelled MOVED atom faces flagged terminal TYR293 and is barred; an unchanged nitrogen is cited instead. Primary versus secondary amine and linker length come from the actual SMILES.',
'P002311':'Three edit regions: core acid amidation, linker O-to-NH, and terminal aryl defluorination/carboxamide addition. The ion-pair oxygen is omitted from site_of_change; acid amidation destroys its ionic chemistry. Cited changed acid hydroxyl as legal anchor, with the additional salt-bridge consequence stated in prose.',
'P002313':'RDKit confirms aryl ether/methoxy substitution positions also change, beyond bridge extension and dihydroxylation. Ring atom mapping and symmetry do not prove motion.',
'P002315':'Mapper understates functional-group chemistry: hydroxymethyl/methyl branch is replaced by ester. Do not transfer the alcohol oxygen contact to ester or claim retained donor chemistry.',
'P002316':'REJECT recommendation: all A atoms explicitly have no contact within 4.0 Å; no legal measured contact exists to cite. Envelope only contains distant other-chain residues, and does not justify an intent target. Ring contraction and fluorination are real, but no pocket-anchored medicinal design reasoning can be recovered.',
'P002318':'Changed NH and both boundaries have no modelled contact within 4.0 Å. Terminal VAL595 contacts barred; remote unchanged amide supplies anchor.',
'P002325':'Both changed nitrogens and unflagged boundary atoms have no usable contact. Only contacting site boundary is on terminal VAL595 and is barred; used retained covalent atom.',
'P002326':'SMILES show cyclobutane-to-cyclopentane expansion, NH-to-O and aryl chlorination: three chemical decisions despite no multi-site flag.',
'P002328':'Actual SMILES describe chlorine relocation, although the mapper calls CL2 CHANGED. Spent denotes the old position, not deletion of elemental chlorine.',
'P002335':'Both edit-site atoms have no protein contact; retained aromatic packing supplies the only honest anchor.',
'P002336':'Actual SMILES give 3,4-to-2,5 chlorine pattern; mapper marks only one chlorine changed. Both positional vectors are disclosed; spent refers to original mapped chlorine placement.',
'P002337':'MCS map retains a guanidino nitrogen as boundary in the new flexible amine arm; it is not retained geometry. Incompatible donor typing and tautomer assumptions are not used to infer a hydrogen bond.',
'P002341':'Growth-point methyl is explicitly noncontacting; retained carbonyl chosen. Oxidative dealkylation effect is an aim, not a measured metabolic result.',
'P002342':'Attachment atom noncontacting; retained phosphonate ionic anchor used. PRO176 is in close envelope, aim only.',
'P002343':'REJECT recommendation: nucleotide base and phosphate-chain state change together, with no defensible medicinal design intent established. Specified phosphorus stereo is not assumed biologically meaningful. Metal is not used as intent target.',
'P002345':'Growth point noncontacting; uncertain CL01 row not used.',
'P002349':'MOVED ring-atom labels do not prove carboxyl oxygens are unchanged in geometry. Contact citation is a neighboring mapped ring anchor, not an acid oxygen measurement.',
'P002352':'Cap chemistry independently identified from SMILES; MCS mappings through amide atoms are not used to imply donor retention.',
'P002356':'SMILES show two arm replacements rather than pure growth. The core has a covalent CYS255 row but both molecules retain the chloroheteroaromatic core; no adduct-versus-unreacted-warhead reversal established.',
'P002358':'Inserted methylene is between carbonyl and cyclopentyl; attachment-point packing must not be assigned to it. Valid zinc contacts are not used as an intent target.',
'P002359':'SMILES confirm hydroxyl deletion and altered ring stereochemical presentation; the printed R-to-R inversion line is internally confusing and is not interpreted as identical geometry.',
'P002363':'SUSPECT/short MN202 geometry barred, while main chemical edit is distal N-acyl-arm redesign; no metal target claimed.',
'P002365':'New stereocentre is unspecified in B, independently identified by RDKit despite no stereo flag.',
'P002366':'Ring map does not make saturated oxazepane atoms equivalent in geometry to deleted phenyl atoms.',
'P002368':'All LYS12 contacts are suspect and excluded; other changed-site anchors remain usable.',
'P002372':'Edited central atoms are all noncontacting; retained remote indole anchor used. N-acylation removes original amide NH despite misleading conserved atom mapping.',
'P002379':'Both site atoms lack A-side contacts; retained tertiary-amine salt bridge cited. No new pyridyl contact asserted.',
'P002380':'Growth-point atom has only a near-heme-iron row, not an amino-acid contact. Heme is plainly central but barred as intent_target; used unedited protein packing and did not invent a hydrophobic growth consequence.',
'P002382':'Mapper omits methoxy demethylation atom ownership: O4 is physically the methoxy oxygen and its donor chemistry changes; spent records that chemistry despite site-list omission. Azepane is opened rather than simply contracted.',
'P002385':'Second-chain LEU178 contact is disclosed by MULTI-CHAIN flag; biological versus lattice role unknown.',
'P002386':'Homologation identified from graphs rather than treating mapped deleted branch methyl as a simple deletion.',
'P002390':'No usable site anchor except flagged terminal VAL595; retained warhead carbon used. Both molecules retain chloroacetamide, so no adduct/warhead direction conflict established.',
'P002392':'Annulation is coupled to methyl removal; metals not used as intent targets.',
'P002393':'Both chemical substitutions explicitly named. Changed stereochemical labels do not justify assuming an unchanged ribose conformation.',
'P002399':'Both independent arm changes checked from SMILES. All suspect manganese rows excluded; this limits reasoning about the central metal-binding motif.',
'P002400':'MOVED neighboring aryl carbons are legal anchors but do not measure the relocated iminosugar contacts.',
'P002402':'Low similarity does not itself establish corruption: both structures are coherent molecules. In addition to terminal replacement, hydroxymethyl changes imidazole position; mapper understates this.',
'P002407':'Chlorine relocation omitted as a changed halogen in site_of_change; neighboring moved ring anchors used, and deleted CF3 contacts cited directly.',
'P002410':'Two ring operations: opening spiro azetidine to aminomethyl and replacing six-membered O ring by five-membered carbocycle. Both terminal chloroacetamide and aryl chlorine remain.',
'P002412':'REJECT recommendation: nucleotide incorporation or reporter chemistry may motivate edit, but no reliable medicinal intent can be assigned from this pocket alone. Selenium is in the heteroaromatic substituent, not a phosphoroselenoate; do not conflate these.',
'P002416':'A SMILES has unreacted propargylamine but A geometry records its covalent FAD adduct. B removes propargylamine entirely, so no inversion to an unreacted warhead in B is established. FAD cited as actual covalent partner, not intent_target; suspect PHE103/TRP119 contacts excluded.'}
for p,n in notes.items():rows[p]['notes']=n
r=rows['P002307'];r.update(intent_source='none',intent_kind='',intent_target='',reasoning="Deleting the sugar's 3'-hydroxyl removes a stereocentre while retaining the cytosine base and monophosphate. The hydroxyl has only packing against TYR266 in A, so the edit spends that local polar surface rather than a demonstrated hydrogen bond; the packet does not establish a medicinal design aim for this altered nucleotide substrate.",notes='REJECT recommendation: nucleotide substrate modification with no established medicinal objective; do not infer permeability improvement for a monophosphate merely from hydroxyl deletion.')
r=rows['P002317'];r['changed_group']='Piperidine to hydroxycyclohexane';r['reasoning']=r['reasoning'].replace('hydroxycycloheptane enlarges the ring while removing','hydroxycyclohexane preserves ring size while removing')
r=rows['P002367'];r['changed_group']='Dimethylmorpholine to stereodefined hydroxymethyl-substituted piperidine'.replace('hydroxymethyl-substituted','hydroxy/methyl-substituted');r['reasoning']=r['reasoning'].replace('hydroxymethyl-substituted','hydroxy/methyl-substituted')
r=rows['P002382'];r['contacts_cited']=[dict(ligand_atom='N',partner='PRO82.O',distance_A=2.82,fate='retained')]
r['reasoning']='Opening the azepane sulfonamide to N,N-diethyl and demethylating the aryl methoxy to phenol jointly reduce size and restore a donor, plausibly changing hydration and flexibility. All mapped deleted atoms lack protein contacts in A, so the measurable constraint is expected preservation of the unchanged pyrrole NH hydrogen bond to PRO82 at 2.82 Å.'
r['notes']='Two actual edits confirmed by RDKit: azepane ring opening and methoxy demethylation. All listed deleted atoms and sulfonyl boundary lack protein contacts; used retained pyrrole NH anchor. The kept ether oxygen changes donor chemistry on demethylation, but its packing contact is not thereby destroyed.'
# Keep complete private draft for audit before the single final save.
Path('submission_draft.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
assert set(rows)==set(json.loads(Path('pair_ids.json').read_text()))
for p,r in rows.items():
 n=len(r['reasoning'].split())
 if n>70:print('CAP',p,n)
 t=Path('packets/'+p+'.txt').read_text()
 for c in r['contacts_cited']:
  if not re.search(r'^'+re.escape(c['ligand_atom'])+r'\s+\S+\s+'+re.escape(c['partner'])+r'\s+\S+\s+'+f"{c['distance_A']:.2f}",t,re.M):
   # continuation contact may not repeat ligand atom
   if not re.search(re.escape(c['partner'])+r'\s+'+f"{c['distance_A']:.2f}",t):print('ROW',p,c)
print('DRAFT',len(rows),'pairs; max words',max(len(r['reasoning'].split()) for r in rows.values()))
