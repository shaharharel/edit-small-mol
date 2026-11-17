import csv,json,re
ids=json.load(open('pair_ids.json')); diffs=json.load(open('graph_diffs.json')); out={}
extra={
'P002649':['C15'], 'P002651':['C16'], 'P002659':['C22'], 'P002662':['N3'], 'P002667':['O24'], 'P002670':['F2'], 'P002680':['C17'], 'P002743':['O14'], 'P002761':['C17']}
notes={
'P002648':'Contract v10, body sha256 ef1dc3588630. Independent role B reading. ',
'P002649':'B replaces the whole decorated phenyl with thiophene. Bromine is uncertain and LYS12 is suspect; neither used as anchor. Stereo label changes, but heteroaryl replacement also changes CIP priorities; do not infer inversion from R/S alone. ',
'P002651':'MOVED convention throughout this file: use at_edit_site for kept relocated atoms, not spent. ',
'P002652':'site_of_change does not adequately describe the cyclopentyl urea to difluoroanilinoacetamide replacement. SMILES, not its pure-growth appearance, controls the description. Zinc rows are suspect; the head is a hydroxamate but those metal measurements are not used. ',
'P002654':'RDKit finds a new stereocentre in addition to the packet stereo warning; the existing centre has a CIP change beside the new methyl. Mapping alone cannot establish physical inversion. ',
'P002662':'N3 is a kept boundary atom; its donor/acceptor properties can change with pyrazole tautomerism. Zinc is a measured anchor here, never an intent target. ',
'P002663':'Mapper places growth on the pyridyl region as well as the tail, but the SMILES change is tail homologation plus N-methylation; the VAL572 anchor is neighboring mapped ring carbon, not a new tail contact. Heme is not an intent target. ',
'P002665':'Acyclic nucleoside mimic is chemically coherent as a synthesis simplification; no potency or actual synthetic history is inferred. ',
'P002668':'Sulfoxide introduces potentially stereogenic sulfur, unspecified in B; the packet does not flag this. ',
'P002669':'The covalent furan row and the intact furan SMILES are not a simple saturated-adduct to unreacted-warhead pair; no direction reversal inferred. CIP priorities change with the aryl replacement, so the packet R/S warning alone does not prove a physical inversion. ',
'P002671':'The piperazine centre is still potentially stereogenic but becomes unspecified, rather than chemically vanishing. site_of_change omits that specification change. ',
'P002673':'Both listed edit atoms are in NOTHING WITHIN 4.0 A; retained ionic anchor is therefore used. ',
'P002675':'Unsuitable as a positive medicinal design pair: phosphate activation and sugar chemistry are conflated; no templating or biochemical purpose supplied. Stereo R/S changes also follow different atom priorities when sulfur replaces carbon. ',
'P002678':'Two independent sites; stereochemical comparability of the substituted bicyclic centre is explicitly limited. ',
'P002683':'Both changed atoms and both boundary atoms have no close rows; retained covalent anchor used. VAL595 is a barred chain terminus. ',
'P002684':'site_of_change misses hydroxymethyl to stereodefined hydroxyethyl; this second change is present in both SMILES and RDKit. ',
'P002685':'Ring count/size from RDKit is six-membered on both sides; fluorinated cyclohexane becomes dimethyl tetrahydropyran. ',
'P002689':'The neighbouring alcohol centre becomes unspecified; do not mistake the flag for proof that a centre was destroyed. ',
'P002696':'Edited bridge atoms are uncontacted. Two added carbons enlarge the macrocycle and introduce two stereocentres; retained carbonyl anchor is predictive. ',
'P002704':'Every site_of_change atom lacks a close row, so an unchanged polar anchor is used. ',
'P002706':'Pyrazole hydrogen placement changes in the supplied SMILES, not included in site_of_change. Imidazole-like tautomer state is not measured; HIS160 polar contact wording avoids assuming it is invariant. Fluorination site is uncontacted. ',
'P002708':'Chlorine is ortho to sulfur in A, methyl meta in B: not a same-position Cl-to-methyl substitution. ',
'P002709':'Fluorinated allylic diphosphate can be a reaction-resistant substrate mimic; this inferred objective is chemical reactivity, not a measured turnover result. ',
'P002714':'No citable edit-site rows. The ether-to-NH exchange and ring contraction are separate chemical changes even without a multi-site flag. ',
'P002718':'Only contact on a deleted site is to chain-terminal VAL595; omitted. Retained CYS38 anchor used. ',
'P002721':'site_of_change omits the hydroxyethylphenyl-to-hydroxyindanyl cyclisation, an independent cap change. ',
'P002724':'Pyrrole-to-pyrazole changes tautomer preferences; the NH boundary contact is not claimed retained. ',
'P002726':'SMILES also reverses sulfonamide connectivity and changes its quinolinone attachment position; description is not limited to N-ethyl growth. ',
'P002728':'The alpha-carbon growth point has no close row; retained amide anchor used. ',
'P002732':'Four cap methyl deletions and independent spirocycle formation; this is not one matched-pair edit. ',
'P002733':'Listed edit atoms are uncontacted; retained amide anchor used. ',
'P002735':'All listed site atoms uncontacted; retained covalent anchor used. ',
'P002736':'Not a defensible positive medicinal design pair: long-chain fatty-acid substrate/coenzyme context supplies no medicinal aim. A acid SMILES omits the observed coenzyme thioester linkage; trust row for geometry and SMILES for chemistry. ',
'P002740':'Unsuitable positive medicinal design pair: base recognition depends on omitted template/context, with independent bridge chemistry and sugar stereochemical differences. No coherent single design intent assigned. ',
'P002744':'Actual added arm is ethyl(aminoethyl)amino; triazole/phenyl relationship is conserved despite alternative SMILES traversal. ',
'P002748':'S-to-C changes CIP priority at the adjacent centre; same displayed @ does not justify physical inversion from the changed R/S descriptor. ',
'P002750':'The N-substituent extension is accompanied by a pyridyl nitrogen regioisomer not described by site_of_change. No specific covalent target for the added fumarate is inferred. ',
'P002754':'Known defect 2: amidation neutralises the carboxyl oxygen carrying the LYS68 ion pair, but that oxygen is absent from site_of_change. Chemistry is spent, not retained; primary citation is the legal changed O1 neighbor, and the ionic chemistry is explained in prose. ',
'P002756':'A piperidine/piperidine spirocycle becomes cyclobutane/piperidine with warhead amide relocated onto aminomethyl; the two tetrahydropyran methyl deletions are independent. ',
'P002760':'The imidazole hydrogen representation changes too; do not infer a measured tautomer or donor/acceptor preservation from the SMILES. Phenyl deletion also removes an unspecified benzylic stereocentre. ',
'P002762':'Heme-coordination row is not needed to establish the local methyl edit and heme is not an intent target. '
}
for row in csv.reader(open('annotations.tsv'),delimiter='\t'):
 p,group,kind,atom,reason=row; t=open('packets/'+p+'.txt').read(); d=diffs[p]
 if p=='P002685': group=group.replace('cycloheptyl','cyclohexyl');reason=reason.replace('cycloheptyl','cyclohexyl')
 if p=='P002687': reason=reason.replace('sugar-free arm opening','chromanyl arm opening')
 if p=='P002667': reason=reason.replace('its SER508 polar anchor','its 2.65 Å SER508 polar anchor')
 # Sites are used as role guidance, not a chemical-diff substitute.
 sites=dict(re.findall(r'^\s+(\S+)\s+(CHANGED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY|MOVED)',t,re.M))
 rows={}
 for line in t.splitlines():
  m=re.match(r'^(\S+)\s+([A-Za-z]+)\s+(\S+\.\S+)\s+(\S+)\s+(\d+\.\d+)\s+.*?\| (.*)',line)
  if m: rows[m[1]]=(m[3],float(m[5]),m[6])
 contacts=[]
 for at in [atom]+extra.get(p,[]):
  partner,dist,typ=rows[at]; assert not any(z in typ for z in ['uncertain','SUSPECT','NOT citable'])
  fate='spent' if sites.get(at)=='CHANGED' else 'at_edit_site' if at in sites else 'retained'
  contacts.append(dict(ligand_atom=at,partner=partner,distance_A=dist,fate=fate))
 target=''
 if kind=='pocket':
  # Record only residues actually named as design destinations or local features in prose.
  first=reason.split('. ')[0]
  rs=re.findall(r'\b[A-Z]{3}\d+\b',first)
  if not rs: rs=re.findall(r'\b[A-Z]{3}\d+\b',reason)
  target='/'.join(dict.fromkeys(rs))
 graphnote='RDKit graph/MCS checked; formula '+d['formula'][0]+' -> '+d['formula'][1]+', MCS '+str(d['mcs'])+' heavy atoms; ring sizes '+str(d['rings'][0])+' -> '+str(d['rings'][1])+'.'
 out[p]=dict(pair_id=p,analogue_smiles=d['B'],reasoning=reason,changed_group=group,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=contacts,direction_conflict=False,notes=notes.get(p,'')+graphnote)
assert set(out)==set(ids)
json.dump(out,open('submission_draft.json','w'),indent=2,ensure_ascii=False)
print('Draft',len(out),'word range',min(len(v['reasoning'].split()) for v in out.values()),max(len(v['reasoning'].split()) for v in out.values()))
for p,v in out.items():
 for c in v['contacts_cited']:
  if c['fate']=='retained': print('retained',p,c)
