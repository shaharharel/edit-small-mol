import json,re,sys
from pathlib import Path
sys.path.insert(0,'tools')
from check_contacts_against_evidence import read_evidence
from _intent_schema import load
sch=load(); diagnostics=json.loads(Path('molecular_diagnostics.json').read_text()); ids=json.loads(Path('pair_ids.json').read_text())
notes={
'P001153':'Contract v10, body sha256 ef1dc3588630. Sodium coordination is real but is not used as an intent target; the carbonyl also has the cited lysine polar-partner row.',
'P001156':'Mapper understates the edit: aromatic phenyl becomes saturated cyclohexyl in addition to CF3 removal. RDKit formula changes include hydrogenation.',
'P001157':'RDKit identifies a newly unspecified chroman stereocentre; gem-methyl symmetry makes the attachment identity arbitrary.',
'P001159':'SMILES show loss of the aniline N-methyl as well as sulfonamide-to-amide replacement; the new acetoxyacetyl group is not an observed contact.',
'P001165':'New bridgehead stereochemistry is unspecified in B.',
'P001167':'The mapper describes growth alone, but actual SMILES replace cyclohexyl with phenyl as well. Growth point has no row; retained core anchor used. Direction is only four days apart.',
'P001170':'Stereo inversion affects a carbon absent from site_of_change; its ARG13 packing is described in prose, and the legal retained carboxylate anchor is cited instead. Bromine row is uncertain.',
'P001173':'Aryl positions either side of the difluoro/sulfonamide axis are symmetry-related. Actual net change is piperidinyl to hydroxybutylamino; mapped head anchor is reported without assigning an added group its contact.',
'P001174':'Mapper does not list all atoms of the methoxy-to-phenol change. Listed edit atoms lack usable contact rows; retained carbonyl used.',
'P001177':'Changed atoms with contacts only face the flagged VAL595 chain terminus; no claim is built on that residue. The other changed atoms lack contacts.',
'P001187':'Both phosphonates are masked by two amino-acid ester amidates each: one prodrug strategy applied at two sites, not four independent pocket designs. Phosphonate magnesium coordination is not used as an intent target.',
'P001188':'A has a reported CYS255 covalent row although its supplied chemistry has no obvious matching electrophile; no reactive group is invented. Two linker/substituent edits are read from SMILES.',
'P001193':'Deleted pyrrolidine atoms have no contact rows. Metal-centered recognition is present but not used as an intent target; retained lysine salt bridge is used.',
'P001194':'The thiazole-to-piperazine methylene is deleted, not merely decorated; a stereodefined carboxamide is added on piperazine.',
'P001195':'Terminal aryl also carries meta methyl; the arm replacement includes this substituent and two newly specified stereocentres.',
'P001198':'RDKit confirms central aryl methyl-to-fluorine substitution. Heme coordination is not used as an intent target.',
'P001199':'SMILES show macrocycle linker expansion plus altered positions of aryl ethers/methoxy; site mapping alone understates the topology change.',
'P001202':'A is printed as aryl methyl yet carries a lysine covalent row, a chemistry/geometry inconsistency. No aldehyde is invented and no covalent-retention claim is used.',
'P001204':'Actual changes are benzylamino truncation and pyridyl-to-fluorophenyl replacement. MOVED convention for this file: kept moved atoms use at_edit_site, with no promise of retained geometry.',
'P001205':'A has a CYS255 covalent row despite no obvious corresponding electrophile in its SMILES; the reasoning does not invent a warhead.',
'P001211':'A has an unspecified benzylic centre; B specifies R. This is specification rather than chemical creation of the stereocentre.',
'P001212':'Only changed-site contact faces a chain terminus; others are unmodelled or have no contacts. Retained covalent anchor used.',
'P001214':'Two arm replacements include ether-to-sulfone, ether-to-thioether, and fluorine-to-chlorine. Suspect MN201 excluded; metal is not an intent target.',
'P001217':'Ring nitrogen deletion contracts a six-membered piperidine to five-membered cyclopentane; it is not a same-size carbon substitution.',
'P001218':'Mapper labels growth but actual molecule also replaces cyclopentyl with ethyl. The cited atom is only a local mapped boundary, not a contact assigned to the newly added arm.',
'P001219':'Actual positional isomer relocates methyl, despite mapper CHANGED terminology. Cited original methyl geometry is spent; heme is not an intent target.',
'P001220':'Mapper lists only methoxy deletion, omitting aromatic-to-saturated ring change. Retained amino anchor used because listed edit atoms lack rows.',
'P001221':'The naphthylpropionyl-to-aryloxyisobutyryl head change removes a stereocentre; no inference about author rationale or potency.',
'P001222':'Both sulfur substitutions are a nuclease-resistance design, not grounds for rejection merely because this is a cyclic nucleotide. New P configurations are specified.',
'P001223':'SMILES show three additions although packet groups only two transformations. CYS12-overlap/probable-link rows excluded, including C30; no covalent claim.',
'P001228':'RDKit identifies a new unspecified stereocentre absent from the packet stereo flags.',
'P001230':'Kept MOVED atom convention is at_edit_site throughout: original geometry is measured, its survival is not asserted.',
'P001232':'Phenol relocation and two debrominations are all described. Uncertain changed-site rows excluded; nearby legal polar-partner salt bridge used.',
'P001234':'Two topological changes despite no multi-transformation flag: linker methylene deletion and aryl methyl addition.',
'P001238':'Both defluorination and alkyl shortening accompany indanol inversion. Chain letters matter in this multichain active site; cited PRO81 and VAL82 rows are on chains A and B respectively.',
'P001239':'This nucleotide analogue permits a specific acidity/electronic-mimicry hypothesis, without asserting catalytic incorporation or template-dependent activity. Magnesium is not an intent target; neighboring retained ion pair used.',
'P001240':'The actual spiro carbocycle in A has four members. Separate head methylation creates specified centres; a symmetry-related central head centre is not fully specified.',
'P001242':'Primary amino group removal, carbon-to-ring-oxygen replacement, two methyl additions and anilino/aryloxy exchange are included in the head replacement. No usable listed edit-site row.',
'P001243':'Room-probe contradiction forbids an enclosure inference; no assertion of available room is made. Manganese-centered recognition remains chemically relevant but is not an intent target.',
'P001245':'The moved pyridine nitrogen itself is omitted from site_of_change. A legal neighboring MOVED ring-carbon anchor is used; the nitrogen-to-GLN478 row is incompatible, not a hydrogen bond.',
'P001247':'Actual graph inserts CH2-NH-C(O) between triazole and phenyl; not simple phenyl growth. Cited mapped boundary belongs to A only.',
'P001248':'Sulfoxide reduction destroys sulfur stereochemistry and spends the oxygen contact; carboxyphenyl growth is a second site.',
'P001251':'The pyrazole junction regiochemistry also changes with NH insertion and methyl addition; site_of_change does not clearly describe this as a multi-feature edit.',
'P001253':'Growth point contacts GLN59 on chain B. Multichain flag corroborates the interface but does not prove its biological relevance.',
'P001254':'REJECT candidate: RDKit confirms new 9- and 10-membered rings, ring N-N unsaturation and aromatic-ring loss, matching the known generated-topology defect. No defensible synthesis/design intent; B appears generated rather than made. Valid A-side anchor retained in a nonempty reasoning.',
'P001255':'Stereocentre genuinely inverts S to R. Suspect LYS12 contacts excluded.',
'P001257':'RDKit confirms aryl-to-thienyl replacement without a stereocentre inversion; no stereochemical claim inferred from reversed SMILES traversal.',
'P001260':'Actual rewiring moves both acyl connection roles, with spirocyclobutane growth; not simple two-atom chain extension.',
'P001262':'N-methylation occurs at a nitrogen in the no-contact list; retained heteroaromatic anchor is distinct from this amino nitrogen.',
'P001266':'Amino-bearing cyclohexyl carbon is replaced by a ring ether oxygen and the primary amine removed. All listed edit atoms lack usable rows.'}
result={}
for line in Path('draft_rows.tsv').read_text().splitlines():
 p,kind,target,group,cs,reason=line.split('\t')
 if p=='P001240':reason=reason.replace('spirocyclopentane','spirocyclobutane')
 if p=='P001173':reason=reason.replace('The departing saturated ring packs','A mapped head carbon packs')
 if p=='P001251':reason=reason.replace('Adding a pyrazole methyl and inserting NH between pyrazole and the fused core','Adding a pyrazole methyl and changing its junction regiochemistry with NH insertion')
 if p=='P001195':reason=reason.replace('hydroxyarylalkyl amide','hydroxy-methylarylalkyl amide')
 contacts=[]
 for c in cs.split(';'):
  atom,partner,dist,fate=c.split('|');contacts.append(dict(ligand_atom=atom,partner=partner,distance_A=float(dist),fate=fate))
 d=diagnostics[p]
 note=notes.get(p,'')
 note+=(' ' if note else '')+'RDKit independently checked graph/MCS, formula, rings and stereochemistry: '+d['statsA'][0]+' -> '+d['statsB'][0]+'.'
 result[p]=dict(pair_id=p,analogue_smiles=d['b'],reasoning=reason,changed_group=group,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=contacts,direction_conflict=False,notes=note)
assert set(result)==set(ids) and len(result)==115
bad=[]
for p,r in result.items():
 ev=read_evidence('packets/'+p+'.txt')[p]
 if sch.words(r['reasoning'])>70 or len(sch.sentences(r['reasoning']))>2:bad.append((p,'cap',sch.words(r['reasoning']),sch.sentences(r['reasoning'])))
 for c in r['contacts_cited']:
  rows=ev['rows'].get(c['ligand_atom'],[])
  if not any(a==c['partner'] and abs(float(b)-c['distance_A'])<.005 for a,b,t in rows):bad.append((p,'row',c))
  if c['fate']=='retained' and c['ligand_atom'] in ev['site']:bad.append((p,'retained site',c))
  if c['fate']!='retained' and c['ligand_atom'] not in ev['site']:bad.append((p,'non-site',c))
print('draft records',len(result),'words',min(sch.words(r['reasoning']) for r in result.values()),max(sch.words(r['reasoning']) for r in result.values()),'issues',bad)
if '--save' in sys.argv:
 assert not bad
 Path('label_out/raw').mkdir(parents=True,exist_ok=True)
 Path('label_out/raw/batch_0011_labA.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
