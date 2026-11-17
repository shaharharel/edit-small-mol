import json,re
from pathlib import Path
D=json.loads(Path('chair_draft.json').read_text())
def fix(n,r,why,kind=None,target=None,source=None):
 p=f'P{3000+n:06d}';x=D[p];x.update(reasoning=r,verdict='REWRITE',why=why)
 if kind is not None:x['intent_kind']=kind
 if target is not None:x['intent_target']=target
 if source is not None:x['intent_source']=source
 if x['intent_source']=='none':x.update(intent_kind='',intent_target='',intent='')
 else:x['intent']=r.split('. ')[0]+('.' if '. ' in r else '')
 x['disagreement']+=' Chair resolution: '+why
fix(243,'Inserting methylene between the cyclopropane and hydroxyl plausibly increases donor flexibility to tune aqueous hydration without changing the main recognition scaffold. Both original local atoms have no contact within the cutoff in A; the remote tertiary alcohol’s 2.54 Å polar contact to GLN72.O is an anchor expected to survive.','labA’s non-pocket aim is better constrained than labB’s GLY58-directed extension inferred from an untouched ether; specify aqueous hydration.',kind='physchem',target='')
fix(249,'Replacing dimethoxyphenyl with thiophenyl plausibly removes methoxy O-dealkylation sites while reducing aromatic substituent size. A’s removed methoxy oxygen has a 3.58 Å polar contact to TYR106.OH, so this contraction spends a measured polar anchor; the new sulfur-containing ring has no measured evidence of restoring that recognition.','Both correctly identify the aryl exchange; the specific inferred objective is removal of methoxy metabolic sites, with no claim of net stability improvement.',kind='metabolism',target='')
fix(267,'Replacing the indanyl carboxamide substituent with phenylsulfonylethyl plausibly adds sulfone-mediated hydration to improve aqueous solubility while retaining an aromatic terminus. A’s removed indanyl carbon packs against TYR24, so opening the constrained ring trades that local shape for a flexible polar arm whose contacts are unmeasured.','Both identify the group exchange and avoid suspect metals; state solubility as the inferred objective rather than polarity itself.',kind='physchem',target='')
fix(270,'Replacing the ortho chlorine and fluorine with one ortho methoxy group also inverts the scaffold stereocentre, without a uniquely supported common aim. A’s fluorine packs against TYR39 and the aryl boundary against LEU111, so both local geometries may change; the uncertain chlorine row cannot establish what the incoming ether replaces.','Both identify the two halogens and stereoinversion; retuning polarity alone is insufficient to identify a specific objective.',source='none')
D['P003270']['contacts_cited']=json.loads(Path('label_out/raw/batch_0029_labA.json').read_text())['P003270']['contacts_cited']
fix(321,'Replacing ortho methyl with methoxy plausibly adds ether-mediated hydration to improve aqueous solubility while keeping a small substituent on the phenoxyacetamide. A’s removed methyl packs against PHE268, so the exchange trades that carbon-based footprint for a different bond geometry; no measured hydrogen bond can be assigned to the incoming oxygen.','Both correctly describe methyl-to-methoxy replacement and PHE268 packing; specify the aqueous-solubility objective.',kind='physchem',target='')
fix(326,'Replacing the gem-dimethyl anilino unit with a difluorocyclohexyl phenoxy unit plausibly removes an NH donor to favour permeability while constraining the distal scaffold. A’s usable edit-site contacts are absent or chain-terminal, so the unchanged chloroacetamide’s 2.89 Å hydrogen bond to ASN42.OD1 is an anchor the redesign should preserve.','labA’s donor-removal interpretation is more defensible than labB’s PRO167 pocket target; all local usable rows are absent or barred.',kind='physchem',target='')
fix(337,'Replacing the aryl tetrazole with chlorine and purine chlorine with fluorine plausibly reduces acidic ionisation to favour permeability while resizing two substituents. A’s removed tetrazole nitrogen packs against LEU380 and purine chlorine against ASN364, so the two-site simplification spends distinct local surfaces without measured compensation from either incoming halogen.','Both identify both substitutions; explicitly tie reduced tetrazole ionisation to permeability rather than treating fewer heteroatoms as an objective.',kind='physchem',target='')
for p,x in D.items():
 if x['verdict']!='ADOPT':
  x['disagreement']=re.sub(r'lab[AB] supplies the adopted reading; the other reading is compatible where it describes the same measured trade\.','Neither raw reading is adopted unchanged; the chair resolution below identifies which claims survive.',x['disagreement'])
 # Notes contain own audit; include useful caveats for B-adopted records whose raw notes followed RDKit.
 t=Path('packets',p+'.txt').read_text()
 flags=[s for s in t.splitlines() if s.startswith('***')]
 if flags:x['notes']+=' Packet flags considered: '+'; '.join(flags)+'.'
 # Mandatory boolean types, exact echoes, caps and sentence shape independent of supplied checkers.
 assert type(x['labellers_same_intent_target']) is bool and type(x['labellers_shared_prose_residue']) is bool
 assert x['pair_id']==p and x['analogue_smiles']==re.search(r'analogue SMILES: (.+)',t).group(1)
 assert len(x['reasoning'].split())<=70
 assert all(c['fate'] in ('spent','retained','at_edit_site') for c in x['contacts_cited'])
Path('chair_draft.json').write_text(json.dumps(D,ensure_ascii=False,indent=2)+'\n')
print('Ready:',len(D))
