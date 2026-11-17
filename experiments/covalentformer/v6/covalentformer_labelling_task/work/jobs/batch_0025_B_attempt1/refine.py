from draft import *
add(2765,'Chlorophenoxyacetyl to 2,6-dichlorobenzoyl','pocket','LYS34','Replacing chlorophenoxyacetyl with 2,6-dichlorobenzoyl shortens and stiffens the pyrrolidine N-acyl arm, plausibly testing its presentation toward LYS34 while removing an ether and adding an ortho chlorine; A’s deleted linker methylene packs against LYS34, so the redesign trades measured local support rather than demonstrating preserved acyl geometry.','C19','LYS34.NZ',3.30,'spent','Molecular graph establishes acyl-arm shortening. O4 is mapped CHANGED despite persistence of carbonyl functionality; avoided assigning its contact to the deleted ether. Suspect MN202 excluded.')
add(2815,'Aryloxy to arylamino; cyclohexane to stereodefined dimethyltetrahydropyran','pocket','ILE219','Replacing the aryloxy linkage with arylamino and the cyclohexane with stereodefined dimethyltetrahydropyran plausibly controls conformation while adding donor/acceptor functionality; a deleted cyclohexane carbon packs against ILE219, so the redesign spends that local fit and requires a new polar presentation rather than demonstrating replacement hydrogen bonds.','C17','ILE219.CG1',3.90,'spent','Two sites plus new stereocentres; use real removed ring carbon rather than infer oxygen ownership from mapper.')
d['P002854']['contacts_cited'][0]['partner']='LYS122.CD'
d['P002846']['reasoning']=d['P002846']['reasoning'].replace('reproduces or improves','reproduces')
d['P002837']['reasoning']='Moving the terminal phenyl fluorine from para to meta plausibly tests its hydrophobic register along LEU714, where A’s fluorine packs; the nearby phenyl carbon also packs against MET641 and supplies a mapped audit anchor, but neither contact establishes the relocated fluorine’s new placement.'
d['P002837']['notes']='site_of_change misassigns fluorine relocation to C39/N35; F45 omitted. Actual F45–LEU714.CD2 packing is 3.25 Å; nearby mapped phenyl C39–MET641.SD anchor used without attributing that contact to fluorine.'
# Keep contact-chemistry loss despite an attachment role; contract explicitly permits spent.
d['P002805']['notes']+=' Spent on kept attachment nitrogen because N-methylation destroys NH donation (contract v10).'
d['P002825']['notes']+=' Spent on kept attachment nitrogen because ring closure destroys NH donation (contract v10).'
# Store graph checks in each independent record, without borrowing any interpretation.
x=json.load(open('diagnostics.json'))
for p,v in d.items():
 z=x[p]; note=f"RDKit graph/formula/ring/stereo comparison: {z['A']['formula']} -> {z['B']['formula']}; ring sizes {z['A']['rings']} -> {z['B']['rings']}; MCS {z['mcs']} heavy atoms"
 if z['timeout']:note+=' (time-limited lower bound; direct SMILES topology checked)'
 v['notes']=(v['notes']+' '+note+'.').strip()
save()
