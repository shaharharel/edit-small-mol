import json,pathlib,re,sys
D=json.load(open('diagnostic_labels.json'))
def replace(p,a,b):
 assert a in D[p]['reasoning'],(p,a)
 D[p]['reasoning']=D[p]['reasoning'].replace(a,b)
replace('P002879',"ASP164 salt bridge",'2.68 Å ASP164 salt bridge')
replace('P002922','stereodefined hydroxymethyl-substituted piperidine framework','stereodefined methyl-substituted hydroxypiperidine')
D['P002922']['changed_group']='benzoxazole orientation reversal; dimethylmorpholine to methylhydroxypiperidine'
D['P002922']['notes']='Two-site edit, including two specified carbon stereocentres; hydroxyl is directly attached to piperidine. RDKit graph/MCS, formula, ring and stereo comparison completed.'
for p in ['P002937','P002962']:replace(p,'TYR572','ARG415')
D['P002937']['intent_target']='ARG415'
D['P002962']['intent_kind']='pocket';D['P002962']['intent_target']='ARG415'
replace('P002962','plausibly reduces cap bulk while preserving an amide acceptor and avoiding a free basic nitrogen','plausibly tests whether a compact cap can maintain recognition near ARG415 while preserving an amide acceptor')
D['P002956']['intent_kind']='pocket';D['P002956']['intent_target']='LEU568'
replace('P002956','plausibly reduces ring bulk and offers a different flexibility/polarity balance without changing the biphenyl scaffold','plausibly tests whether a smaller flexible arm can preserve nonpolar recognition near LEU568')
D['P002957']['intent_source']='none';D['P002957']['intent_kind']='';D['P002957']['intent_target']=''
D['P002957']['reasoning']="Deleting fluorine from both the quinazoline and phenyl rings retains the overall scaffold but removes two local packing elements. The removed fluorines pack against HIS411 and GLY445 in A, so both shape contributions are traded away; the packet does not identify a specific physicochemical or pocket objective that justifies assigning a design aim."
D['P002957']['notes']='No specific aim is supported beyond the dehalogenation itself. RDKit graph/MCS, formula, ring and stereo comparison completed.'
D['P002958']['intent_target']='ASN351'
replace('P002958','adds substrate-like recognition elements','adds polar recognition elements toward ASN351')
replace('P002965','around the anilino/carboxamide centre','around the PRO167 region')
replace('P002970','lowers halogen burden while retuning biphenyl torsion and nonpolar shape','reduces lipophilic halogen burden to favour solubility while retuning biphenyl torsion')
# Do not call a relocated donor or ionic anchor retained merely because mapper omitted it.
for p,a in [('P002974','N2'),('P002978','N02'),('P002979','N31')]:
 D[p]['contacts_cited']=[c for c in D[p]['contacts_cited'] if c['ligand_atom']!=a]
 D[p]['notes']+=' The polar contact is stated from its real A row but omitted from structured citations because the mapper omits the atom whose geometry changes; the legal neighboring anchor carries the edit.'
# Cite all separately discussed growth-boundary anchors.
D['P002890']['contacts_cited'].append(dict(ligand_atom='C25',partner='ILE84.CD1',distance_A=3.63,fate='at_edit_site')) if False else None
# Internal diagnostics use only this private draft and supplied packets.
sys.path.insert(0,'tools');import _intent_schema as S
s=S.load()
for p,r in D.items():
 assert len(s.sentences(r['reasoning']))<=2,(p,s.sentences(r['reasoning']))
 assert s.words(r['reasoning'])<=70,(p,s.words(r['reasoning']))
 assert r['analogue_smiles']==re.search('analogue SMILES: (.+)',pathlib.Path('packets',p+'.txt').read_text())[1]
 assert all(f in r for f in s.required),(p,s.required)
print('coverage',len(D),'words range',min(s.words(r['reasoning']) for r in D.values()),max(s.words(r['reasoning']) for r in D.values()))
pathlib.Path('diagnostic_labels.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
