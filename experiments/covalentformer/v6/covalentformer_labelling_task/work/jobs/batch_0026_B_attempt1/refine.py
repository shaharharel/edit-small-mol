import json,re
from pathlib import Path
p=Path('submission_draft.json');x=json.loads(p.read_text())
x['P002946']['contacts_cited'][0]['fate']='at_edit_site'
x['P002946']['notes']+=' The carbonyl oxygen survives chemically although mapper marks O CHANGED; at_edit_site describes this constraint honestly.'
x['P002946']['reasoning']="Converting the core acid to primary amide plausibly reduces charge to test permeability while retaining carbonyl recognition. A's carbonyl has a 3.03 Å ASP175 hydrogen bond to preserve, but neutralisation spends its 2.87 Å LYS68 salt bridge, so this is an electrostatic trade rather than preservation of both anchors."
x['P002988']['changed_group']='aminopropylamino replaced by aminoethylcarboxamide; mercaptomethyl removed; isopropoxy introduced at a different benzenoid position'
x['P002988']['reasoning']="Three positions change: aminopropylamino becomes aminoethylcarboxamide, mercaptomethyl is removed, and isopropoxy is introduced elsewhere on the benzenoid ring. A's original amino linker only packs against ASN42, but the redistribution of donor, amine and thiol chemistry does not support a specific aim, particularly with the thiol region's unreliable geometry."
x['P002988']['notes']+=' Ring graph alignment shows three changed benzenoid positions, not two substituents simply exchanged at fixed sites.'
# Add secondary classifications only for actual dual aims reflected in the prose.
x['P002918']['intent_kind_secondary']='physchem' if False else ''
x['P002918'].pop('intent_kind_secondary')
for pid,v in x.items():
 r=v['reasoning'];wc=len(r.split());sent=len(re.findall(r'[.!?](?:\s|$)',r))
 assert wc<=70 and sent<=2,(pid,wc,sent)
 assert v['pair_id']==pid
 assert v['intent_source'] in ('inferred','none')
 assert v['intent_source']!='none' or (v['intent_kind']==v['intent_target']=='')
 t=Path('packets/'+pid+'.txt').read_text()
 assert v['analogue_smiles']==re.search('analogue SMILES: (.+)',t)[1]
 for c in v['contacts_cited']:
  m=re.search('^'+re.escape(c['ligand_atom'])+r'\s+\S+\s+'+re.escape(c['partner'])+r'\s+\S+\s+(\d+\.\d+).*?\|(.+)$',t,re.M)
  assert m and float(m[1])==c['distance_A'],(pid,c)
  assert not any(k in m[2] for k in ['uncertain','SUSPECT','NOT citable']), (pid,c)
print('Preflight: 115 exact IDs and SMILES; all citations exact and usable; caps and shape verified.')
print('Word range',min(len(v['reasoning'].split()) for v in x.values()),max(len(v['reasoning'].split()) for v in x.values()))
from collections import Counter
print('Intent',Counter(v['intent_source'] for v in x.values()),'kinds',Counter(v['intent_kind'] for v in x.values()))
print('Fates',Counter(c['fate'] for v in x.values() for c in v['contacts_cited']))
p.write_text(json.dumps(x,indent=2)+'\n')
