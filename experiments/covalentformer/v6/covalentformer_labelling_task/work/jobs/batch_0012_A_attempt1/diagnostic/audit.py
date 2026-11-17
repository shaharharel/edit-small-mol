import json,re,sys
from pathlib import Path
sys.path.insert(0,'tools')
import _intent_schema as S
D=json.load(open('diagnostic/draft.json')); ids=json.load(open('pair_ids.json')); sch=S.load()
assert set(D)==set(ids)
for p,v in D.items():
 t=Path('packets/'+p+'.txt').read_text(); sites={a:r for a,r in re.findall(r'^   (\S+)\s+(CHANGED|MOVED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY)',t,re.M)}
 assert v['pair_id']==p and v['analogue_smiles']==re.search('analogue SMILES: (.+)',t)[1]
 assert sch.words(v['reasoning'])<=70 and len(sch.sentences(v['reasoning']))<=2,(p,v['reasoning'])
 for c in v['contacts_cited']:
  a=c['ligand_atom']; f=c['fate'];
  if f=='retained' and a in sites: print('BAD retained',p,a)
  if f!='retained' and a not in sites: print('BAD site',p,a)
  row=re.search(r'^'+re.escape(a)+r'\s+\S+\s+(\S+)\s+\S+\s+([\d.]+).*$',t,re.M)
  if not row: print('NO ROW',p,a);continue
  if row[1]!=c['partner'] or float(row[2])!=c['distance_A']:print('DIFFERENT ROW',p,c,row[0])
  if 'uncertain' in row[0] or 'SUSPECT' in row[0]:print('UNCERTAIN',p,a)
  if f=='at_edit_site' and sites.get(a)=='CHANGED': print('BAD FATE',p,a)
 print(p,sch.words(v['reasoning']),v['changed_group'], '|',v['intent_kind'])
