import json,re
from pathlib import Path
ids=json.loads(Path('pair_ids.json').read_text());out={}
for line in Path('draft.tsv').read_text().splitlines():
 p,kind,target,c,changed,r,n=line.split('|');a,partner,d,f=c.split();t=Path('packets/'+p+'.txt').read_text()
 out[p]=dict(pair_id=p,analogue_smiles=re.search('analogue SMILES: (.+)',t)[1],reasoning=r,changed_group=changed,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=[dict(ligand_atom=a,partner=partner,distance_A=float(d),fate=f)],direction_conflict=False,notes=n.strip())
def upd(p,**kw):out['P00'+str(p)].update(kw)
def add(p,a,b,d,f):out['P00'+str(p)]['contacts_cited'].append(dict(ligand_atom=a,partner=b,distance_A=d,fate=f))
add(2879,'N08','ASP164.OD1',2.68,'retained')
add(2884,'O1','LYS68.NZ',2.77,'spent')
add(2916,'C2','CYS38.SG',1.82,'retained')
add(2923,'C15','LYS122.NZ',1.43,'retained')
add(2946,'O1','LYS68.NZ',2.87,'spent')
add(2957,'F30','GLY445.CA',3.07,'spent')
add(2978,'N02','ASP2960.OD2',2.90,'at_edit_site')
add(2979,'N31','ASP678.OD1',3.53,'at_edit_site')
for p in (2936,):out['P00'+str(p)]['contacts_cited'][0]['fate']='at_edit_site'
upd(2949,contacts_cited=[dict(ligand_atom="O2'",partner='ASN737.OD1',distance_A=3.09,fate='retained')],reasoning="Replacing cytosine with guanine enlarges the base and changes its donor/acceptor pattern, while B specifies two phosphate configurations. The unchanged sugar hydroxyl should preserve A's 3.09 Å polar contact to ASN737, but cofactor-dominated base contacts and missing nucleotide-recognition context prevent a defensible medicinal aim.",notes="Edited base-site rows are cofactor-only; neighboring sugar anchor used. No specific medicinal intent inferred; phosphate configurations specified rather than physical stereocentres created.")
upd(2939,changed_group='guanine to hypoxanthine and hypoxanthine to adenine at the two differently linked sugar ends',reasoning="Changing guanine to hypoxanthine at one end and hypoxanthine to adenine at the other alters both base recognition patterns. A's removed base oxygen has a 2.88 Å polar contact to SER366, but the simultaneous base changes make a specific medicinal objective indeterminate without the catalytic context.",notes="Two base changes, not a phosphate connectivity rearrangement when the differently connected sugar ends are kept fixed; mapper does not fully express this. No specific medicinal aim inferred.")
# Contacts whose chemistry changed despite mapper omission are intentionally not represented as retained.
for p in (2884,2946,2978,2979):out['P00'+str(p)]['notes']+=' Citation outside site_of_change records chemically perturbed or spent recognition; mapper membership cannot express this honestly.'
# Correct the primary aryl chloride substitution wording and add useful secondary objectives only when supported.
for p in ids:
 x=out[p];diff=json.loads(Path('/tmp/'+p+'.diff.json').read_text())
 x['notes'] += (' ' if x['notes'] else '')+'RDKit graph/MCS checked; formula '+ ' -> '.join(diff['formula'])+'; ring sizes '+str(diff['rings'][0])+' -> '+str(diff['rings'][1])+'.'
assert set(out)==set(ids) and len(out)==115
for p in ids:
 x=out[p];wc=len(x['reasoning'].split()); assert 0<wc<=70,(p,wc)
 # Validate exact packet row and basic citation roles before final save.
 t=Path('packets/'+p+'.txt').read_text()
 for c in x['contacts_cited']:
  pat=r'^'+re.escape(c['ligand_atom'])+r'\s+\S+\s+'+re.escape(c['partner'])+r'\s+\S+\s+([0-9.]+)'
  m=re.search(pat,t,re.M)
  assert m and abs(float(m[1])-c['distance_A'])<0.001,(p,c)
print('Prepared',len(out),'records; maximum words',max(len(x['reasoning'].split()) for x in out.values()))
Path('submission_draft.json').write_text(json.dumps({p:out[p] for p in ids},indent=2)+'\n')
