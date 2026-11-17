import json,pathlib,re,sys,collections
sys.path.insert(0,'tools');import _intent_schema as S
x=json.load(open('diagnostics/chair_reviewed.json'));a=json.load(open('label_out/raw/batch_0006_labA.json'))
d=x['P000691'];oldnotes=d['notes']; d['reasoning']=a['P000691']['reasoning'];d['changed_group']='direct pyrazolyl linkage to aminopyrazolyl linkage; pyrazole carbon methyl addition';d['verdict']='ADOPT';d['intent']='Test a new donor presentation near ASP687 while changing ring orientation.'
d['why']="A correctly identifies NH insertion and pyrazole carbon methylation. B adds a spurious attachment relocation: computational contraction of B's linker NH and deletion of its carbon-bound methyl regenerates A's identical canonical graph."
d['disagreement']="Raw intent fields agree. A is correct about the two graph changes; B's extra claim of pyrazole attachment relocation is wrong, as deleting the two added groups and reconnecting the ring gives A exactly."
d['notes']=oldnotes[:oldnotes.index('Graph inspection')] if 'Graph inspection' in oldnotes else oldnotes
d['notes']+="Independent reverse-edit test: contracting B's nonaromatic linker NH to a direct bond and removing the new carbon-bound methyl reproduces A's canonical SMILES exactly; the attachment position is retained. "
# Clarify why honest mapper exceptions are kept in the final record.
x['P000646']['why']+=" The relevant N5 contact is outside the incomplete site map; its spent fate intentionally records risk to the original donor geometry and may be flagged by the checker."
x['P000620']['why']+=" O2C is outside the erroneous site list; the expected checker flag is retained rather than attributing the sugar edit to unchanged ribose."
# Verify only job packets, exact IDs/echoes and measured atom ownership, before final save.
ids=json.load(open('pair_ids.json'));assert list(x)==ids
sch=S.load();bad=[];warn=[]
for k,d in x.items():
 t=pathlib.Path('packets',k+'.txt').read_text()
 assert d['pair_id']==k and d['analogue_smiles']==re.search(r'^analogue SMILES: (.+)$',t,re.M).group(1)
 assert isinstance(d['labellers_same_intent_target'],bool) and isinstance(d['labellers_shared_prose_residue'],bool)
 if sch.words(d['reasoning'])>70 or len(sch.sentences(d['reasoning']))>2:bad.append((k,sch.words(d['reasoning']),sch.sentences(d['reasoning'])))
 rows={};last=None
 for line in t.splitlines():
  m=re.match(r'^(\S+)\s+(\S{1,2})\s+(\S+\.\S+)\s+(\S+)\s+([0-9.]+)\s+(\S+)\s*\|\s*(.*)$',line)
  if m:
   last=m[1];rows.setdefault(last,[]).append((m[3],float(m[5]),m[7]))
  else:
   m=re.match(r'^\s+(\S+\.\S+)\s+([0-9.]+)\s+(\S+)\s*\|\s*polar partner:\s*(.*)$',line)
   if m and last:rows[last].append((m[1],float(m[2]),m[4]))
 for c in d['contacts_cited']:
  hits=[r for r in rows.get(c['ligand_atom'],[]) if r[0]==c['partner'] and abs(r[1]-c['distance_A'])<.005]
  assert hits,(k,c)
  assert not any('uncertain' in h[2].lower() or 'SUSPECT' in h[2] for h in hits),(k,c)
  # Packing anchors in prose must carry no measured packing decimal.
  if any('packing' in h[2] or 'hydrophobic contact' in h[2] for h in hits):
   if f"{c['distance_A']:.2f}" in d['reasoning']:warn.append((k,'packing number'))
 assert d['intent_source'] in ['inferred','none']
 if d['intent_source']=='none':assert d['intent_kind']==d['intent_target']==d['intent']==''
 assert all(f in d for f in ['verdict','why','disagreement','notes','intent_kind','intent_target','intent'])
print('Preflight caps/shape:',bad or 'clear','packing decimals:',warn or 'clear')
assert not bad and not warn
print('Word counts:',min(sch.words(d['reasoning']) for d in x.values()),max(sch.words(d['reasoning']) for d in x.values()))
print('Verdicts:',dict(collections.Counter(d['verdict'] for d in x.values())))
print('Sources:',dict(collections.Counter(d['intent_source'] for d in x.values())))
print('Fates:',dict(collections.Counter(c['fate'] for d in x.values() for c in d['contacts_cited'])))
print('Input agreement:',sum(d['labellers_same_intent_target'] for d in x.values()),sum(d['labellers_shared_prose_residue'] for d in x.values()))
pathlib.Path('diagnostics/chair_final_candidate.json').write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
