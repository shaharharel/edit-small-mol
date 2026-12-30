"""Verify the published reference mask, immutable assignment, source and validation evidence."""
import json,hashlib,sys,subprocess
from pathlib import Path
from sarsmith_eval.splits.sarsmith12k import digest,validate_campaign,VERSION
from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
from official import score
from sarsmith_eval.references.build import ReferenceSets
import e2dev_full_table as gen
from register import R
root=R.parent/'final'
d=Path('experiments/sarsmith_takeover')
def freeze():
 cfg=json.loads((R/VERSION/'campaign.json').read_text())
 validate_campaign(cfg)
 subprocess.run([sys.executable,'-B',str(d/'audit_split.py')],check=True)
 exposure=json.loads((R/VERSION/'exposure_totals.json').read_text())
 assert exposure['mask_sha256']==cfg['mask_sha256']==digest(R/VERSION/'sealed_clean_ids.txt')
 assert exposure['published_rows']==2287588 and exposure['universe']['P']['queries']['either']==92
 assert exposure['csv_sha256']==digest(R.parent/'campaign0959/train6319821.csv')
 assert digest(root/'test_XG.jsonl')=='c78de1ca0d2871d570768d37e97173d557826acc5ce5333064360f67836298ca'
 assert digest(root/'production/Complete_train.jsonl')=='8db4b7d020378bd21cbcf50cfc7e053db17c4170824ce4a775e8d22deefdb820'
 ck=Mol2MolAdapter().verify_prior()
 assert ck['matches']
 val=list(map(json.loads,(root/'extended/Complete_validation.jsonl').open()))
 frozen={}
 for m in ('frequent','random','Mol2Mol'):
  secs=[];n=0
  for x in map(json.loads,(root/'validation_inputs.jsonl').open()):
   q=x['query_id'];p=gen.canon(x['parent_smiles'])
   refs={gen.canon(r['product']) for r in val if r['parent_smiles']==x['parent_smiles'] and r['objective']==x['goal_text']}-{p}
   assert refs
   ref=ReferenceSets(q,p,paper_id='smoke',D=refs,E=refs,P=refs)
   doc=json.loads((root/'validation'/m/(q+'.json')).read_text())
   if m!='Mol2Mol':assert doc['checkpoint']==digest(root/'rules.json')
   else:assert doc['checkpoint']==Mol2MolAdapter().checkpoint_id
   results=list(score(m,q,doc,ref))
   assert [r['K'] for r in results]==[1,2,5,10,20]
   secs.append(doc['seconds']);n+=round(results[-1]['valid']*20)
  assert len(secs)==8 and n>0
  frozen[m]=dict(model=m,qualified=True,sealed=True,identity=ck['sha256'] if m=='Mol2Mol' else digest(root/'rules.json'),valid=n,slots=160,seconds=sum(secs))
 files=[p for name in ('src/sarsmith_eval','src/sarsmith_model','experiments/covalentformer/v9_3_1') for p in Path(name).rglob('*.py')]
 files+=[d/k for k in ('ordered.py','validate_lm.py','validate_chem.py','native.py','evaluation/official.py','evaluation/exposure12k.py')]
 cfg.update(code_hashes={str(p):digest(p) for p in sorted(files)},verified_native=frozen,
  scope_sha256=digest(root/'production/SHA256SUMS'),prior_panels=digest(root/'prior_panels.json'),
  extraction='parse_benchmark_product 12K v1 for language methods, native chemical outputs otherwise',
  slot_policy='Failures, duplicates and invalid products consume positions. One ordered K20 run.',
  test_diagnostics=['step zero','selected content minimum','last completed update'],
  comparisons='Test-Full paired by query, publication bootstrap 10000. Marginal intervals. Mol2Mol clean descriptive only.',
  selection='locked independently before scoring; no access to sealed predictions before all architecture selections',
  generation_protocol={'M3':'10 plans, two round-robin products','M5':'five H, two S per H, two Y per plan in progressive order'},
  reasoning='H and S draw denominators, unique texts, attempts separately. Checker abstentions separate. No series proxy.')
 return cfg
if __name__=='__main__':
 cfg=freeze()
 (root/'protocol_candidate.json').write_text(json.dumps(cfg,indent=2))
 print(cfg['verified_native'])
