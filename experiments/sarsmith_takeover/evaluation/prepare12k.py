"""Materialize a sealed configuration through the existing method and split registries."""
from register import *
from sarsmith_eval.splits.sarsmith12k import VERSION,freeze,validate_campaign
from sarsmith_eval.baselines.lm import adapters as lm
from dataclasses import asdict
out=R/VERSION
cfg=freeze(Path('data'),out)
cfg.update(generation_split='test',budget=20,prefixes=[1,2,5,10,20],inference_enabled=False,
           validation_role='diagnostics, early stopping and selection only',historical='E1Dev and E2Dev replay only',
           populations={'Test-Full':520,'Test-Clean':None},clean_policy='Mol2Mol only, descriptive mask excluding any directed or reverse published corpus pair across D, E or P. Report molecule and edit overlap separately. No regeneration.',
           scorer='sarsmith_eval.scoring.metrics.score_query',selection='pending',protocol='draft',seed=20261222,arms=[],
           gates=['seal in place','all model and decoding IDs pinned','validation-only truncation <=1%','no reference fields in inputs','complete ordered slots with failures charged','Test-Full comparisons only','analysis protocol frozen'],
           primary='D, E and P reported separately',intervals=dict(cluster='publication',replicates=10000,seed=20261227))
if (out/'exposure_totals.json').exists():
 e=json.loads((out/'exposure_totals.json').read_text())
 assert sha(out/'sealed_clean_ids.txt')==e['mask_sha256']
 cfg['populations']['Test-Clean']=e['clean'];cfg['mask_sha256']=e['mask_sha256']
methods={'DrugAssist':lm.DRUGASSIST,'ChemDFM-direct':lm.CHEMDFM_BASE,'ChemDFM-reasoning':lm.CHEMDFM_BASE,'Qwen3-8B':lm.QWEN3,'MolOptAgent-7B':lm.MOLOPT_SINGLE_TURN}
for k,m in zip('frequent random Mol2Mol DrugAssist ChemDFM-direct ChemDFM-reasoning Qwen3-8B MolOptAgent-7B M1 M3 M5'.split(),'rules rules parent direct direct autonomous direct direct direct autonomous autonomous'.split()):
 arm=dict(model=k,condition=m,attempts=10400,checkpoint=None,plans=10 if k in ('M3','M5') else None,products_per_plan=2 if k in ('M3','M5') else None,ready=False)
 if k in methods:
  v=methods[k]
  arm.update(method=v.method_id,checkpoint=v.checkpoint.revision,decode=asdict(v.decoding),prompt=v.prompt.version,
             readiness='GPU smoke failed, exit 74' if k in ['Qwen3-8B','MolOptAgent-7B'] else 'validate token limit')
  if k.startswith('ChemDFM'):
   arm.update(method='M0-Y' if m=='direct' else 'M0-HSY',prompt='sarsmith_model.tasks '+('M1' if m=='direct' else 'M2'),decode='match selected SARsmith decoder before release')
 elif k in ('frequent','random'):
  arm.update(method=k+'_edit',readiness='freeze train-only transform vocabulary',vocabulary_source=cfg['partitions']['train']['sha256'])
 elif k=='Mol2Mol':
  prior=Path('../REINVENT4/priors/mol2mol_mmp.prior')
  arm.update(method='mol2mol',checkpoint='REINVENT4/priors/mol2mol_mmp.prior',prior_sha256=sha(prior) if prior.exists() else None,readiness='confirm prior provenance and mask')
 else:arm.update(method=k,readiness='unavailable' if k=='M4' else 'checkpoint selection pending')
 arm['scorecards']=['Test-Full']+(['Test-Clean'] if k=='Mol2Mol' else [])
 if k=='M5':arm.update(hypotheses=5,strategies_per_hypothesis=2,components=['M5-H','M5-S','M5-M'])
 if k=='M3':arm.update(components=['M3-R','M3-M'])
 cfg['arms'].append(arm)
validate_campaign(cfg)
for p in (out/'campaign.json',Path('configs/sarsmith12k_v1.json')):p.write_text(json.dumps(cfg,indent=2)+'\n')
print('sealed',len(cfg['arms']),cfg['populations'])
