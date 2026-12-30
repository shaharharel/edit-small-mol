"""Pin common evaluation and evidence. No test inference or scoring in this command."""
import hashlib,json,subprocess,sys,re
from pathlib import Path
from preflight_release import freeze,root
from verify_methods import check
from sarsmith_eval.splits.sarsmith12k import validate_method_release,digest
def main():
 check()
 log=root/'regression2.log'
 result=re.search(r'(?m)^(\d+) passed, (\d+) skipped, .* in ',log.read_text())
 if not result or int(result[1])<1825:raise RuntimeError('regression run incomplete')
 cfg=freeze()
 cfg['protocol']='frozen'
 cfg['review_sha256']=digest(root/'eligibility.md')
 cfg['regression_sha256']=digest(log)
 cfg['integrity_review_passed']=True
 cfg['exposure_verified']=True
 cfg['frozen_methods']=['frequent','random','Mol2Mol','M0-Y','M0-HSY','DrugAssist','Qwen3-8B','MolOptAgent-7B','M1','M3','M5']
 cfg['method_gate']='Roster only. Each method needs separate frozen validation evidence. Global test access remains disabled.'
 cfg['decoding_policy']='Existing pinned method-native stochastic profiles, per-task token limits, per-query reproducible RNG. Requalify changes on validation only.'
 for m,e in cfg['verified_native'].items():validate_method_release(cfg,m,e)
 out=root/'protocol.json'
 with out.open('x') as f:json.dump(cfg,f,indent=2)
 print(digest(out))
if __name__=='__main__':main()
