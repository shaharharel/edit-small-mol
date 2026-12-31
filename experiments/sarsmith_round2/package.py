"""Assemble private reviewer materials locally. No weights."""
from pathlib import Path
import hashlib,subprocess,sys,shutil,json,zipfile
import pandas as pd
def git(*a):return subprocess.check_output(['git',*a])
o=Path(sys.argv[1])
rev=git('rev-parse','HEAD').decode().strip()
root=o/('R1-'+rev[:10]);root.mkdir(exist_ok=False)
(root/'revision.txt').write_text(rev)
(root/'source.patch').write_bytes(git('diff','--binary','e490cfd795badd796ce3d7b791df1bb616ebca87',rev,'--','src/sarsmith_model','tests/sarsmith_model','experiments/sarsmith_round2'))
for file in ['README.md','matrix.json']:shutil.copy(Path(__file__).parent/file,root)
for file in ['test.log','freeze.log','pairs.log','review.log','descriptor/critic.json']:shutil.copy(o/file,root)
for name in ['dataset','review']:shutil.copytree(o/name,root/name)
p=pd.read_json(o/'pairs.jsonl',lines=True)
for mode in ['C1','C2']:
 t=p[p['mode']==mode]
 u=pd.concat([t[t.reason=='accepted'].head(20),t[t.reason!='accepted'].head(10)]).sample(frac=1,random_state=20261222).reset_index(drop=True)
 u.to_csv(root/(mode+'_key.csv'))
 u[['X','G','H','S','Y','wrong']].to_csv(root/(mode+'_review.csv'))
shutil.copy(o/'pairs.jsonl',root)
(root/'requirements.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','list','--format=freeze']))
for h in 'ab':shutil.copy(o/'evidence'/h/'hashes',root/('weights-'+h+'.sha256'))
(root/'checksums.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root))+'\n' for p in sorted(root.rglob('*')) if p.is_file()))
with zipfile.ZipFile(str(root)+'.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in root.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(root))
print(root)
