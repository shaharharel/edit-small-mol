"""Extend the recorded QA with M1 once the ordinary production collector has scored it."""
from qa_generate import *
import subprocess,sys,time,fcntl
lock=(qa/'M1-watch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while 'M1' not in json.loads((F/'scored.json').read_text()):
 time.sleep(90)
s=F/'sealed/M1'
assert {p.stem for p in s.glob('*.json')}==set(qs)
with get_context('fork').Pool(3) as pool:
 results=pool.map(work,[('M1',q,s/(q+'.json')) for q in qs])
for idx,name in enumerate(['prefix','attempts']):
 src=qa/(name+'.jsonl');tmp=src.with_suffix('.m1tmp')
 with tmp.open('w') as out:
  for line in src.open():
   if json.loads(line)['model']!='M1':out.write(line)
  for result in results:
   for row in result[idx]:print(json.dumps(row),file=out)
 tmp.replace(src)
for script in ['qa_compare','qa_differences','qa_strata','qa_prompts','qa_book']:
 subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name(script+'.py'))],check=True)
print('M1 QA complete',flush=True)
