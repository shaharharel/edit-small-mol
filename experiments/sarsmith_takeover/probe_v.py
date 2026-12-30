import json,subprocess,shutil
from pathlib import Path
f=Path.home()/'sar1229'
run=f/'reuse/log'
print(json.dumps(dict(gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),
    available={p:round(shutil.disk_usage(p).free/2**30,2) for p in ['/dev/shm','/','/mnt/a3a']},
    queries=len(list((f/'validation/DrugAssist').glob('*.json'))),boot=Path('/run/sarsmith_once_1229').exists(),
    last=run.read_text(errors='replace').splitlines()[-1][-150:] if run.exists() and run.stat().st_size else None)))
