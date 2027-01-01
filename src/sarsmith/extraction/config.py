import gzip,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
X=ROOT/'experiments/covalentformer'
SOURCE=X/'v9_3_1'
BUNDLE=X/'v9_3_final'
NAME='SARsmith-Extraction-v9.3'
DB=Path(os.getenv('SARSMITH_CHEMBL','~/.data/chembl/36/chembl_36.db')).expanduser().resolve()

def require(condition,message):
    if not condition: raise ValueError(message)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_bytes())

def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(json.dumps(value,sort_keys=True,indent=1,allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)

def frozen(name):return json.loads(gzip.decompress((HERE/name).read_bytes()))

def verify():
    manifest=read(HERE/'protocol.json')
    for f,h in manifest['sha256'].items():require(sha(ROOT/f)==h,'protocol drift: '+f)
    for f,h in read(HERE/'operations.json').items():require(sha(ROOT/f)==h,'operations drift: '+f)
    return sha(HERE/'protocol.json')

def execute(cwd,script,*args):
    # Do not inherit PYTHONPATH or create bytecode in either source tree.
    command=[sys.executable,'-B','-E','-s',str(script),*map(str,args)]
    if script.name=='ingest.py':
        # Historical export subprocess discovers its database under HOME.
        local=cwd/'home/.data/chembl/36/chembl_36.db'
        local.parent.mkdir(parents=True,exist_ok=True)
        local.symlink_to(DB)
    with (cwd/'pipeline.log').open('a') as log:
        try:subprocess.run(command,cwd=cwd,check=True,stdout=log,stderr=log,
                       env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':'','HOME':str(cwd/'home')})
        finally:
            if script.name=='ingest.py':local.unlink()
