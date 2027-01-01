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

def reader_runtime(reader):
    """Check the extraction runtime without changing the user's CLI or PATH."""
    import shutil
    from importlib.metadata import version
    spec=read(HERE/'execution.json')
    require(sys.version.split()[0]==spec['python'],'extraction Python version mismatch')
    for line in (HERE/'requirements.lock').read_text().splitlines():
        package,pin=line.split('==')
        require(version(package)==pin,'extraction dependency mismatch: '+package)
    profile=spec[reader]
    if reader=='gpt':
        require(subprocess.check_output(['node','--version'],text=True).strip()==profile['node'],'node version changed')
        root=Path.home()/'.local/share/sarsmith/codex-0.162.1/node_modules'
        exe=root/'.bin/codex'
        require(exe.resolve()==(root/'@openai/codex/bin/codex.js').resolve(),'unexpected Codex wrapper')
        for rel,digest in profile['files'].items():
            require((root/rel).is_file() and sha(root/rel)==digest,'install pinned extraction CLI per SARSMITH_EXTRACTION.md')
    else:
        require(shutil.which('claude'),'missing Claude Code')
        exe=Path(shutil.which('claude')).resolve()
        require(sha(exe)==profile['binary'],'Claude Code changed since verification; review runtime before dispatch')
    require(subprocess.check_output([str(exe),'--version'],text=True).strip()==profile['cli'],'CLI version mismatch')
    return str(exe)

def record_runtime(b,m):
    import platform
    reader=m['reader']
    exe=reader_runtime(reader)
    profile=read(HERE/'execution.json')[reader]
    require(m['model']==profile['model'],'unexpected reader model')
    data=dict(reader=reader,requested=profile,cli_path=exe,platform=platform.platform(),
              python=sys.version,protocol=sha(HERE/'protocol.json'),operations=sha(HERE/'operations.json'),
              assignments=sha(b/'manifest.json'),workers=m['workers'],attempts=m['attempts'])
    receipt=b/'execution.json'
    if not receipt.exists():write(receipt,data)
    require(read(receipt)==data,'execution environment drift; reconcile before resuming')
    return exe
