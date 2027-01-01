"""Stage only. Never alter BIU ownership or run a GPU process."""
import json,subprocess,tarfile,tempfile,sys
from gate_queue import G, R, sha
from v20_dispatch import DEST,BASE
from wave_watch import gcp
D=BASE/'strict-v1'
root='/mnt/covfout/sarsmith/wave_1231'
def path(h,a):
    return ('/mnt/aigpu/be' if h=='a' else '/home/shaharh_quris_ai')+'/wave_1231/flex/'+a

def ssh(h,cmd):
    return ['gcloud','compute','ssh','ai-gpu-a100'+('-b' if h=='b' else ''),'--zone=us-central1-'+h,'--tunnel-through-iap','--command',cmd]

def stage(h,a):
    d=path(h,a)
    paths={'flex_gcp.sh':R/'flex_gcp.sh','validation20.py':R/'validation20.py'}
    if a=='B4':
        assert h=='b'
        sub='strict-v1/production/B4/'
        paths['strict_wave.py']=R/'strict_wave.py'
        paths[sub+'lineage.json']=D/'B4.json'
        meta=json.loads((D/'B4.json').read_text())
        for f in ['events.jsonl','best.pt','latest.pt']:
            paths[sub+f]=D/'archive'/a/f
            assert sha(paths[sub+f])==meta['hashes'][f]
        approved=json.loads((D/'archive'/a/'approved.json').read_text())
        for f,v in approved['encoders']['graph'].items():
            paths['input/graph/'+f]=BASE.parent/'graph'/f
            assert sha(paths['input/graph/'+f])==v
    else:
        for f in ('best.pt','complete.json'):paths['production/'+a+'/'+f]=G/a/f
        assert sha(G/a/'best.pt')==json.loads((G/a/'complete.json').read_text())['checkpoint']
        if a in ('A1','A6','A2','A3'):
            old='long-v3' if a in ('A2','A3') else 'validation20v2'
            src=DEST/a if old=='validation20v2' else DEST/old/a
            docs=list(src.glob('????????????????????????????????.json'))
            assert len(docs)==8
            for f in docs:paths[old+'/'+a+'/'+f.name]=f
    manifest=''.join(sha(p)+'  '+f+'\n' for f,p in paths.items())
    cmd=f'''set -e; mkdir -p {d}; cd {d}; test ! -e owner; test $(df -BG --output=avail .|tail -1|tr -dc 0-9) -ge {15 if a=="B4" else 5}
mkdir -p input; ln -sfn {root}/input/dataset input/dataset; ln -sfn {root}/input/approved.json input/approved.json
tar xf -; sha256sum -c files.sha256; touch ready'''
    with subprocess.Popen(ssh(h,cmd),stdin=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdin,mode='w|') as tar:
            for f,p in paths.items():tar.add(p,arcname=f,recursive=False)
            with tempfile.NamedTemporaryFile() as tmp:
                tmp.write(manifest.encode());tmp.flush();tar.add(tmp.name,arcname='files.sha256')
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError(a)
    (D/(h+'-'+a+'.staged')).write_text(manifest)
if __name__=='__main__':stage(*sys.argv[1:])
