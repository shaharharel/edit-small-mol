"""Refresh figures only after a completion receipt matches the locally mirrored history."""
import subprocess,time,json,traceback,sys,zipfile,os
from pathlib import Path
import pandas as pd
from completed_curves import render

def refresh(root):
    subprocess.run([sys.executable,str(Path(__file__).with_name('reconcile_completed.py')),str(root)],check=True,timeout=210)
    exp=root/'expansion17'
    out=root/'completed-curves'
    state=out/'rendered.json'
    rendered=json.loads(state.read_text()) if state.exists() else []
    reg=pd.read_csv(exp/"reconciled.csv").set_index('arm')
    for a in ('C1','C2','D2','D3','D4'):
        if a in rendered or a not in reg.index:continue
        if str(reg.loc[a,'training']).split('|')[0].lower() not in ('complete','completed'):continue
        remote=f"/private/chechik-lab/harelsh2/wave_1231/expansion17/{a.lower()}-r1/production/{a}/complete.json"
        done=json.loads(subprocess.check_output(['ssh','-oBatchMode=yes','harelsh2@slurm-login.lnx.biu.ac.il','cat',remote],timeout=45))
        logs=[json.loads(s) for s in (exp/(a+'.production.jsonl')).read_text().splitlines()]
        if done['step']!=reg.loc[a,'step'] or done['checkpoint']!=[e for e in logs if e['event']=='best'][-1]['sha256']:continue
        (exp/(a+'.confirmed.json')).write_text(json.dumps(done))
    ready=[a for a in ('C1','C2','D2','D3','D4') if (exp/(a+'.confirmed.json')).exists()]
    if state.exists() and ready==rendered:return
    render(root)
    assert all((out/(a+'.png')).exists() for a in ready)
    with zipfile.ZipFile(out/'Figures.tmp','w',zipfile.ZIP_DEFLATED) as archive:
        for p in out.iterdir():
            if p.suffix in ('.pdf','.csv','.png','.xlsx'): archive.write(p,p.name)
    os.replace(out/'Figures.tmp',out/'Figures.zip')
    state.write_text(json.dumps(ready))
    print(time.ctime(),'rendered A/B plus',ready,flush=True)
if __name__=='__main__':
    while True:
        try:refresh(Path(sys.argv[1]))
        except Exception:traceback.print_exc()
        time.sleep(300)
