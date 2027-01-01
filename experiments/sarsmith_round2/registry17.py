"""Snapshot the 19-arm evidence into a single local register; no job mutations."""
import time,os,json,traceback,fcntl,datetime
import pandas as pd
from wave_watch import gcp,BASE as w
from v20_dispatch import DEST
out=w/'expansion17'
controls={'C1':'A5','C2':'A5','D1':'B3','D2':'B3','D3':'B3','D4':'B3','F1':'A1','F4':'A4','F5':'A5'}
def poll(h):
    remote='/mnt/aigpu/be/wave_1231' if h=='a' else '$HOME/wave_1231'
    names=['D1','D2','C1'] if h=='a' else ['C2','D3','D4']
    cmd=f'cd {remote}; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader; df -BG --output=avail .|tail -1; '
    for name in names:
        path='dev17/dev.log' if name=='D2' else ('qa-03/' if name.startswith('C') else 'qa-01/')+name+'.log'
        if name in ('D3','D4'):path=f'dev19-{name.lower()}a/{name}.log'
        cmd+=f'echo BEGIN-{name};if test -s {path};then grep "^{{" {path};tail -1 {path}|cut -c1-165;fi;'
    data=gcp(h,cmd).splitlines()
    print(time.ctime(),h,data[:2],flush=True)
    for n,a in enumerate(names):
        i=data.index('BEGIN-'+a)
        end=data.index('BEGIN-'+names[n+1]) if n+1<len(names) else len(data)
        if end<=i+1:continue
        lines=[l for l in data[i+1:end-1] if l.startswith("{") and l.endswith("}")]
        last=data[end-1]
        if not last.startswith('{'):print(a,last,flush=True)
        logs=[json.loads(l) for l in lines]
        if logs:
            path=out/(a+'.metrics.jsonl')
            tmp=path.with_suffix('.part')
            tmp.write_text('\n'.join(lines)+'\n')
            if not path.exists() or tmp.stat().st_size>=path.stat().st_size:os.replace(tmp,path)
    return [datetime.datetime.now(),h,*data[:2]]

def report(devices):
    arm=pd.read_csv(w/'status.csv').set_index('arm')
    best=pd.read_csv(w/'strict-v1/comparison.csv').set_index('arm')
    gen=pd.read_csv(DEST/'dispatch.csv').set_index('arm')
    scored=pd.read_excel(w/'Validation.xlsx',sheet_name='Registry').set_index('model')
    reg=[];curves=[];audits=[]
    for a in sorted(set(arm.index)|set(controls)):
        status=dict(arm=a,matched_control=controls.get(a),population='frozen' if a.startswith('F') else '12K' if a in ['A2','A3'] else 'Extended',budget=6160)
        if a in arm.index:
            status.update(training=arm.loc[a,'state'],step=arm.loc[a,'step'],best_query_Y=arm.loc[a,'best_query_y'],best_step=best.loc[a,'best'],training_job=arm.loc[a,'job'])
        else:
            status.update(training='adapter-free' if a.startswith('F') else 'development only')
            if a in ('C1','C2','D2','D3','D4') and (out/(a.lower()+'.job')).exists():
                status.update(training_job=(out/(a.lower()+'.job')).read_text().strip(),training='submitted, allocation unverified')
                try:
                    from wave_watch import biu
                    from v20_dispatch import V
                    job=status['training_job']
                    assert job.isdigit()
                    state=biu(f'sacct -XnP -j {job} -o State,NodeList,Elapsed | head -1').strip()
                    if state:status['training']=state
                    events=biu(f'cd {V}/../expansion17/{a.lower()}-r1; if test -s production/{a}/events.jsonl;then cat production/{a}/events.jsonl;fi')
                    if events:
                        updates=[json.loads(x) for x in events.splitlines() if x.endswith('}')]
                        status['step']=max(x.get('step',0) for x in updates)
                        bests=[x for x in updates if x['event']=='best']
                        if bests:status.update(best_step=bests[-1]['step'],best_query_Y=bests[-1]['score'])
                        for x in updates:
                            if x['event']=='train':
                                curves.append(dict(arm=a+' production',step=x['step'],lr=x['lr'],grad=x['grad_norm'],seconds=x['seconds'],peak=x['peak'],alignment=x['alignment_sum']/x['aligned'] if x['aligned'] else None,**x['content']))
                            if x['event']=='evaluation':
                                audits.append(dict(arm=a+' production',step=x['step'],**{k+'_'+m:v for k in ['diagnostic','common'] for m,v in dict(x[k]['loss'],query_y=x[k]['query_y']).items()}))
                        (out/(a+'.production.jsonl')).write_text(events)
                except Exception:traceback.print_exc()
            path=out/(a+'.metrics.jsonl')
            if path.exists():
                for line in path.read_text().splitlines():
                    e=json.loads(line)
                    if e['event']=='update':
                        status.update(development_step=e['step'])
                        curves.append(dict(arm=a,step=e['step'],lr=e['lr'],grad=e['grad_norm'],seconds=e['seconds'],peak=e['peak'],alignment=e['alignment_sum']/e['aligned'] if e['aligned'] else None,**e['content'],**e.get('paired',{})))
                    if e['event'] in ('initial','diagnostic'):
                        audits.append(dict(arm=a,step=e.get('step',0),**{k+'_'+m:v for k in ['fixed','validation'] for m,v in dict(e[k]['loss'],query_y=e[k]['query_y']).items()}))
        if a in gen.index:status.update(validation_job=gen.loc[a,'job'],pilot_inclusive=gen.loc[a,'files'])
        if a in scored.index:status.update(token_replayed=scored.loc[a,'verified'])
        status['panel_gate']=(DEST/'gates'/a/'verified').exists()
        reg.append(status)
    df=pd.DataFrame(reg)
    df.to_csv(out/'registry.csv',index=False)
    with pd.ExcelWriter(out/'Registry.tmp.xlsx',engine='xlsxwriter') as book:
        for sheet,d in [('Methods',df),('GPU',pd.DataFrame(devices,columns=['time','host','GPU, load, allocated and total MiB','free disk'])),('Development updates',pd.DataFrame(curves)),('Development diagnostics',pd.DataFrame(audits)),('Critic controls',pd.read_csv(out/'critic17.csv'))]:
            d.to_excel(book,index=False,sheet_name=sheet,freeze_panes=(1,1))
            book.sheets[sheet].set_column(0,max(0,len(d.columns)-1),19)
    os.replace(out/'Registry.tmp.xlsx',out/'Registry.xlsx')

if __name__=='__main__':
    lock=(out/'registry.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        devices=[]
        for h in 'ab':
            try:
                from qa_recovery import recover_qa
                recover_qa(h,out)
            except Exception:traceback.print_exc()
            try:devices.append(poll(h))
            except Exception:traceback.print_exc()
        try:report(devices)
        except Exception:traceback.print_exc()
        time.sleep(230)
