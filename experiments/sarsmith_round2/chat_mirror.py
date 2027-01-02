"""Read-only BIU mirror with append-only local evidence and Slurm recovery checks."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time
import traceback
from sarsmith_eval.io.chat_campaign import RUNS,grouped
from sarsmith_eval.io.evaluation import references,VALIDATION_SHA,sha

HOST='harelsh2@slurm-login.lnx.biu.ac.il'
REMOTE='/private/chechik-lab/harelsh2/wave_1231'
SSH='ssh -o BatchMode=yes -o ConnectTimeout=12'


def refresh(folder,run,job,refs):
    dest=folder/run.folder
    dest.mkdir(exist_ok=True)
    remote=f'{REMOTE}/{run.release}'
    subprocess.run(['rsync','-at','--ignore-existing','--include=*.json','--exclude=*',
                    '-e',SSH,f'{HOST}:{remote}/{run.folder}/',str(dest)+'/'],
                   check=True,timeout=180)
    grouped_files=grouped(dest,refs)
    queries=sum(len(a)==20 for a in grouped_files.values())
    count=sum(map(len,grouped_files.values()))
    source=f'{remote}/slurm-{job}.out'
    details=subprocess.check_output([*SSH.split(),HOST,
        f"sacct -XnP -j {job} --format=JobID,State,Elapsed,ExitCode,NodeList,Restarts; tail -c 2048 {source}"],
        timeout=60,text=True)
    jobline,_,tail=details.partition('\n')
    fields=jobline.split('|')
    if not fields or fields[0]!=str(job):
        raise ValueError(f'Unexpected scheduler response {jobline}')
    state=fields[1].split()[0]
    previous=folder/(run.folder+'.status.json')
    now=time.time()
    old=json.loads(previous.read_bytes()) if previous.exists() else {}
    last=old.get('last_change',now) if old.get('attempts')==count else now
    alert=None
    if state in ('FAILED','CANCELLED','OUT_OF_MEMORY','TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'):
        alert='Failed allocation, reconcile saved attempts before resubmission'
    elif state=='RUNNING' and now-last>900:
        alert='No new attempts for 15 minutes'
    elif state=='COMPLETED' and queries!=len(refs):
        alert='Incomplete mirror after completion'
    status=dict(model=run.model,job=job,timestamp=now,last_change=last,queries=queries,
        attempts=count,partial=count-queries*20,state=state,slurm=jobline,tail=tail,alert=alert)
    temp=previous.with_suffix('.tmp')
    temp.write_text(json.dumps(status,indent=2))
    temp.replace(previous)
    print(time.ctime(),run.model,job,state,queries,count,alert,flush=True)
    return queries==len(refs) and state=='COMPLETED'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,nargs=2,required=True,metavar=('QWEN','MOLOPT'))
    p.add_argument('--once',action='store_true')
    a=p.parse_args()
    target=a.root/'baselines-validation/chat-raw'
    target.mkdir(parents=True,exist_ok=True)
    lock=(target/'mirror.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    panel=a.root/'evaluation-v1/validation.jsonl'
    if sha(panel.read_bytes())!=VALIDATION_SHA:
        raise ValueError('Validation panel mismatch')
    refs=references(panel)
    active=dict(zip(RUNS,a.jobs))
    while active:
        for run,job in list(active.items()):
            try:
                if refresh(target,run,job,refs):
                    del active[run]
            except Exception:
                traceback.print_exc()
                if a.once:
                    raise
        if a.once:break
        if active:time.sleep(180)


if __name__=='__main__':
    main()
