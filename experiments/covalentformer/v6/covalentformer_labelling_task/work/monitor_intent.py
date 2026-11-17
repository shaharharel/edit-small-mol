#!/usr/bin/env python3
import fcntl,json,hashlib,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'work'
def locked():
    for name in ('runner.lock','retry.lock'):
        with (WORK/name).open('a+') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return True
            fcntl.flock(f,fcntl.LOCK_UN)
    return False

def main():
    with (WORK/'monitor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);last=-1;restarts=0
        while True:
            report={'updated_unix':time.time(),'monitor_pid':os.getpid(),'next_check_seconds':1800}
            try:
                for index,prefix in [('fixed_inputs.json',ROOT),('saved_outputs.json',ROOT)]:
                    p=WORK/index
                    for name,digest in (json.loads(p.read_text()) if p.exists() else {}).items():
                        source=prefix/name
                        if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen input/output changed: '+name)
                status=json.loads((WORK/'progress.json').read_text()) if (WORK/'progress.json').exists() else {}
                count=len(list((ROOT/'label_out').rglob('*.json')))
                if count>last:restarts=0
                report.update(saved_files=count,new_files_since_previous_check=max(0,count-last) if last>=0 else 0,runner_active=locked(),state=status.get('state'),active=status.get('active',[]))
                last=count
                finished=status.get('state') in ('complete','awaiting_deferred_cases')
                if finished:report['action']='pass_finished'
                elif not report['runner_active'] and restarts<3:
                    with (WORK/'runner_events.jsonl').open('a') as out,(WORK/'runner_stderr.log').open('a') as err:
                        p=subprocess.Popen([sys.executable,str(WORK/'run_intent.py')],stdout=out,stderr=err,start_new_session=True)
                    restarts+=1;report.update(action='runner_restarted',pid=p.pid)
                elif not report['runner_active']:report['action']='persistent_failure_requires_intervention'
                else:report['action']='monitoring'
            except Exception as error:report.update(action='preservation_audit_failed',error=str(error));finished=False
            with (WORK/'monitor_checks.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
            temp=WORK/'monitor_status.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(WORK/'monitor_status.json')
            if finished:return
            time.sleep(1800)
if __name__=='__main__':main()
