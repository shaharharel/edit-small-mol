#!/usr/bin/env python3
"""One unchanged retry per missing blocked labeller, then only the ready chairs."""
import concurrent.futures,fcntl,json,os,subprocess,sys,time
import run_intent as r

def main():
    with (r.WORK/'retry.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        blocked={}
        for line in (r.WORK/'deferred_cases.jsonl').read_text().splitlines():
            row=json.loads(line);blocked[(row['batch'],row['role'])]=row
        pending=[key for key in blocked if not r.target(*key).exists()]
        report={'started_at':r.now(),'model':r.MODEL,'unchanged_retry':True,'requested':len(pending),'succeeded':[],'blocked_again':[],'technical_failures':[]}
        r.preserve()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            active={}
            while pending or active:
                while pending and len(active)<3:
                    batch,role=pending.pop(0);future=pool.submit(r.run_job,batch,role);active[future]=(batch,role)
                    r.event('deferred_retry_started',batch=batch,role=role,model=r.MODEL)
                status={'updated':r.now(),'pid':os.getpid(),'state':'retrying_deferred','scope':r.schema.scope(r.MAN),'model':r.MODEL,
                        'labeller_files':sum(r.target(b,l).exists() for b in r.MAN for l in r.LETTERS),
                        'chair_files':sum(r.target(b,'chair').exists() for b in r.MAN),
                        'finalized_pairs':sum(len(ids) for b,ids in r.MAN.items() if r.target(b,'chair').exists()),
                        'active':[{'batch':b,'role':v} for b,v in active.values()],
                        'pending_retries':len(pending),'retry_successes':len(report['succeeded']),'blocked_again':len(report['blocked_again'])}
                temp=r.WORK/'progress.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(r.WORK/'progress.json')
                done,_=concurrent.futures.wait(active,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    batch,role=active.pop(future)
                    try:
                        result=future.result();r.preserve();report['succeeded'].append({'batch':batch,'role':role});r.event('deferred_retry_saved',**result)
                    except r.ServiceStop as error:
                        report['blocked_again'].append({'batch':batch,'role':role,'reason':str(error)})
                        with (r.WORK/'deferred_cases.jsonl').open('a') as f:f.write(json.dumps({'time':r.now(),'batch':batch,'role':role,'model':r.MODEL,'reason':str(error),'attempt':'unchanged_retry'})+'\n')
                        r.event('deferred_retry_blocked',batch=batch,role=role,reason=str(error))
                    except Exception as error:
                        report['technical_failures'].append({'batch':batch,'role':role,'error':str(error)});r.event('deferred_retry_failed',batch=batch,role=role,reason=str(error))
        report['finished_at']=r.now();r.save_new(r.WORK/f'deferred_retry_report_{time.time_ns()}.json',report)
        r.preserve()
        return subprocess.call([r.PYTHON,str(r.WORK/'run_intent.py')])
if __name__=='__main__':raise SystemExit(main())
