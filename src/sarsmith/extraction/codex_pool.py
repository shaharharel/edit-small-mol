"""Roll native subscription-authenticated Codex workspaces through the same queue."""
import concurrent.futures,subprocess,os,time,threading,uuid,json
from types import SimpleNamespace
from .config import require,read,write,Path
from .cli import lock
from .native import handoff
from .accept20 import worker,MODEL

def pool(b,m):
    require(m['reader']=='gpt' and m['model']==MODEL,'wrong backend')
    status=subprocess.run(['codex','login','status'],capture_output=True,text=True,
                          env={k:v for k,v in os.environ.items() if k in ('HOME','PATH','USER')})
    require(status.returncode==0 and 'ChatGPT' in status.stdout+status.stderr,'sign in to Codex with ChatGPT')
    def lane():
        while True:
            a=SimpleNamespace(owner=uuid.uuid4().hex,action='claim',observed_model=None,evidence=None)
            with lock(b):job=handoff(b,m,a)
            if job['state']!='assigned':return
            a.token=job['token']
            ws=Path(job['workspace'])
            docs=sorted(p.stem for p in (ws/'tasks').glob('*.json'))
            a.action='heartbeat'
            with concurrent.futures.ThreadPoolExecutor(1) as inner:
                future=inner.submit(worker,b,a.token,dict(workspace=str(ws),docs=docs))
                while not future.done():
                    concurrent.futures.wait([future],timeout=min(300,m['lease_seconds']/3))
                    with lock(b):handoff(b,m,a)
                future.result()
            record=b/'ledger'/a.token
            session=read(record/'session.json')['thread_id']
            # Client transcript evidence, separate from the requested model.
            logs=list((Path.home()/'.codex/sessions').glob('????/??/??/*-'+session+'.jsonl'))
            if len(logs)==1:
                turns=[e['payload'] for e in map(json.loads,logs[0].open()) if e.get('type')=='turn_context']
                if turns and all(t.get('model')==MODEL for t in turns):
                    a.observed_model=MODEL
                    a.evidence='turn_context '+session
            a.action='collect'
            with lock(b):handoff(b,m,a)
    with concurrent.futures.ThreadPoolExecutor(m['workers']) as executor:
        jobs=[executor.submit(lane) for _ in range(m['workers'])]
        for j in concurrent.futures.as_completed(jobs):j.result()
