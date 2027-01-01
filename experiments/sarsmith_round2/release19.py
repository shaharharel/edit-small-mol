"""One owner. Never infer on test. Separate per-arm exception boundaries."""
from d2_release import local, paths, gcp, stage, submit, sha
from pathlib import Path
import json,time,math,traceback,fcntl
from rdkit import Chem

def read_events(text):
    return [json.loads(s) for s in text.splitlines() if s.startswith('{')]

def evidence(name,dev,audit):
    def sel(rows,event):return [r for r in rows if r['event']==event]
    b=read_events((local/'B3-dev.metrics.jsonl').read_text())
    u=sel(dev,'update')
    assert len(u)==112 and [r['exposure'] for r in u]==[r['exposure'] for r in sel(b,'update')]
    assert all(math.isfinite(t['grad_norm']) and t['grad_norm']>0 for t in u)
    restores=sel(dev,'restored')
    assert [r['step'] for r in restores]==[12,37,62,87,112]
    assert restores[-1]['sha']==sel(audit,'verified')[0]['checkpoint']
    for target in ['fixed','validation']:
        assert sel(dev,'diagnostic')[-1][target]['query_y']<sel(dev,'initial')[0][target]['query_y']
    gen=sel(dev,'generated')
    assert len(gen)==3 and max(x['length'] for x in gen)==743
    for case in gen:
        attempts=case['attempts']
        assert len(attempts)==2 and any(a['status']=='ok' and Chem.MolFromSmiles(a['product_smiles_raw']) for a in attempts)
    info=dict(checkpoint=restores[-1]['sha'],dev_updates=len(u),peak=max(t['peak'] for t in u))
    if name=='D3':
        gradients=sel(dev,'contrast_only_grad')
        assert len(gradients)==3 and all(min(g['head.'],g['lora_'])>0 for g in gradients)
        assert all(t['contrastive']['negative_count']==128 for t in u if t['aligned'])
        final,=sel(audit,'retrieval')
        assert final['queries']==308 and final['records']==1124 and final['variance']>0
        assert final['contrastive']['negative_count']==128 and math.isfinite(final['alignment'])
        assert sel(dev,'diagnostic')[0]['fixed']['alignment']<sel(dev,'initial')[0]['fixed']['alignment']
        info['retrieval']=final
    else:
        assert name=='D4'
        assert all(x['injections']==2 for x in gen)
        gradients=sel(dev,'product_only_grad')
        assert len(gradients)==3 and all(min(v for k,v in g.items() if k not in ('event','step'))>0 for g in gradients)
        causal=sel(audit,'causal')
        assert len(causal)==2 and all(t['future_delta']<=1e-6 and t['same_argmax'] and t['tv']<=.01 for t in causal)
        nll=sel(audit,'nll')
        assert len(nll)==len({r['uid'] for r in nll})==1124 and len({r['query'] for r in nll})==308
        assert all(math.isfinite(r[k]) for r in nll for k in ['normal','zero','disabled','shuffled'])
        assert max(abs(r['normal']-r['disabled']) for r in nll)>1e-6
        changes={}
        for mode in ['normal','zero','disabled','shuffled']:
            cases=[t for t in sel(audit,'generation') if t['mode']==mode]
            assert len(cases)==6 and all(t['injected'] for t in cases)
            changes[mode]=sum(t['changed'] for t in cases)
        assert not changes['normal'] and changes['disabled']==changes['zero']
        info.update(causal=causal,changed=changes)
    return info

def tick(name):
    if (local/(name.lower()+'.job')).exists():return
    dest,_=paths(name)
    folder='~/wave_1231/dev19-'+name.lower()+'a'
    result=gcp('b',f"""set -eu; cd {folder}
if test -s {name}.exit && test "$(cat {name}.exit)" != 0; then echo dev-failed; exit;fi
if ! test -s review.exit;then echo waiting;exit;fi
if test "$(cat review.exit)" != 0;then echo audit-failed;exit;fi
sha256sum --quiet -c code.sha256
grep '^{{' {name}.log
echo DIVIDER
grep '^{{' review.$(cat review.pid).log""")
    if 'DIVIDER' not in result:
        print(time.ctime(),name,result.strip(),flush=True)
        return
    dev,qa=result.split('DIVIDER\n',1)
    (local/(name+'.review.jsonl')).write_text(qa)
    ev=evidence(name,read_events(dev),read_events(qa))
    ev['review_sha256']=sha(local/(name+'.review.jsonl'))
    assert (dest/'candidate.json').is_file()
    submit(ev,name)

if __name__=='__main__':
    with (local/'release19.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for n in ('D3','D4'):
                try:tick(n)
                except Exception:traceback.print_exc()
            time.sleep(120)
