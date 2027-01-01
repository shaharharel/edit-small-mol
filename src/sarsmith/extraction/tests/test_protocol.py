import json,subprocess,hashlib
from types import SimpleNamespace
from pathlib import Path
import pytest
from sarsmith.extraction import cli,readers
from sarsmith.extraction.config import frozen,write,sha,verify
from sarsmith.extraction.registry import exclusions,normalize
from sarsmith.extraction.preparation import hashes

def test_history():
    assert verify()
    h=frozen('history.json.gz')
    docs=h['publications']
    assert len(docs)==8000 and sum(x.get('shared300',False) for x in docs.values())==300
    assert sum(x.get('core_rows',0) for x in docs.values())==12489
    assert len(h['exclude'])==5211
    for batch,n in [('B01',3150),('B02',2375),('B03',3150)]:
        readings=[r for v in docs.values() for r in v['readings'] if r['batch']==batch]
        assert len(readings)==n
        if batch=='B02':assert not any(r.get('model') for r in readings)
    assert all(not v.get('partition') for v in docs.values() if v['readings'][0]['batch']=='B03')

def test_pool(tmp_path):
    blocked,docs,hashes_=exclusions(tmp_path)
    pool=frozen('pool.json.gz')
    assert sum(x['normalized_doi'] not in blocked and x['sha256'] not in hashes_ for x in pool)==4652
    assert normalize(' https://DOI.org/10.1/ABC ')=='10.1/abc'
    with pytest.raises(ValueError):
        cli.main(['prepare','--batch','B04','--sample','99999','--dry-run','--root',str(tmp_path)])
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize('bad',['../B04','B03','B01','B004','/tmp/foo'])
def test_isolation(tmp_path,bad):
    with pytest.raises(ValueError):cli.parse(['status','--batch',bad,'--root',str(tmp_path)])

def test_link_escape(tmp_path):
    b=tmp_path/'B04'
    b.mkdir()
    (b/'checks').symlink_to(tmp_path)
    with pytest.raises(ValueError):cli.safe(b)

def test_failed_worker_and_resume(tmp_path,monkeypatch):
    b=tmp_path.resolve()
    sid='b04_000'
    ws=b/'readers'/sid
    write(ws/'tasks/doc_1.json',{})
    write(b/'inputs'/f'{sid}.json',hashes(ws))
    args=SimpleNamespace(attempts=3,timeout=1)
    m=dict(reader='claude',model='stub',sessions={sid:['doc_1']})
    calls=[]
    def invoke(*args):
        calls.append(1)
        if len(calls)==1:raise subprocess.TimeoutExpired('stub',1)
        return {'paper':'doc_1','episodes':[]}
    monkeypatch.setattr(readers,'invoke',invoke)
    monkeypatch.setattr(readers,'check',lambda p,t:dict(status='passed',sha256=sha(p)) if p.exists() else dict(status='missing'))
    def run():return readers.process(b,m,sid,args,True)[0]
    assert run()['attempts']==2 and run()['status']=='passed' and len(calls)==2
    write(ws/'tasks/doc_1.json',{'drift':True})
    with pytest.raises(ValueError):run()

def test_historical_claude_ids():
    import csv
    def uid(*args):return hashlib.sha1('|'.join(map(str,args)).encode()).hexdigest()[:16]
    ref=Path.home()/'Documents/github/edit-small-mol/data/v93_claude2k_ingest/reference'
    if not ref.exists():pytest.skip('external historical tables absent')
    for name in ('readings','episodes','pairs'):
        with (ref/(name+'.csv')).open() as f:
            for r in csv.DictReader(f):
                if name=='readings':assert r['reading_uid']==uid(r['paper_id'],r['batch'],r['source_file'])
                if name=='episodes':assert r['episode_uid']==uid(r['reading_uid'],r['episode_id'])
                if name=='pairs':assert r['pair_uid']==uid(r['episode_uid'],r['pair_index'])
