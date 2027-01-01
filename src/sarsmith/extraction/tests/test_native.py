from types import SimpleNamespace
from pathlib import Path
import pytest
from sarsmith.extraction import native,cli
from sarsmith.extraction.config import write,sha,read
from sarsmith.extraction.preparation import hashes

@pytest.fixture
def fixture(tmp_path,monkeypatch):
    b=tmp_path.resolve()
    ws=b/'readers/s1'
    m=dict(reader='claude',model='session-default',sessions={'s1':['good','bad','missing']},workers=1,attempts=3,lease_seconds=10)
    write(b/'manifest.json',m)
    write(b/'key.json',{})
    for d in m['sessions']['s1']:write(ws/'tasks'/(d+'.json'),dict(source_pdf='a.pdf'))
    for name in ('START_HERE_EXTRACTOR.md','pdfs/a.pdf','instructions/RULES.md','tools/check_my_submission.py'):write(ws/name,{})
    (ws/'answers').mkdir()
    write(b/'inputs/s1.json',hashes(ws))
    write(b/'ready.json',dict(key=sha(b/'key.json'),manifest=sha(b/'manifest.json'),inputs=hashes(b/'inputs')))
    a=SimpleNamespace(owner='agent1',token=None,evidence=None,observed_model=None)
    def call(action):
        a.action=action
        return native.handoff(b,m,a)
    def check(p,t):
        if not p.exists():return dict(status='missing')
        return dict(status='passed' if read(p) else 'invalid',sha256=sha(p))
    monkeypatch.setattr(native,'check',check)
    return b,a,call

def answer(ws,d,val):
    write(ws/'answers'/(d+'.json'),val)
    write(ws/'answers'/(d+'.meta.json'),{})

def test_native(fixture):
    b,a,call=fixture
    first=call('claim')
    assert 's1' not in first and 'docs' not in first
    a.token=first['token']
    ws=Path(first['workspace'])
    a.owner='other'
    assert call('claim')['state']=='at capacity'
    with pytest.raises(ValueError):call('heartbeat')
    a.owner='agent1'
    answer(ws,'good',1)
    answer(ws,'bad',0)
    assert call('validate')==call('collect')==dict(good='passed',bad='invalid',missing='missing')
    assert read(b/'attempts/s1/bad/try-0001/response.json')==0
    with pytest.raises(ValueError):call('collect')
    with pytest.raises(ValueError):call('merge')
    a.owner='agent2'
    retry=call('claim')
    ws=Path(retry['workspace'])
    assert not (ws/'tasks/good.json').exists()
    a.token=retry['token']
    for d in ('bad','missing'):answer(ws,d,1)
    call('collect')
    call('merge')
    assert call('claim')['state']=='no eligible work'
    write(b/'readers/s1/answers/good.json',2)
    with pytest.raises(ValueError):call('merge')

def test_expiry(fixture,monkeypatch):
    b,a,call=fixture
    monkeypatch.setattr(native.time,'time',lambda:1)
    one=call('claim')
    a.token=one['token']
    answer(Path(one['workspace']),'good',1)
    monkeypatch.setattr(native.time,'time',lambda:9)
    assert call('heartbeat')['until']==19
    monkeypatch.setattr(native.time,'time',lambda:20)
    assert call('resume')['remaining']==2
    with pytest.raises(ValueError):call('collect')
    a.owner='replacement'
    two=call('claim')
    assert two['workspace']!=one['workspace']
    answer(Path(one['workspace']),'good',0)
    assert read(b/'readers/s1/answers/good.json')==1

def test_no_reader_launch():
    with pytest.raises(ValueError):cli.parse(['run','--native','--execute-readers','--batch','B04'])
