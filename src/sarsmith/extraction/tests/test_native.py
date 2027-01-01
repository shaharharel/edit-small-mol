from types import SimpleNamespace
import pytest
from sarsmith.extraction import native,cli
from sarsmith.extraction.config import write,sha,read
from sarsmith.extraction.preparation import hashes

def test_native(tmp_path,monkeypatch):
    b=tmp_path.resolve()
    ws=b/'readers/s1'
    m=dict(reader='claude',model='session-default',sessions={'s1':['good','bad','missing']})
    write(b/'manifest.json',m)
    write(b/'key.json',{})
    for d in m['sessions']['s1']:write(ws/'tasks'/(d+'.json'),{})
    write(b/'inputs/s1.json',hashes(ws))
    write(b/'ready.json',dict(key=sha(b/'key.json'),manifest=sha(b/'manifest.json'),inputs=hashes(b/'inputs')))
    a=SimpleNamespace(owner='lead',worker='agent',workers=1,attempts=3,evidence=None,observed_model=None)
    def call(action):
        a.action=action
        return native.handoff(b,m,a)
    def check(p,t):
        if not p.exists():return dict(status='missing')
        return dict(status='passed' if read(p) else 'invalid',sha256=sha(p))
    monkeypatch.setattr(native,'check',check)
    a.token=call('claim')['new']['s1']['token']
    assert not call('claim')['new']
    write(ws/'answers/good.json',1)
    write(ws/'answers/bad.json',0)
    assert call('collect')['results']==dict(good='passed',bad='invalid',missing='missing')
    assert read(b/'attempts/s1/bad/try-0001/response.json')==0
    with pytest.raises(ValueError):call('collect')
    with pytest.raises(ValueError):call('merge')
    retry=call('claim')['new']['s1']
    assert retry['docs']==['bad','missing']
    a.token=retry['token']
    for d in retry['docs']:write(ws/'answers'/(d+'.json'),1)
    call('collect')
    call('merge')
    assert not call('claim')['new']
    write(ws/'answers/good.json',2)
    with pytest.raises(ValueError):call('merge')

def test_no_reader_launch():
    with pytest.raises(ValueError):cli.parse(['run','--native','--execute-readers','--batch','B04'])
