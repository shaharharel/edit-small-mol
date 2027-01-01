import json
import qa_recovery as q
import pytest

@pytest.mark.parametrize("h",["a","b"])
def test_expansion_recovery(monkeypatch,tmp_path,h):
    vm=dict(status='RUNNING',id='2',selfLink='project/vm',lastStartTimestamp='2026-01-01T12:00:00Z',lastStopTimestamp='2026-01-01T12:30:00Z')
    ops=[]
    started=[];launched=[]
    def shell(args,**kw):
        if 'start' in args:started.append(args);return ''
        return json.dumps(ops if 'operations' in args else vm)
    def gcp(host,cmd):
        if 'nohup' in cmd:launched.append(cmd);return '32'
        return 'successors\nflex/A6' if h=='a' else 'successors\nD3\nD4\nqa19\nrepeat19'
    monkeypatch.setattr(q,'shell',shell);monkeypatch.setattr(q,'gcp',gcp)
    q.recover_qa(h,tmp_path)
    vm['status']='TERMINATED'
    q.recover_qa(h,tmp_path)
    assert not started
    ops.append(dict(operationType='compute.instances.preempted',status='DONE',targetLink='project/vm',targetId='2',endTime=vm['lastStopTimestamp']))
    q.recover_qa(h,tmp_path)
    assert len(started)==1
    vm['status']='RUNNING'
    q.recover_qa(h,tmp_path);q.recover_qa(h,tmp_path)
    assert len(launched)==1 and 'qa_successors.sh' in launched[0] and 'flex_gcp.sh' not in launched[0]
    if h=='b':
        assert all(k in launched[0] for k in ['dev19.sh D3','dev19.sh D4','qa19.sh','repeat19.sh'])
