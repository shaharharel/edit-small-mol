import json,os
from pathlib import Path
import pytest
import biu_production as b
def test_independent_methods(tmp_path,monkeypatch):
    monkeypatch.setattr(b,'root',tmp_path)
    monkeypatch.setattr(b,'registry',tmp_path)
    (tmp_path/'release').mkdir()
    protocol=tmp_path/'protocol.json'
    protocol.write_text('fixture')
    for name in ['Qwen3-8B','M0-Y','MolOptAgent-7B']:
        release=dict(model=name,qualified=name!='MolOptAgent-7B',protocol_frozen=True,sealed=True,
            protocol_sha256=b.sha(protocol),model_directory='test',shards=[[i,i+1] for i in range(10)])
        (tmp_path/'release'/(name+'.json')).write_text(json.dumps(release))
        (tmp_path/(name+'.staged')).write_text(b.base+'/biu-experiments/fixture')
    calls=[]
    monkeypatch.setattr(b,'ssh',lambda cmd:'ok' if cmd.startswith('cd') else '1 Resources\n2 JobHeldUser')
    def fake(args,**kw):
        calls.append(args[-1])
        return str(1000+len(calls))
    monkeypatch.setattr(b.subprocess,'check_output',fake)
    b.next_jobs()
    assert len(calls)==7 and len(set(calls))==7
    assert all('MolOpt' not in cmd for cmd in calls)
    assert 'M0-Y' in calls[0] and 'Qwen3-8B' in calls[1]
    monkeypatch.setattr(b,'ssh',lambda cmd:'\n'.join(['123 Resources']*8))
    b.next_jobs()
    assert len(calls)==7
def test_no_release_without_gate(tmp_path,monkeypatch):
    import ordered
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('SAR_SHARD','0')
    with pytest.raises(FileNotFoundError):ordered.job('M0-Y')
