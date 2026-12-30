import json
import final_queue as q
def test_queue(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    status={k:dict(staged=True,free=15,tasks={}) for k in 'ab'}
    launches=[]
    def ssh(h,c):
        if 'python -B -' in c:return json.dumps(status[h])
        if c.startswith('pgrep'):return ''
        task=c.split('production.sh ')[1].split()[0]
        assert task not in status[h]['tasks']
        status[h]['tasks'][task]={'alive':True}
        launches.append((h,task))
    report={'a':dict(gpu='',runs={'codex_rank8_0959':{'n':5}}),'b':dict(gpu='')}
    q.tick(report,ssh)
    assert not launches
    q.tick(report,ssh)
    assert launches==[('a','M3-R'),('b','M3-M')]
    assert json.loads((tmp_path/'queue.json').read_text())['decision']['rank']==32
    q.tick(report,ssh)
    assert len(launches)==2
    for h in 'ab':
        status[h]['tasks'][q.LANES[h][0]]['selected']='weights'
    status['b']['free']=3
    q.tick(report,ssh)
    assert launches[2:]==[('a','M5-S')]
    status['b']['free']=15
    q.tick(dict(a=report['a'],b={'error':'auth'}),ssh)
    assert len(launches)==3
    q.tick(report,ssh)
    assert launches[-1]==('b','M1')
    status['a']['tasks']['M5-S']['selected']='weights'
    q.tick(report,ssh)
    assert launches[-1]==('a','M5-H')
    assert q.DEPS['M5-M']==['M3-M']
    assert q.DEPS['validate:M5']==['M5-H','M5-S','M5-M']

def test_bind(tmp_path,monkeypatch):
    import pytest,hashlib
    monkeypatch.setattr(q,'ROOT',tmp_path)
    (tmp_path/'production').mkdir()
    (tmp_path/'production/Complete_train.jsonl').write_bytes(b'x')
    s={'selected':'a','sha256':'abc'}
    c=dict(task='M3-M',adapter='M3-M',training=hashlib.sha256(b'x').hexdigest(),inputs=['parent_smiles','objective','hypothesis','strategy'],outputs=['product'],prompt='p',tokenizer='t',backbone='b',inference='i',weights='abc')
    assert q.bind_molecular(s,{'M3-M':c,'M5-M':c})['selected']=='a'
    for k in c:
        with pytest.raises(ValueError):
            q.bind_molecular(s,{'M3-M':c,'M5-M':dict(c,**{k:'different'})})
