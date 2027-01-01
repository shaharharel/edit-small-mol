from strict_wave import replay
from sarsmith_model.early_stopping import EarlyStopper,EarlyStopConfig
from dataclasses import asdict
import pytest

def test_zero_ties_and_floor():
    s=replay([])
    s.observe(.01,0,is_trained=False)
    s.observe(.301,.1)
    assert not s.observe(.301,1.1)['should_stop']
    assert s.best_epoch==.1
    assert s.observe(.301,1.5)['should_stop']
    assert s.cfg.min_rel_improvement==0

def test_b4_checkpoint():
    s=EarlyStopper(EarlyStopConfig(max_epochs=5.,patience_epochs=1.))
    s.observe(.30366263514,.868827)
    s.observe(.3030761,1.793011)
    assert s.observe(.3030347388668,1.901791)['should_stop']
    r=replay(s.state_dict()['history'])
    assert r.best_epoch==1.901791 and r.stopped_reason is None
    assert r.best_value==.3030347388668
    assert r.observe(.3030347388667,2.91)['verdict']=='improved'
    p=replay(r.state_dict()['history'])
    assert p.state_dict()==r.state_dict()
    assert p.observe(p.best_value,3.91)['should_stop']

def test_maximum():
    s=replay([])
    s.observe(.4,4.9)
    assert s.observe(.39,5.)['should_stop']
