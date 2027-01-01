import pytest,torch
from sarsmith_model.round2 import Arm,code
from sarsmith_model.paired_stream import PairedStream
from sarsmith_model.compatibility import Critic
def test_resume_and_split():
    data=[dict(arm='C1',partition='train',eligible=True,anchor=str(i),pair_uid=str(i),paper=str(i//3),paper_id=str(i//3),
        heldout=code(str(i//3))%5==0,native='a',S='a',correct='ab',wrong='ac',X='C',Y='N',H='h',G='g') for i in range(120)]
    a=Arm('C1','A5')
    sampler=PairedStream(a,data,data)
    visits=[sampler.sample(i) for i in range(len(sampler.pool[False]))]
    assert all(not p['heldout'] for p in visits)
    assert len({p['anchor'] for p in visits})==len(visits)
    assert PairedStream(a,data,data).sample(1234)==sampler.sample(1234)
    data[0]['partition']='test'
    with pytest.raises(ValueError):PairedStream(a,data,data)
def test_critic_backprop():
    f=Critic(38).requires_grad_(False).eval()
    h=torch.nn.Linear(20,38)
    x=torch.randn(20,requires_grad=True)
    f.penalty(torch.randn(1024),h(x)).backward()
    assert h.weight.grad.norm()>0 and x.grad.norm()>0
    assert all(p.grad is None for p in f.parameters())
