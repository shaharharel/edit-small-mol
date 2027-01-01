import torch
from repeat19 import SuffixPenalty

def test_suffix_excludes_prompt_and_uses_per_call_state():
    p=SuffixPenalty(100)
    s=torch.zeros((1,20))
    for n in range(28):
        z=p(torch.ones((1,100+n),dtype=torch.long),s.clone())
        assert z[0,1]==(-2 if n==27 else 0)
        assert z[0,2]==0
    assert SuffixPenalty(100)(torch.ones((1,130),dtype=torch.long),s.clone()).sum()==0
