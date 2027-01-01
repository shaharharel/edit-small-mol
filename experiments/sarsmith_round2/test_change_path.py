import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from sarsmith_model.change_condition import Change

def test_causal():
    torch.manual_seed(72)
    torch.set_num_threads(2)
    m=Qwen2ForCausalLM(Qwen2Config(vocab_size=50,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1)).eval()
    c=Change(torch.nn.Linear(32,8),torch.nn.Linear(8,32,bias=False))
    x=torch.tensor([[1,7,3,4,9,6],[7,3,4,8,5,0]])
    rows=torch.arange(2)
    pos=torch.tensor([3,2])
    def forward(z):
        emb,h=c.inject(m,z,rows,pos)
        return m(inputs_embeds=emb,attention_mask=z.ne(0).long()).logits[rows,pos],h
    y,h=forward(x)
    y.sum().backward()
    assert c.head.weight.grad.norm()>0 and c.projection.weight.grad.norm()>0
    other=x.clone()
    other[rows,pos+1]=12
    yy,hh=forward(other)
    torch.testing.assert_close(y,yy)
    torch.testing.assert_close(h,hh)
    with torch.no_grad(),c.generation(m,[3,4]):
        state=m(x[:1,:2],use_cache=True)
        for j in (2,3):
            state=m(x[:1,j:j+1],past_key_values=state.past_key_values,use_cache=True)
        torch.testing.assert_close(y[0],state.logits[0,-1],atol=1e-5,rtol=1e-5)
        following=m(x[:1,4:5],past_key_values=state.past_key_values,use_cache=True)
        emb,_=c.inject(m,x[:1,:5],rows[:1],pos[:1])
        expected=m(inputs_embeds=emb,use_cache=False)
        torch.testing.assert_close(expected.logits[0,-1],following.logits[0,-1],atol=1e-5,rtol=1e-5)
    for intervention in ('zero','shuffle'):
        c.intervention=intervention
        assert (forward(x)[0]-y).abs().max()>1e-5

def test_inference_restore():
    from sarsmith_model.round2 import heads
    from sarsmith_model.change_condition import restore_change
    m=Qwen2ForCausalLM(Qwen2Config(vocab_size=50,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1)).eval()
    c=Change(heads(32,38),torch.nn.Linear(38,32,bias=False))
    state={'head.'+k:v for k,v in c.head.state_dict().items()}
    state['change.weight']=c.projection.weight
    restore_change(m,state)
    args=m,torch.tensor([[1,2,3]]),torch.tensor([0]),torch.tensor([2])
    torch.testing.assert_close(c.inject(*args),m.change.inject(*args))
