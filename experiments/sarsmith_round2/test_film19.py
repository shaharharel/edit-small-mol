import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from sarsmith_model.film import Film

def test_film_causality_cache_and_checkpoint():
    torch.manual_seed(48)
    torch.set_num_threads(2)
    m=Qwen2ForCausalLM(Qwen2Config(vocab_size=60,hidden_size=16,intermediate_size=32,num_hidden_layers=8,num_attention_heads=2,num_key_value_heads=1)).eval()
    m.requires_grad_(False)
    f=Film(torch.nn.Linear(16,5),5,16,8)
    x=torch.tensor([[1,7,3,4,9,6],[7,3,4,8,5,0]])
    items=[dict(prefix=3,labels='----YY'),dict(prefix=2,labels='---YY-')]
    def score(ids):
        h,before=f.train_forward(m,ids,ids.ne(0),items,[0,1])
        return m.lm_head(h),before
    actual,prior=score(x)
    other=x.clone()
    other[0,4:]=14
    logits,b=score(other)
    torch.testing.assert_close(prior,b)
    torch.testing.assert_close(logits[0,:4],actual[0,:4])
    with torch.no_grad(),f.generation(m,[3,4]):
        state=m(x[:1,:2],use_cache=True)
        for j in (2,3,4):
            state=m(x[:1,j:j+1],past_key_values=state.past_key_values,use_cache=True)
            torch.testing.assert_close(actual[0,j],state.logits[0,-1],atol=1e-5,rtol=1e-5)
    for mode in ('disabled','zero','shuffle'):
        f.intervention=mode
        perturbed,_=score(x)
        torch.testing.assert_close(actual[0,:3],perturbed[0,:3])
        assert (actual[0,3:5]-perturbed[0,3:5]).abs().max()>0
    f.intervention='normal'
    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    score(x)[0][0,3:5].sum().backward()
    for p in [*f.layers.parameters(),*f.head.parameters()]:
        assert p.grad.isfinite().all() and p.grad.norm()>0
