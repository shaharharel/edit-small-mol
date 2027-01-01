"""D4 layer-output FiLM. Modulation is outside each checkpointed decoder block."""
from contextlib import contextmanager
import torch
from torch import nn

class _Modulated(nn.Module):
    def __init__(self,block,owner,index):
        super().__init__()
        self.block=block
        self.owner=owner
        self.snapshot=owner.context
        self.index=index

    def forward(self,*args,**kwargs):
        output=self.block(*args,**kwargs)
        state=self.snapshot if self.snapshot is not None else self.owner.context
        if state is None:return output
        mask,mods=state
        h=output[0] if isinstance(output,tuple) else output
        gamma,beta=mods[self.index]
        weight=mask[:,-h.size(1):,None]
        change=h*gamma[:,None].to(h.dtype)+beta[:,None].to(h.dtype)
        new=h+change.masked_fill(~weight,0)
        return (new,*output[1:]) if isinstance(output,tuple) else new

class Film:
    def __init__(self,head,dim,hidden,nlayers):
        self.head=head
        self.indices=tuple(sorted({nlayers//2,min(3*nlayers//4,nlayers-3),nlayers-2}))
        assert len(self.indices)==3
        self.layers=nn.ModuleDict({'shared':nn.Sequential(nn.Linear(dim,64,bias=False),nn.SiLU())})
        for i in self.indices:
            p=nn.Linear(64,2*hidden,bias=False)
            nn.init.normal_(p.weight,std=.0001)
            self.layers[str(i)]=p
        self.calls=0
        self.intervention='normal'
        self.override=None
        self.context=None
        self.magnitude={}

    def condition(self,lm,ids,rows,pos,mask):
        width=int(pos.max())+1
        valid=torch.arange(width,device=ids.device)[None,:]<=pos[:,None]
        prefix=ids[rows,:width].masked_fill(~valid,0)
        states=lm.model(input_ids=prefix,attention_mask=valid.long(),use_cache=False).last_hidden_state
        before=states[torch.arange(len(rows),device=ids.device),pos].float()
        pred=self.head(before)
        if self.override is not None:pred=self.override.to(pred).reshape_as(pred)
        elif self.intervention=='shuffle':
            if len(rows)<2:raise ValueError('missing shuffle donor')
            pred=pred.roll(1,0)
        elif self.intervention=='zero':pred=pred*0
        elif self.intervention not in ('normal','disabled'):raise ValueError('unknown intervention')
        self.calls+=len(rows)
        if self.intervention=='disabled':return before
        z=self.layers['shared'](pred)
        mods={}
        for i in self.indices:
            out=self.layers[str(i)](z)
            self.magnitude[i]=out.detach().square().mean().sqrt()
            mods[i]=out.new_zeros(len(ids),out.size(-1)).index_copy(0,rows,out).chunk(2,-1)
        self.context=(mask,mods)
        return before

    @contextmanager
    def blocks(self,lm):
        layers=lm.model.layers
        original={i:layers[i] for i in self.indices}
        try:
            for i,block in original.items():layers[i]=_Modulated(block,self,i)
            yield
        finally:
            self.context=None
            for i,block in original.items():layers[i]=block

    def train_forward(self,lm,ids,mask,items,product):
        rows=ids.new_tensor(product)
        pos=ids.new_tensor([items[i]['prefix'] for i in product])
        active=torch.zeros_like(mask,dtype=torch.bool)
        for i in product:
            flags=[label=='Y' for label in items[i]['labels'][1:]]
            active[i,:len(flags)]=torch.tensor(flags,device=ids.device)
        assert self.context is None
        before=self.condition(lm,ids,rows,pos,active)
        with self.blocks(lm):
            h=lm.model(input_ids=ids,attention_mask=mask.long(),use_cache=False).last_hidden_state
        return h,before

    @contextmanager
    def generation(self,lm,opener):
        seen=[]
        def hook(module,args,kw):
            ids=kw['input_ids']
            assert ids.size(0)==1
            seen.append(ids)
            if len(seen)!=len(opener)+1:return
            handle.remove()
            if torch.cat(seen[1:],1)[0].tolist()!=opener:return
            full=torch.cat(seen,1)
            active=torch.zeros_like(full,dtype=torch.bool)
            active[:,-1]=True
            self.condition(lm,full,ids.new_tensor([0]),ids.new_tensor([full.size(1)-1]),active)
            cache=kw['past_key_values']
            if isinstance(cache,tuple):kw['past_key_values']=None
            else:
                assert cache.get_seq_length()==full.size(1)-1
                cache.crop(0)
            for key in ('position_ids','cache_position','attention_mask'):kw.pop(key,None)
            kw['input_ids']=full
            return args,kw
        with self.blocks(lm):
            handle=lm.model.register_forward_pre_hook(hook,with_kwargs=True)
            try:yield
            finally:handle.remove()

def restore_film(model,params,dim=38):
    from .round2 import heads
    head=heads(model.config.hidden_size,dim)
    f=Film(head,dim,model.config.hidden_size,model.config.num_hidden_layers)
    for prefix,module in [('head.',head),('film.',f.layers)]:
        module.load_state_dict({k[len(prefix):]:v for k,v in params.items() if k.startswith(prefix)},strict=True)
        module.to(model.device).eval()
    model.change=f
