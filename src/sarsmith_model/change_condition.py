"""B3-compatible residual at the last token of the generated product opener."""
from contextlib import contextmanager
import torch

class Change:
    def __init__(self,head,projection):
        self.head,self.projection=head,projection
        self.intervention="normal"
        self.calls=0

    def inject(self,lm,ids,rows,pos):
        # Strictly truncate before the content even for a padded mixed batch.
        width=int(pos.max())+1
        valid=torch.arange(width,device=ids.device)[None,:]<=pos[:,None]
        prefix=ids[rows,:width].masked_fill(~valid,0)
        h=lm.model(input_ids=prefix,attention_mask=valid.long(),use_cache=False).last_hidden_state
        h=h[torch.arange(len(rows),device=ids.device),pos].float()
        pred=self.head(h)
        if self.intervention=="zero":
            pred=pred*0
        elif self.intervention=="shuffle":
            if len(rows)<2:raise ValueError("shuffle requires multiple contexts")
            pred=pred.roll(1,0)
        elif self.intervention!="normal":raise ValueError(self.intervention)
        v=self.projection(pred)
        emb=lm.get_input_embeddings()(ids)
        delta=torch.zeros_like(emb).index_put((rows,pos),v.to(emb.dtype))
        self.calls+=len(rows)
        return emb+delta,h

    @contextmanager
    def generation(self,lm,opener):
        # Standard single-sequence HF sampling. Observe only completion tokens.
        seen=[]
        def hook(module,args,kw):
            if args or kw.get("input_ids") is None:raise RuntimeError("unsupported decoder inputs")
            ids=kw["input_ids"]
            if not seen:
                assert len(ids)==1 and ids.shape[1]>1
                seen.append(ids)
                return
            assert ids.shape==(1,1)
            seen.append(ids)
            if len(seen)!=len(opener)+1:return
            if torch.cat(seen[1:],1)[0].tolist()!=opener:return
            full=torch.cat(seen,1)
            handle.remove()
            emb,_=self.inject(lm,full,ids.new_tensor([0]),ids.new_tensor([full.shape[1]-1]))
            cache=kw["past_key_values"]
            # Rebuild once at the opener to match BF16 teacher-forced prefill.
            if isinstance(cache,tuple):
                assert cache[0][0].shape[-2]==full.shape[1]-1
                kw["past_key_values"]=None
            else:
                assert cache.get_seq_length()==full.shape[1]-1
                cache.crop(0)
            for key in ("position_ids","cache_position","attention_mask"):
                kw.pop(key,None)
            kw.update(input_ids=None,inputs_embeds=emb)
            return args,kw
        handle=lm.model.register_forward_pre_hook(hook,with_kwargs=True)
        try:yield
        finally:handle.remove()

def restore_change(model,params,dim=38):
    """Rebuild D2 inference modules from the selected B3 descriptor head."""
    from .round2 import heads
    head=heads(model.config.hidden_size,dim)
    head.load_state_dict({k[5:]:v for k,v in params.items() if k.startswith('head.')},strict=True)
    projection=torch.nn.Linear(dim,model.config.hidden_size,bias=False)
    projection.load_state_dict({'weight':params['change.weight']})
    model.change=Change(head.to(model.device).eval().requires_grad_(False),
                        projection.to(model.device).eval().requires_grad_(False))
