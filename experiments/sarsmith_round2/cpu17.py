"""Tiny Qwen model, real tokenizer and records. Integration check only."""
import tempfile,json,torch,pandas as pd
from pathlib import Path
from transformers import Qwen2Config,Qwen2ForCausalLM
from wave_watch import BASE
from sarsmith_model.backbone import add_fresh_adapter,load_tokenizer
from sarsmith_model.round2 import Arm,MODULES,SEED
from sarsmith_model.round2_training import Engine,Cache
from sarsmith_model.compatibility import Critic
from sarsmith_model.paired_stream import PairedStream

def run():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    tok=load_tokenizer(str(next(Path.home().glob('.cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots/b3b1d21*'))))
    pairs=[json.loads(l) for l in (BASE/'expansion17/pairs/reciprocal.jsonl').read_text().splitlines()]
    rows=pd.read_parquet(BASE.parent/'dataset/train.parquet').to_dict('records')
    group=[(r,'HSY') for r in rows if r['eligible'] and all(r[k] for k in 'XGHSY')][:1]
    for name in ['C1','C2','D1','D2']:
        a=Arm(name,'A5' if name.startswith('C') else 'B3')
        config=Qwen2Config(vocab_size=len(tok),hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=4096,tie_word_embeddings=True)
        model=add_fresh_adapter(Qwen2ForCausalLM(config).requires_grad_(False),'shared',MODULES,32,64,.05)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        cache=Cache(BASE.parent,a.encoder) if a.encoder else None
        critic=Critic(cache.dim) if name=='D1' else None
        stream=PairedStream(a,rows,pairs) if name.startswith('C') else None
        e=Engine(model,tok,a,120,cache,critic,paired=stream)
        x=e.batch(group,True)
        assert x['grad_norm']>0 and (x['negatives']==1 if stream else x['aligned']==1)
        with tempfile.TemporaryDirectory() as d:
            ck=Path(d)/'latest.pt'
            e.save(ck,name)
            y=e.batch(group,True)
            e.load(ck,name)
            z=e.batch(group,True)
            for key in ('step','grad_norm','lr','content','paired','alignment_sum','critic_sum'):assert y[key]==z[key],(name,key)
        print(name,'replayed',z['step'],z['paired'],z['critic_sum'],z['alignment_sum'],flush=True)
if __name__=='__main__':run()
