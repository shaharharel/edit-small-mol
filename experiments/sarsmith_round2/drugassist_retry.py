"""Requalify every long-parent validation panel draw; keep the baseline v1 pilot untouched."""
from pathlib import Path
import json,sys
from dataclasses import asdict
import drugassist_client as c
from drugassist_suffix import wrap


def main(base,weights):
    panel=c.population(base/'input/dataset/validation.parquet')
    src=base/'drug-client-v1'
    dst=base/'drug-client-v2'
    dst.mkdir(exist_ok=True)
    for w in c.DRUGASSIST.checkpoint.weight_files:
        assert c.digest(weights/w.path)==w.sha256
    be=c.HFCausalBackend(str(weights),checkpoint_id=c.DRUGASSIST.checkpoint.checkpoint_id,device='cuda',dtype='float16',local_files_only=True)
    be._tok=c.transformers.LlamaTokenizer.from_pretrained(str(weights),legacy=True,local_files_only=True)
    if be._tok.pad_token_id is None:
        be._tok.pad_token=be._tok.eos_token
    assert 'A100' in c.torch.cuda.get_device_name()
    tasks=[(f'demo{i}',x,None) for i,x in enumerate(c.DEMOS)]+panel
    rows=[]
    for q,x,g in tasks:
        for i in range(1 if g is None else 2):
            p=src/f'{q}-{i}.json'
            r=json.loads(p.read_bytes())
            m=r['metadata']
            prompt=c.render(x,g)
            assert m['prompt']==prompt and m['ids']==be.tokenizer(prompt)['input_ids']
            assert m['seed']==c.attempt_seed(q,'DrugAssist-client',20261222,i)
            target=dst/p.name
            if len(x)>256:
                print('long',q,i,flush=True)
                m.update(soft_suffix=c.digest(Path(__file__).with_name('drugassist_suffix.py')),retry=c.digest(Path(__file__)))
                if target.exists():
                    record=json.loads(target.read_bytes())
                    assert record['metadata']==m
                    r=record
                else:
                    old=wrap(be.model)
                    try:
                        result=be.generate(prompt,decoding=c.decode(x,False),seed=m['seed'])
                    finally:
                        be.model.generate=old
                    if result.error:raise RuntimeError(result.error)
                    r=dict(metadata=m,result=asdict(result),parsed=asdict(c.parse_benchmark_product(result.text,allow_tier3=True)))
                    print(q,i,r['parsed']['status'],result.n_new_tokens,result.hit_token_limit,flush=True)
            if target.exists():
                assert json.loads(target.read_bytes())==r
            else:
                c.atomic(target,r)
            if g is not None:rows.append(r)
    summary=dict(attempts=len(rows),truncated=sum(r['result']['hit_token_limit'] for r in rows),
                 valid=sum(bool(r['parsed']['smiles']) for r in rows),elapsed_generation=sum(r['result']['runtime_s'] for r in rows))
    c.atomic(dst/'pilot.json',summary)
    print(summary,flush=True)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
