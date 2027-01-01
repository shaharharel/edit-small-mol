"""DrugAssist upstream /drugassist client. Frozen validation only, no training/test reads."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import fcntl
import json
import hashlib

import pandas as pd
import torch
import transformers
from sarsmith_eval.baselines.lm.adapters import DRUGASSIST
from sarsmith_eval.baselines.lm.backends import HFCausalBackend, attempt_seed
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product

VALIDATION = "232fcc0ddcdf349d5c680719c7bf01de0f9e16b202f2e1a2a5a6c7e5c1c5ba3e"
DEMOS = (
    "CC(CC1CCCN1)Nc1cc(Cl)c([N+](=O)[O-])cc1B(O)O",
    "Cc1cc(CCC(=O)NC(=O)Oc2nc(OCc3ccc(Cl)cc3)ccc2O)cc(C)c1N",
    "CCC(C)C(CC)C(C)CCCCOc1ncc(-c2ccc(Cl)c(NC(=O)c3coc(N)n3)c2)s1",
)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda:f.read(4194304), b""):
            h.update(buf)
    return h.hexdigest()


def render(x, g):
    if g is None:
        request = f"Help me make molecule with the SMILES string {x} more like a drug. The output molecule should be similar to the input molecule."
    else:
        assert g.strip()
        request = f"How can we modify the molecule {x} while keeping it similar to the input molecule? {g}"
    return ("[INST] <<SYS>>\nYou are now working as an excellent expert in chemistry and molecule discovery. "
            "\n<</SYS>>\n\n" + request + " Give me only the SMILES string of the output molecule. No explanation is needed. [/INST]")


def decode(x, demo):
    # The client limit is 400. For validation, protect long parents with the
    # same predeclared >256 character boundary used by the frozen controls.
    return replace(DRUGASSIST.decoding, temperature=.2, top_p=.9, top_k=40,
                   repetition_penalty=1.1, max_prompt_tokens=1024,
                   max_new_tokens=400 if demo or len(x)<=256 else 2304,
                   source="DrugAssist predict_for_client; validation long-parent extension only")


def population(path):
    assert digest(path) == VALIDATION
    df = pd.read_parquet(path, columns=["X","G","core","prompt_group_M2","partition"])
    assert set(df.partition)=={"validation"} and df.core.sum()==1124
    rows = df[df.core][["prompt_group_M2","X","G"]].drop_duplicates().sort_values("prompt_group_M2")
    assert rows.prompt_group_M2.is_unique and len(rows)==308
    ordered=sorted(rows.itertuples(index=False,name=None),key=lambda r:(len(r[1]),r[0]))
    # Fixed 16, including both extremes, independent of generation.
    return [ordered[round(i*307/15)] for i in range(16)]


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def run(root, weights, pilot):
    ck = DRUGASSIST.checkpoint
    for w in ck.weight_files:
        assert digest(weights/w.path)==w.sha256, w.path
    output=root/"drug-client-v1"
    output.mkdir(exist_ok=True)
    lock=(output/"worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    be=HFCausalBackend(str(weights),checkpoint_id=ck.checkpoint_id,device="cuda",dtype="float16",local_files_only=True)
    be._tok=transformers.LlamaTokenizer.from_pretrained(str(weights),legacy=True,local_files_only=True)
    tok=be.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    tasks=[(f"demo{i}",x,None) for i,x in enumerate(DEMOS)] + population(root/"input/dataset/validation.parquet")
    ctx=transformers.AutoConfig.from_pretrained(str(weights),local_files_only=True).max_position_embeddings
    entries=[]
    for q,x,g in tasks:
        prompt=render(x,g)
        ids=tok(prompt)["input_ids"]
        cfg=decode(x,g is None)
        assert ids[0]==tok.bos_token_id and ids.count(tok.bos_token_id)==1
        assert x in prompt and (g is None or g in prompt)
        assert len(ids)<=cfg.max_prompt_tokens and len(ids)+cfg.max_new_tokens<=ctx,(q,len(ids),ctx)
        entries.append((q,x,g,prompt,ids,cfg))
    print("inputs verified", len(entries), "max prompt", max(len(e[4]) for e in entries), "context",ctx,flush=True)
    if not pilot:
        return
    gpu=torch.cuda.get_device_name()
    assert "A100" in gpu
    assert be.model.__class__.__name__=="LlamaForCausalLM"
    rows=[]
    for q,x,g,prompt,ids,cfg in entries:
        for i in range(1 if g is None else 2):
            seed=attempt_seed(q,"DrugAssist-client",20261222,i)
            meta=dict(query_id=q,X=x,G=g,prompt=prompt,ids=ids,attempt=i,seed=seed,
                      torch=torch.__version__,transformers=transformers.__version__,gpu=gpu,
                      checkpoint=ck.revision,implementation=digest(Path(__file__)),
                      validation=VALIDATION,decoding=cfg.as_dict())
            path=output/f"{q}-{i}.json"
            if path.exists():
                record=json.loads(path.read_bytes())
                assert record["metadata"]==json.loads(json.dumps(meta))
            else:
                result=be.generate(prompt,decoding=cfg,seed=seed)
                if result.error:
                    raise RuntimeError(result.error)
                assert result.n_prompt_tokens==len(ids)
                parsed=parse_benchmark_product(result.text,allow_tier3=True)
                record=dict(metadata=meta,result=asdict(result),parsed=asdict(parsed))
                atomic(path,record)
            if g is not None:
                rows.append(record)
            print(q,i,record["parsed"]["status"],record["result"]["n_new_tokens"],flush=True)
    summary=dict(attempts=len(rows),truncated=sum(r["result"]["hit_token_limit"] for r in rows),
                 valid=sum(bool(r["parsed"]["smiles"]) for r in rows),
                 elapsed_generation=sum(r["result"]["runtime_s"] for r in rows))
    atomic(output/"pilot.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.weights,args.pilot)
