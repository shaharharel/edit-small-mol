"""BIU validation only. Review the A100 pilot before issuing its pinned gate digest."""
import argparse
from dataclasses import asdict,replace
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import signal

import pandas as pd
import torch
import transformers

from chat_pilot import (SPECS, VALIDATION, HFCausalBackend, attempt_seed, request, digest,
                        atomic, parse_benchmark_product, population)


def panel(path):
    # population also verifies the published parquet checksum and core split.
    short=population(path)
    df=pd.read_parquet(path,columns=["X","G","prompt_group_M2","core"])
    rows=df[df.core][["prompt_group_M2","X","G"]].drop_duplicates().sort_values("prompt_group_M2")
    return short,list(rows.itertuples(index=False,name=None))


def gate(folder, spec, rows):
    stats=json.loads((folder/"pilot.json").read_bytes())
    assert stats["attempts"]==32 and stats["truncated"]==0 and stats["valid"]>0
    files={}
    valid=0
    for q,x,g in [("native-logp",None,None)]+rows:
        for i in range(1 if g is None else 2):
            f=folder/f"{q}-{i}.json"
            rec=json.loads(f.read_bytes())
            m,r=rec["metadata"],rec["result"]
            assert m["method"]==spec.method_id and m["checkpoint"]==spec.checkpoint.revision
            assert m["query_id"]==q and m["attempt"]==i and m["validation"]==VALIDATION
            assert m["seed"]==attempt_seed(q,spec.method_id,20261222,i)
            assert "A100" in m["gpu"] and not r["error"] and not r["hit_token_limit"]
            assert m["code"]=={n:digest(Path(__file__).with_name(n)) for n in
                               ("chat_pilot.py","drugassist_client.py","expand19.py")}
            if g is not None:
                assert (m["X"],m["G"])==(x,g) and x in m["prompt"] and g in m["prompt"]
                valid+=bool(rec["parsed"]["smiles"])
            files[f.name]=digest(f)
    assert stats["valid"]==valid
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def run(root,method,weights,approved):
    spec=SPECS[method]
    ck=spec.checkpoint
    pilot=root/(method+"-single-v3")
    val=root/"input/dataset/validation.parquet"
    short,rows=panel(val)
    identity=gate(pilot,spec,short)
    print("pilot digest",identity,flush=True)
    if approved is None:
        return 0
    assert identity==approved and weights is not None
    out=root/(method+"-k20-v3")
    out.mkdir(exist_ok=True)
    lock=(out/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=[]
    signal.signal(signal.SIGUSR1,lambda *_:stop.append(True))
    for w in ck.weight_files:
        assert digest(weights/w.path)==w.sha256,w.path
    gpu=torch.cuda.get_device_name()
    assert any(s in gpu.upper() for s in ("A100","L40S","RTX 6000 ADA","RTX PRO 6000"))
    be=HFCausalBackend(str(weights),checkpoint_id=ck.checkpoint_id,device="cuda",dtype="bfloat16",local_files_only=True)
    ctx=transformers.AutoConfig.from_pretrained(str(weights),local_files_only=True).max_position_embeddings
    from expand19 import wrap
    short_ids={q for q,x,g in short}
    # Verify the complete pilot's rendered prompts and parameters before allocating any new draws.
    tasks=[]
    for q,x,g in short+[row for row in rows if row[0] not in short_ids]:
        prompt,ids=request(be.tokenizer,spec,q,x,g)
        long=len(x)>256
        dec=replace(spec.decoding,max_new_tokens=2304 if long else 768,
                    source=spec.decoding.source+" Repeated suffix penalty for parents longer than 256 characters.")
        assert len(ids)<=dec.max_prompt_tokens and len(ids)+dec.max_new_tokens<=ctx
        kw=dec.to_generate_kwargs(eos_token_id=be.tokenizer.eos_token_id)
        if q in short_ids:
            for i in range(2):
                m=json.loads((pilot/f"{q}-{i}.json").read_bytes())["metadata"]
                assert m["prompt"]==prompt and m["ids"]==ids and m["soft_suffix"]==long
                assert (m["torch"].split("+")[0],m["transformers"])==(torch.__version__.split("+")[0],transformers.__version__)
                assert {k:v for k,v in m["decoding"].items() if k!="source"}=={
                    k:v for k,v in json.loads(json.dumps(dec.as_dict())).items() if k!="source"}
        tasks.append((q,x,g,prompt,ids,dec,long,kw))
    assert len(tasks)==308
    model=be.model
    for n,(q,x,g,prompt,ids,dec,long,kw) in enumerate(tasks,1):
        for i in range(20):
            if stop:
                return 75
            path=out/f"{q}-{i}.json"
            seed=attempt_seed(q,spec.method_id,20261222,i)
            if path.exists():
                m=json.loads(path.read_bytes())["metadata"]
                assert m["query_id"]==q and m["attempt"]==i and m["seed"]==seed
                assert m["prompt"]==prompt and m["ids"]==ids and m["checkpoint"]==ck.revision
                assert m["gate"]==identity and m["driver"]==digest(Path(__file__))
                continue
            if shutil.disk_usage(out).free < 1024**3:
                raise OSError("prediction storage reserve")
            if i<2 and q in short_ids:
                rec=json.loads((pilot/path.name).read_bytes())
                rec["metadata"]["pilot_reuse"]=True
            else:
                if long:
                    original=wrap(model)
                try:
                    result=be.generate(prompt,decoding=dec,seed=seed)
                finally:
                    if long:
                        model.generate=original
                if result.error:
                    raise RuntimeError(result.error)
                assert result.n_prompt_tokens==len(ids)
                meta=dict(query_id=q,attempt=i,seed=seed,prompt=prompt,ids=ids,X=x,G=g,
                          method=spec.method_id,checkpoint=ck.revision,validation=VALIDATION,
                          decoding=dec.as_dict(),soft_suffix=long,generate=kw,gpu=gpu,
                          torch=torch.__version__,transformers=transformers.__version__)
                rec=dict(metadata=meta,result=asdict(result),
                         parsed=asdict(parse_benchmark_product(result.text,allow_tier3=True)))
            rec["metadata"].update(gate=identity,driver=digest(Path(__file__)))
            atomic(path,rec)
        print(method,n,q,flush=True)
    return 0


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("method",choices=SPECS)
    p.add_argument("--weights",type=Path)
    p.add_argument("--approved")
    raise SystemExit(run(**vars(p.parse_args())))
