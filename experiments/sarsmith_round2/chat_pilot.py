"""Validation-only single-turn MolOpt and Qwen studies. No tool execution."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import fcntl
import json
import torch
import transformers

from drugassist_client import atomic, digest, population, VALIDATION
from sarsmith_eval.baselines.lm.adapters import MOLOPT_SINGLE_TURN, QWEN3
from sarsmith_eval.baselines.lm.backends import HFCausalBackend, attempt_seed
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product
from sarsmith_eval.baselines.lm.prompts import build_messages, build_prompt
from sarsmith_eval.generation.interface import GenerationQuery, Mode

SPECS={"molopt":MOLOPT_SINGLE_TURN,"qwen":QWEN3}
SOURCE="O=C1NC(Cc2ccc(O)cc2)C(=O)NC1CO"
# Upstream MolAct ChemCoTBench logp.json item 2429fba3-bf84-401a-8f6c-acf73c1561ec.
NATIVE=("You are a chemical assistent, Optimize the Source Molecule to improve the LogP value while following a structured intermediate optimization process. LogP is a measure of a molecule's lipophilicity, which is its tendency to dissolve in a lipid (fatty) environment compared to water. \n"
        'Your response must be directly parsable JSON format:\n{\n    "Final Target Molecule": "SMILES",\n}\n\nSource Molecule: '+SOURCE+".")


def request(tok,spec,q,x,g):
    if g is None:
        assert x==SOURCE
        messages=[{"role":"user","content":NATIVE}]
    else:
        inputs=GenerationQuery(q,Mode.B,x,g).as_model_input()
        messages=build_messages(inputs,spec.prompt)
        if spec is MOLOPT_SINGLE_TURN:
            # Preserve the one-turn PRODUCT contract and use the original source label.
            messages[-1]["content"]=messages[-1]["content"].replace("Starting molecule (SMILES): ","Source Molecule: ",1)
    kwargs={"enable_thinking":False} if spec is QWEN3 else {}
    prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**kwargs)
    if spec is QWEN3 and g is not None:
        assert prompt==build_prompt(inputs,spec.prompt)
    assert x in prompt and (g is None or g in prompt)
    ids=tok(prompt)["input_ids"]
    native=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,**kwargs)
    assert ids==list(native if isinstance(native,list) else native["input_ids"])
    return prompt,ids


def main(root,weights,method,stage):
    spec=SPECS[method]
    ck=spec.checkpoint
    out=root/(method+"-single-v3")
    out.mkdir(exist_ok=True)
    lock=(out/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    be=HFCausalBackend(str(weights),checkpoint_id=ck.checkpoint_id,device="cuda",dtype="bfloat16",local_files_only=True)
    tok=be.tokenizer
    ctx=transformers.AutoConfig.from_pretrained(str(weights),local_files_only=True).max_position_embeddings
    panel=[("native-logp",SOURCE,None)]+population(root/"input/dataset/validation.parquet")
    jobs=[]
    for q,x,g in panel:
        prompt,ids=request(tok,spec,q,x,g)
        long=len(x)>256
        cap=2048 if g is None else (2304 if long else 768)
        dec=replace(spec.decoding,max_new_tokens=cap,source=spec.decoding.source+
                    " Pilot only. Repeated suffix penalty for parents longer than 256 characters.")
        assert len(ids)<=dec.max_prompt_tokens and len(ids)+cap<=ctx
        jobs.append((q,x,g,prompt,ids,dec,long))
    print(method,"prompts",len(jobs),"max token length",max(len(r[4]) for r in jobs),flush=True)
    if stage=="tokenizer":
        return
    for w in ck.weight_files:
        assert digest(weights/w.path)==w.sha256,w.path
    if stage=="preflight":
        return
    from expand19 import wrap
    gpu=torch.cuda.get_device_name()
    assert "A100" in gpu
    model=be.model
    records=[]
    for q,x,g,prompt,ids,dec,long in jobs:
        for i in range(1 if g is None else 2):
            seed=attempt_seed(q,spec.method_id,20261222,i)
            meta=dict(query_id=q,X=x,G=g,checkpoint=ck.revision,ids=ids,prompt=prompt,seed=seed,
                      gpu=gpu,method=spec.method_id,soft_suffix=long,decoding=dec.as_dict(),attempt=i,
                      torch=torch.__version__,transformers=transformers.__version__,validation=VALIDATION,
                      code={name:digest(Path(__file__).with_name(name)) for name in
                            ("chat_pilot.py","drugassist_client.py","expand19.py")})
            path=out/f"{q}-{i}.json"
            if path.exists():
                record=json.loads(path.read_bytes())
                assert record["metadata"]==json.loads(json.dumps(meta))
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
                parsed=parse_benchmark_product(result.text,allow_tier3=True)
                record=dict(metadata=meta,result=asdict(result),parsed=asdict(parsed))
                atomic(path,record)
            if g is not None:
                records.append(record)
            print(method,q,i,record["parsed"]["status"],record["result"]["n_new_tokens"],flush=True)
    summary=dict(attempts=len(records),valid=sum(bool(r["parsed"]["smiles"]) for r in records),
                 truncated=sum(r["result"]["hit_token_limit"] for r in records),
                 generation_seconds=sum(r["result"]["runtime_s"] for r in records))
    atomic(out/"pilot.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("method",choices=SPECS)
    p.add_argument("stage",choices=["tokenizer","preflight","pilot"])
    main(**vars(p.parse_args()))
