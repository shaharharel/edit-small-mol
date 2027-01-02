"""Validation-only, client-matched DrugAssist. Reuse the A100 pilot's first two draws."""
import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import drugassist_client as client
import drugassist_suffix
from sarsmith_eval.molkey import accept_generated, mol_key

MODEL = "DrugAssist-client-v2"
CLIENT_SHA = "1e7b734e9de491dfeb7c081009f921bffd4326eae4cc9756b8472edd2736cd56"
CHECKPOINT = client.DRUGASSIST.checkpoint
IMPLEMENTATION = Path(__file__)
AUX = {
    "config.json": "bc8f1cf5c994dc90545ac4f530b67d2f8ace038f2dadbf6e28bcc4139eee1546",
    "generation_config.json": "5cd1b9f2b163a62f1c2e32d09add4af0e700a4284367f309d8ef0c4bb8db243f",
    "pytorch_model.bin.index.json": "638a47d3a1d84fd6f369706cbddb03cf0e1d7c9000d5d461a56e4cb24928f12a",
    "tokenizer_config.json": "75368c71265f3bbe4b928de35e429b05a52695c672900d550ef071c543aee9c3",
    "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def preflight(dataset, weights, full):
    check(__debug__ and client.digest(Path(client.__file__)) == CLIENT_SHA, "client drift or -O")
    for name, h in AUX.items():
        check(client.digest(weights/name) == h, name)
    for w in CHECKPOINT.weight_files:
        path = weights/w.path
        check(path.stat().st_size == w.size_bytes, w.path)
        if full:
            check(client.digest(path) == w.sha256, w.path)
    check(not list(weights.glob("*.safetensors*")) and not (weights/"adapter_config.json").exists(),
          "unexpected alternative weights")
    pilot = client.population(dataset)
    df = client.pd.read_parquet(dataset, columns=["prompt_group_M2","X","G","core"])
    raw = df[df.core][["prompt_group_M2","X","G"]].drop_duplicates()
    qs = sorted(raw.itertuples(index=False,name=None))
    check(len(qs)==308 and {q for q,_,_ in pilot} <= {q for q,_,_ in qs}, "validation population")
    be = client.HFCausalBackend(str(weights),checkpoint_id=CHECKPOINT.checkpoint_id,
                                device="cuda",dtype="float16",local_files_only=True)
    tok = client.transformers.LlamaTokenizer.from_pretrained(str(weights),legacy=True,local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    be._tok = tok
    ctx = client.transformers.AutoConfig.from_pretrained(str(weights),local_files_only=True).max_position_embeddings
    tasks = {}
    for q,x,g in [(f"demo{i}",x,None) for i,x in enumerate(client.DEMOS)] + qs:
        prompt = client.render(x,g)
        cfg = client.decode(x,g is None)
        ids = tok(prompt)["input_ids"]
        check(x in prompt and (g is None or (g.strip() and g in prompt)), q)
        check(tok.eos_token_id==2 and ids[0]==tok.bos_token_id==1 and ids.count(1)==1, q)
        check(len(ids)<=cfg.max_prompt_tokens and len(ids)+cfg.max_new_tokens<=ctx and cfg.do_sample,q)
        tasks[q] = dict(query_id=q,X=x,G=g,prompt=prompt,ids=ids,decoding=cfg.as_dict(),
                        checkpoint=CHECKPOINT.revision,implementation=CLIENT_SHA,validation=client.VALIDATION)
    check(hashlib.sha256(canonical(tasks)).hexdigest()==
          "97e8d7bef3bf5b5af5b359de0bc10fb17d5ed98b29b7fe45cbd9b5217f7f3db9",
          "full validation tokenization, prompt or decoding drift")
    print("verified inputs",len(qs),"maximum prompt",max(len(x["ids"]) for x in tasks.values()),flush=True)
    return be,tasks,[q for q,_,_ in qs],[q for q,_,_ in pilot]


ARM = "DrugAssist-client-v3"


def calibrated(x):
    """Change only temperature from the v2 client path, including the peptide."""
    return replace(client.decode(x,False),temperature=.7,
                   source=ARM+": v2 plus temperature 0.7, validation calibration")


def calibration_tasks(tasks):
    for task in tasks.values():
        if task["G"] is not None:
            task.update(decoding=calibrated(task["X"]).as_dict(),arm=ARM)


def identity(task,i):
    return dict(task,attempt=i,seed=client.attempt_seed(task["query_id"],"DrugAssist-client",20261222,i))


def verify(record, task, i, pilot=False):
    meta = record["metadata"]
    expected = identity(task,i)
    check(canonical({k:meta[k] for k in expected})==canonical(expected),"input or seed mismatch")
    validate_long = len(task.get("X","")) > 256
    check(meta.get("soft_suffix")==(
        client.digest(Path(drugassist_suffix.__file__)) if validate_long else None), "suffix mismatch")
    if pilot and task.get("arm"):
        check(meta["runner"]==client.digest(IMPLEMENTATION), "calibration implementation drift")
    elif pilot and validate_long:
        check(meta.get("retry")==client.digest(IMPLEMENTATION.with_name("drugassist_retry.py")), "retry mismatch")
    if pilot:
        check("A100" in meta["gpu"],"not A100 evidence")
    else:
        check(meta["runner"]==client.digest(IMPLEMENTATION),"different runner")
    check(meta["transformers"]=="4.57.6" and meta["torch"].split("+")[0]=="2.9.1","backend parity")
    r = record["result"]
    check(not r["error"] and r["runtime_s"]>0 and r["n_prompt_tokens"]==len(task["ids"]),"backend error")
    budget = task["decoding"]["max_new_tokens"]
    check(0<r["n_new_tokens"]<=budget and r["hit_token_limit"]==(r["n_new_tokens"]==budget),"length mismatch")
    parsed = client.parse_benchmark_product(r["text"],allow_tier3=True)
    check(canonical(record["parsed"])==canonical(asdict(parsed)), "parser mismatch")
    return accept_generated(parsed.smiles or "")


def qualify(folder,tasks,pilot):
    summary = json.loads((folder/"pilot.json").read_bytes())
    records = {}
    capped = valid = copies = duplicate = distinct = tokens = 0
    seconds = 0.
    expected = {"pilot.json"}
    for q in [f"demo{i}" for i in range(3)] + pilot:
        demo = q.startswith("demo")
        unique = set()
        for i in range(1 if demo else 2):
            name = f"{q}-{i}.json"
            expected.add(name)
            r = json.loads((folder/name).read_bytes())
            y = verify(r,tasks[q],i,True)
            info = r["result"]
            if demo:
                check(y.ok and not info["hit_token_limit"],"failed upstream demo "+q)
                continue
            capped += info["hit_token_limit"]
            valid += y.ok
            tokens += info["n_new_tokens"]
            seconds += info["runtime_s"]
            if y.ok:
                copies += y.key==mol_key(tasks[q]["X"]).key
                duplicate += y.key in unique
                unique.add(y.key)
            records[q,i] = r
        if not demo:
            distinct += len(unique)>1
    check({f.name for f in folder.glob("*.json")}==expected,"mixed pilot artifacts")
    check(len(records)==summary["attempts"]==32 and capped==summary["truncated"]
          and abs(seconds-summary["elapsed_generation"])<1e-5, "pilot aggregate mismatch")

    # Distinguish evidence of actual sampling from molecular success. A native
    # stochastic model can vary its prose while producing identical structures.
    varied=sum(records[q,0]["result"]["text"]!=records[q,1]["result"]["text"] for q in pilot)
    check(len({r["metadata"]["seed"] for r in records.values()})==32 and varied>0, "unverified sampling")

    receipt = dict(validation=client.VALIDATION,model=tasks[pilot[0]].get("arm",MODEL),checkpoint=CHECKPOINT.revision,
                   demos=3,validation_attempts=len(records),truncated=capped,valid=valid,
                   copies=copies,duplicates=duplicate,queries_with_distinct_valid_draws=distinct,
                   distinct_raw_pairs=varied, duplicate_warning=not distinct,
                   long_inputs="All parents over 256 characters use "+drugassist_suffix.__name__+".SuffixPenalty",
                   generated_tokens=tokens,seconds=seconds,estimated_remaining_a100_hours=seconds*6128/32/3600,
                   files={name:client.digest(folder/name) for name in sorted(expected)})
    print("technical audit", json.dumps({k:v for k,v in receipt.items() if k!="files"}), flush=True)
    check(capped/32<=.01,"validation truncation exceeds 1%")
    check(valid>0 and copies<valid, "pilot has no valid non-parent product")
    check(distinct>0, "no molecular diversity demonstrated in pilot")
    return records,receipt


def render_attempt(record, pilot):
    meta = record["metadata"]
    r = record["result"]
    i,q = meta["attempt"],meta["query_id"]
    return dict(query_id=q,attempt_index=i,attempt_id=f"{meta.get('arm',MODEL)}/{q}/{i}",raw_text=r["text"],
                seed=meta["seed"],prompt=meta["prompt"],n_new_tokens=r["n_new_tokens"],
                hit_token_limit=r["hit_token_limit"],status=record["parsed"]["status"],
                evidence=record,origin="A100 pilot" if pilot else "production")


def draw(be,task,i,gpu):
    check(be.model.__class__.__name__=="LlamaForCausalLM","wrong model")
    meta=dict(identity(task,i),gpu=gpu,runner=client.digest(IMPLEMENTATION),torch=client.torch.__version__,
              transformers=client.transformers.__version__,job=os.environ.get("SLURM_JOB_ID"))
    cfg=calibrated(task["X"]) if task.get("arm") else client.decode(task["X"],False)
    check(canonical(task["decoding"])==canonical(cfg.as_dict()),"runtime sampling mismatch")
    long = len(task["X"])>256
    if long:
        meta["soft_suffix"]=client.digest(Path(drugassist_suffix.__file__))
        original=drugassist_suffix.wrap(be.model)
    try:
        result=be.generate(task["prompt"],decoding=cfg,seed=meta["seed"])
    finally:
        if long:
            be.model.generate=original
    if result.error:
        raise RuntimeError(result.error)
    parsed=client.parse_benchmark_product(result.text,allow_tier3=True)
    return dict(metadata=meta,result=asdict(result),parsed=asdict(parsed))


def panel_run(be,tasks,pilot,out,demos):
    gpu=client.torch.cuda.get_device_name()
    check("A100" in gpu,"calibration requires A100")
    out.mkdir(exist_ok=True)
    with (out/"pilot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for j in range(3):
            q=f"demo{j}"
            p=demos/f"{q}-0.json"
            record=json.loads(p.read_bytes())
            check(verify(record,tasks[q],0,True).ok,"failed native demo")
            dst=out/p.name
            if dst.exists():
                check(canonical(json.loads(dst.read_bytes()))==canonical(record),"mixed demo")
            else:
                client.atomic(dst,record)
        results=[]
        for q in pilot:
            for i in range(2):
                path=out/f"{q}-{i}.json"
                if path.exists():
                    record=json.loads(path.read_bytes())
                else:
                    record=draw(be,tasks[q],i,gpu)
                    verify(record,tasks[q],i,True)
                    client.atomic(path,record)
                y=verify(record,tasks[q],i,True)
                r=record["result"]
                results.append(r)
                print(q,i,y.ok,r["n_new_tokens"],r["hit_token_limit"],flush=True)
        client.atomic(out/"pilot.json",dict(attempts=len(results),truncated=sum(r["hit_token_limit"] for r in results),
                                          elapsed_generation=sum(r["runtime_s"] for r in results)))
        qualify(out,tasks,pilot)


def execute(args):
    start = time.monotonic()
    be,tasks,qs,pilot = preflight(args.dataset,args.weights,args.mode!="inputs")
    if getattr(args,"calibration",False):
        calibration_tasks(tasks)
    if args.mode=="calibrate":
        check(args.calibration and args.demos,"pass --calibration --demos for separate v3")
        return panel_run(be,tasks,pilot,args.pilot,args.demos)
    if args.mode=="inputs":
        return
    observed,receipt = qualify(args.pilot,tasks,pilot)
    print(json.dumps(receipt,sort_keys=True),flush=True)
    if args.mode=="audit":
        return
    check(args.output and 0<=args.shard<args.shards<=308,"shard arguments")
    check(client.torch.__version__.split("+")[0]=="2.9.1" and client.transformers.__version__=="4.57.6","runtime drift")
    check(shutil.disk_usage(args.output.parent).free>=5*1024**3,"low storage")
    out = args.output
    out.mkdir(exist_ok=True)
    policy = dict(receipt=receipt,runner=client.digest(IMPLEMENTATION),shards=args.shards)
    path = out/"release.json"
    with (out/"release.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            check(canonical(json.loads(path.read_bytes()))==canonical(policy),"release changed")
        else:
            client.atomic(path,policy)
    gpu = client.torch.cuda.get_device_name()
    check(any(n in gpu for n in ("A100","L40S","RTX 6000 Ada","RTX PRO 6000")),gpu)
    for q in qs[args.shard::args.shards]:
        task = tasks[q]
        partial = out/"slots"/q
        partial.mkdir(exist_ok=True,parents=True)
        with (partial/"owner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dst=out/(q+".json")
            slots=[]
            for i in range(20):
                slot=partial/(str(i)+".json")
                reused=(q,i) in observed
                if reused:
                    record=observed[q,i]
                elif slot.is_file():
                    record=json.loads(slot.read_bytes())
                else:
                    check(not dst.exists(),"missing slot for published query")
                    if time.monotonic()-start>=args.seconds:
                        print("budget reached; resume same shard",flush=True)
                        return 75
                    record=draw(be,task,i,gpu)
                    verify(record,task,i)
                    client.atomic(slot,record)
                verify(record,task,i,reused)
                slots.append(render_attempt(record,reused))
            doc=dict(model=task.get("arm",MODEL),query_id=q,inputs={"X":task["X"],"G":task["G"]},checkpoint=CHECKPOINT.revision,
                     attempts=slots,seconds=sum(r["evidence"]["result"]["runtime_s"] for r in slots))
            if dst.exists():
                check(canonical(json.loads(dst.read_bytes()))==canonical(doc),"published query changed")
            else:
                client.atomic(dst,doc)
                print("published",q,len(slots),flush=True)
    return 0


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["inputs","audit","run","calibrate"])
    for arg in ("dataset","weights","pilot","output"):
        p.add_argument("--"+arg,type=Path,required=arg in ("dataset","weights"))
    p.add_argument("--calibration",action="store_true",help="separate temperature 0.7 arm")
    p.add_argument("--demos",type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--seconds",type=int,default=13050)
    p.add_argument("--strong-suffix",action="store_true",help="v4 validation arm, generated-only 16-token context")
    args=p.parse_args()
    if args.strong_suffix:
        if not args.calibration:
            p.error("--strong-suffix requires --calibration")
        import drugassist_v4_suffix as drugassist_suffix
        ARM="DrugAssist-client-v4"
    if args.mode!="inputs" and not args.pilot:
        p.error("--pilot required")
    raise SystemExit(execute(args))
