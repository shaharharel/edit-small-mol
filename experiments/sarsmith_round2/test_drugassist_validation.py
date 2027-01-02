"""No generated molecules, neural workers or production reads required."""
from types import SimpleNamespace
from dataclasses import asdict
import json
import pytest
import drugassist_validation as runner


def record(q="q",i=0):
    x="c1ccccc1"
    g="Preserve target selectivity."
    task=dict(query_id=q,X=x,G=g,ids=[1,3,4],prompt=runner.client.render(x,g),
              decoding=runner.client.decode(x,False).as_dict())
    record=dict(metadata=dict(runner.identity(task,i),torch="2.9.1+cu128",gpu="NVIDIA A100",
                              transformers="4.57.6"),
                result=dict(text="CCOc1ccccc1",n_prompt_tokens=3,n_new_tokens=12,runtime_s=.1,
                            hit_token_limit=False,error=""))
    record["parsed"]=asdict(runner.client.parse_benchmark_product(record["result"]["text"],allow_tier3=True))
    return task,record


def test_verified_pilot():
    task,r=record()
    assert runner.verify(json.loads(json.dumps(r)),task,0,True).ok
    assert runner.identity(task,1)["seed"]!=r["metadata"]["seed"]
    assert "Preserve target selectivity." in task["prompt"]
    assert not task["prompt"].startswith("<s>")
    assert runner.client.decode("C"*257,False).max_new_tokens==2304
    assert runner.client.decode("C"*256,False).max_new_tokens==400


@pytest.mark.parametrize("section,key,value",[
    ("metadata","seed",0),("metadata","prompt","omitted objective"),
    ("metadata","ids",[1,1,3]),("metadata","gpu","V100"),
    ("metadata","transformers","5.9.0"),("result","error","OOM"),
    ("result","hit_token_limit",True),("parsed","smiles","CC"),
])
def test_mismatches_block_production(section,key,value):
    task,r=record()
    r[section][key]=value
    with pytest.raises(ValueError):
        runner.verify(r,task,0,True)


def test_resume_and_reuse(tmp_path,monkeypatch):
    task,r=record()
    calls=[]
    def generate(prompt,decoding,seed):
        calls.append(seed)
        from sarsmith_eval.baselines.lm.backends import GenerationResult
        return GenerationResult(**r["result"])
    be=SimpleNamespace(model=type("LlamaForCausalLM",(),{})(),generate=generate)
    monkeypatch.setattr(runner,"preflight",lambda *a:(be,{"q":task},["q"],["q"]))
    monkeypatch.setattr(runner,"qualify",lambda *a:({("q",i):record(i=i)[1] for i in range(2)},{}))
    monkeypatch.setattr(runner.client.torch.cuda,"get_device_name",lambda:"A100")
    monkeypatch.setattr(runner.client.torch,"__version__","2.9.1")
    monkeypatch.setattr(runner.client.transformers,"__version__","4.57.6")
    args=SimpleNamespace(mode="run",dataset=None,weights=None,pilot=None,shard=0,shards=1,
                         output=tmp_path/"generated",seconds=0)
    assert runner.execute(args)==75 and not calls
    args.seconds=60
    assert runner.execute(args)==0 and len(calls)==18
    raw=(args.output/"q.json").read_bytes()
    assert runner.execute(args)==0 and len(calls)==18
    assert (args.output/"q.json").read_bytes()==raw
    assert len(json.loads(raw)["attempts"])==20
    args.shards=2
    with pytest.raises(ValueError):
        runner.execute(args)


def test_v2_suffix_only_for_long_parents():
    task,r=record()
    task["X"]="C"*257
    r["metadata"]["X"]=task["X"]
    with pytest.raises(ValueError,match="suffix mismatch"):
        runner.verify(r,task,0,True)
    r["metadata"].update(soft_suffix=runner.client.digest(runner.Path(runner.drugassist_suffix.__file__)),
                         retry=runner.client.digest(runner.IMPLEMENTATION.with_name("drugassist_retry.py")))
    assert runner.verify(r,task,0,True).ok
    reference=runner.IMPLEMENTATION.with_name("expand19.py").read_text()
    suffix=runner.Path(runner.drugassist_suffix.__file__).read_text().split("class SuffixPenalty:",1)[1]
    assert suffix.strip()==reference.split("class SuffixPenalty:",1)[1].split("def main(base,path):",1)[0].strip()


def test_calibration_is_temperature_only_and_uses_new_model_id():
    import copy
    task,_=record()
    before=copy.deepcopy(task)
    demo=dict(task,G=None)
    runner.calibration_tasks(dict(q=task,demo=demo))
    assert demo["decoding"]==before["decoding"]
    assert task["arm"]=="DrugAssist-client-v3"
    assert task["decoding"]["temperature"]==0.7
    assert {k for k,v in before["decoding"].items()
            if task["decoding"][k]!=v}=={"source","temperature"}
    assert all(before[k]==task[k] for k in before if k!="decoding")
    assert runner.identity(task,1)["seed"]==runner.identity(before,1)["seed"]


def test_calibrated_fresh_and_resume(tmp_path,monkeypatch):
    task,r=record()
    runner.calibration_tasks({"q":task})
    calls=[]
    def generate(prompt,decoding,seed):
        calls.append((prompt,decoding.temperature,seed))
        from sarsmith_eval.baselines.lm.backends import GenerationResult
        return GenerationResult(**r["result"])
    be=SimpleNamespace(model=type("LlamaForCausalLM",(),{})(),generate=generate)
    monkeypatch.setattr(runner.client.torch.cuda,"get_device_name",lambda:"A100")
    monkeypatch.setattr(runner.client.torch,"__version__","2.9.1")
    monkeypatch.setattr(runner.client.transformers,"__version__","4.57.6")
    r0=runner.draw(be,task,0,"A100")
    assert runner.verify(r0,task,0,True).ok
    assert runner.render_attempt(r0,True)["attempt_id"]=="DrugAssist-client-v3/q/0"
    assert calls==[(task["prompt"],0.7,runner.identity(task,0)["seed"])]
    with pytest.raises(ValueError,match="mismatch"):
        runner.verify(r0,record()[0],0,True)


def test_v4_suffix_penalizes_generated_motif_only():
    import drugassist_v4_suffix as v4
    torch = runner.client.torch
    # Three prompt copies must have no effect on the generated sequence.
    proc = v4.SuffixPenalty(48)
    seq = torch.arange(16).repeat(6).unsqueeze(0)
    for stop in range(48, 97):
        logits = proc(seq[:, :stop], torch.zeros(1, 20))
        assert torch.isfinite(logits).all()
        if stop < 96:
            assert not logits.any()
        else:
            assert logits[0, 0] == -3 and torch.count_nonzero(logits) == 1
