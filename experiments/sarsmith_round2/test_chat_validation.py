"""Local controls, no model inference or scheduler calls."""
from pathlib import Path
import json
import pytest
import torch
from chat_validation import SPECS, VALIDATION, attempt_seed, gate, digest
from expand19 import SuffixPenalty


@pytest.mark.parametrize("name", ["qwen", "molopt"])
def test_receipt_rejects_clipping_or_changed_seed(tmp_path,name):
    spec=SPECS[name]
    panel=[(f"q{i}","CCO","Improve solubility") for i in range(16)]
    code={n:digest(Path(__file__).with_name(n)) for n in
          ("chat_pilot.py","drugassist_client.py","expand19.py")}
    for q,x,g in [("native-logp",None,None)]+panel:
        for i in range(1 if g is None else 2):
            m=dict(method=spec.method_id,checkpoint=spec.checkpoint.revision,query_id=q,
                   X=x,G=g,prompt=f"{x} {g}",code=code,attempt=i,validation=VALIDATION,
                   seed=attempt_seed(q,spec.method_id,20261222,i),gpu="A100")
            rec=dict(metadata=m,result=dict(error="",hit_token_limit=False),
                     parsed=dict(smiles="CCN"))
            (tmp_path/f"{q}-{i}.json").write_text(json.dumps(rec))
    (tmp_path/"pilot.json").write_text(json.dumps(dict(attempts=32,valid=32,truncated=0)))
    assert len(gate(tmp_path,spec,panel))==64
    f=tmp_path/"q15-1.json"
    d=json.loads(f.read_text())
    d["result"]["hit_token_limit"]=True
    f.write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        gate(tmp_path,spec,panel)
    d["result"]["hit_token_limit"]=False
    d["metadata"]["seed"]+=1
    f.write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        gate(tmp_path,spec,panel)


def test_repeat_penalty_ignores_prompt_and_does_not_force_stop():
    proc=SuffixPenalty(50)
    ids=torch.ones((1,80),dtype=torch.long)
    for n in range(51,78):
        result=proc(ids[:,:n],torch.zeros((1,8)))
        assert result[0,0]==0
        assert torch.isfinite(result).all()
        if n<77:
            assert result[0,1]==0
    assert result[0,1]==-2
    assert torch.count_nonzero(result)==1
