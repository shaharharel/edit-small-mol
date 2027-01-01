"""Synthetic slots only. No benchmark outputs are written."""

import pytest
from v20_score import *
from sarsmith_model.round2 import FIELDS, IM_END_ID, prompt
from sarsmith_model.round2_decode import trajectory
from validation20 import audit


@pytest.mark.parametrize("name", ["A1", "A2", "A3", "A6"])
def test_qualified_stream(name):
    tok = load_tokenizer(
        str(
            next(
                (
                    Path.home()
                    / ".cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots"
                ).glob("b3b1d21*")
            )
        )
    )
    arm = Arm(name)
    example = queries(BASE.parent, "qualification")[0]

    def call(v, t, c, s):
        x = prompt(tok, v, t, c)
        raw = "".join(f"<{FIELDS[f]}>CC</{FIELDS[f]}>" for f in t)
        ids = tok.encode(raw, add_special_tokens=False) + [IM_END_ID]
        return dict(
            prompt=x,
            raw_text=tok.decode(ids, skip_special_tokens=False),
            ids=ids,
            n_new_tokens=len(ids),
            n_prompt_tokens=len(tok.encode(x, add_special_tokens=False)),
            hit_token_limit=False,
            runtime=1.0,
        )

    d = trajectory(arm, example, "abc", call, 20)
    verify_saved(d, arm, example, "abc", tok, 20)
    assert audit([d], arm)["passed"]
    assert len(d["calls"]) == (35 if arm.hier else 20)
    scored = list(
        measure(d, references()[example["query_id"]], [("example", "strategy")])
    )
    assert [x["K"] for x in scored] == [1, 2, 5, 10, 20]
    assert scored[-1]["calls"] == len(d["calls"])
    json.dumps(scored, default=lambda v: v.item())


@pytest.mark.parametrize("name", ["A1", "A2", "A3", "A6"])
def test_branch_batch(name):
    from branch_batch import branch

    arm = Arm(name)
    rows = queries(BASE.parent, "qualification")[:3]

    def call(v, t, c, s):
        raw = "".join(f"<{FIELDS[f]}>{s}</{FIELDS[f]}>" for f in t)
        return dict(raw_text=raw if s % 4 else "", runtime=1.0)

    gold = [trajectory(arm, r, "abc", call, 20) for r in rows]
    for width in (1, 4, 16):
        assert gold == branch(arm, rows, "abc", lambda b: [call(*x) for x in b], width)


def test_input_only_length_policy():
    from validation20 import limits_for
    assert limits_for('C'*256)==dict(H=256,S=256,Y=768,HSY=1280)
    assert limits_for('C'*257)==dict(H=256,S=256,Y=2304,HSY=2816)
    assert limits_for('C'*743)==limits_for('C'*257)
