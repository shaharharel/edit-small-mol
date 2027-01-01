from copy import deepcopy
import pytest
from gate_queue import validate, sha, R
import v20_dispatch as dispatch


def test_receipt():
    ids = [str(i) for i in range(8)]
    m = dict(
        arm="A1",
        launch=dict(
            gpu="NVIDIA A100-SXM4-40GB",
            driver=sha(R / "validation20.py"),
            checkpoint="ok",
            ids=ids,
        ),
        hashes=dict.fromkeys(ids, "sha"),
        checks=dict(
            slots=160,
            passed=True,
            strict_valid=151,
            calls={"Y": 160},
            truncated={"Y": 1},
        ),
    )
    meta = dict(checkpoint="ok",identity={"release":{"reviewed_devices":["NVIDIA A100-SXM4-40GB","NVIDIA L40S"]}})
    assert validate(m, "A1", meta)
    for group, key, value in [
        ("launch", "gpu", "NVIDIA H100"),
        ("launch", "driver", "different"),
        ("launch", "checkpoint", "wrong"),
        ("checks", "slots", 159),
        ("checks", "truncated", {"Y": 2}),
        ("checks", "passed", False),
    ]:
        x = deepcopy(m)
        x[group][key] = value
        assert not validate(x, "A1", meta)
    assert not validate(m, "A4", meta)


def test_no_gate_no_submit(monkeypatch, tmp_path):
    monkeypatch.setattr(dispatch, "DEST", tmp_path)
    monkeypatch.setattr(dispatch, "BASE", tmp_path)
    (tmp_path / "status.csv").write_text(
        "arm,state\n" + "".join(a + ",complete\n" for a in dispatch.ARMS)
    )

    def remote(cmd):
        assert "sbatch " not in cmd and "scontrol release" not in cmd
        if "claim-*/id" in cmd:
            return "claim-B2/id 41970770"
        if "squeue" in cmd:
            return "41970770|v20-B2|PENDING|JobHeldUser"
        return ""

    monkeypatch.setattr(dispatch, "biu", remote)
    dispatch.tick()
