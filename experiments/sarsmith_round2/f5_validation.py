"""Versioned F5 validation. Keep suffix-v7 untouched and preserve its identical short-input draws."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import signal
import torch

from frozen_wave import (FrozenArm, atomic, audit, check_runtime, decode, digest,
                         limits_for, load_backbone, load_tokenizer, panel, queries,
                         resolve, verify_saved)
from expand19 import wrap

PROTOCOL = "suffix-v8-F5"
PILOT = 16


def policy(x):
    # A new sensitivity arm. Every long input, regardless of its old result.
    limits = limits_for(x)
    if len(x) > 256:
        limits["H"] = 512
    return limits


def receipt(base, name, root, pin, rows):
    prior = base / "F5-v7"
    record = json.loads((prior / "study.json").read_bytes())
    assert name == "F5" and record["protocol"] == "suffix-v7"
    assert record["checkpoint"] == pin and record["eligibility"] == "len(X)>256"
    assert record["driver"] == digest(Path(__file__).with_name("expand19.py"))
    assert set(record["hashes"]) == {r["query_id"] for r in rows[:PILOT]}
    assert all(digest(prior / (q + ".json")) == h for q,h in record["hashes"].items())
    return record


def run(base, path, stage):
    root, name = base / "input", "F5"
    folder = base / PROTOCOL / name
    folder.mkdir(exist_ok=True, parents=True)
    lock = (folder / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = []
    signal.signal(signal.SIGUSR1, lambda *_:stop.append(True))
    ref, release = resolve(root, "A5", "production")
    assert not release.get("test_authorized")
    manifest = {name:sha for sha,name in (line.split() for line in (root / "dataset/SHA256SUMS").read_text().splitlines())}
    assert digest(root / "dataset/validation.parquet") == manifest["validation.parquet"]
    rows = panel(queries(root, "qualification"))
    assert len(rows)==308 and max(len(r["X"]) for r in rows[:PILOT]) == 743
    pin = hashlib.sha256(json.dumps(release["weights"],sort_keys=True).encode()).hexdigest()
    tok = load_tokenizer(path)
    arm = FrozenArm("F5", "A5")
    here = Path(__file__).parent
    identity = dict(protocol=PROTOCOL, checkpoint=pin, validation=manifest["validation.parquet"],
                    code={f:digest(here/f) for f in ("f5_validation.py","expand19.py","frozen_wave.py","validation20.py")},
                    decoder=digest(Path(decode.__file__)))
    gate = folder / "study.json"
    if stage == "full":
        approved = json.loads(gate.read_bytes())
        assert approved["identity"] == identity and approved["checks"]["passed"]
        assert "A100" in approved["gpu"]
        assert set(approved["hashes"]) == {r["query_id"] for r in rows[:PILOT]}
        assert all(digest(folder / (q + ".json")) == h for q,h in approved["hashes"].items())
    else:
        rows = rows[:PILOT]
        receipt(base, name, root, pin, rows)
        previous = []
        for r in rows:
            old = json.loads((base / "F5-v7" / (r["query_id"] + ".json")).read_bytes())
            decode.LIMITS.update(limits_for(r["X"]))
            verify_saved(old, arm, r, pin, tok, 20)
            previous.append(old)
        assert audit(previous,ref) == json.loads((base / "F5-v7/study.json").read_text())["checks"]
        if stage == "preflight":
            print("Verified 16 F5 validation trajectories. Long-input reruns:",
                  sum(len(r["X"])>256 for r in rows),flush=True)
            return 0
    gpu = torch.cuda.get_device_name()
    if stage == "pilot":
        assert "A100" in gpu
    check_runtime(path, folder, release, False, gpu)
    model = load_backbone(path).eval()
    assert not getattr(model, "peft_config", None)
    assert all("lora_" not in n and not p.requires_grad for n,p in model.named_parameters())
    call = decode.hf_call(model, tok, arm)
    docs = []
    for i,r in enumerate(rows):
        if stop:
            return 75
        q = r["query_id"]
        f = folder / (q + ".json")
        decode.LIMITS.update(policy(r["X"]))
        if f.exists():
            d = json.loads(f.read_bytes())
        elif stage == "pilot" and len(r["X"]) <= 256:
            d = previous[i]
            atomic(f, d)
        elif len(r["X"]) > 256:
            original = wrap(model)
            try:
                d = decode.own(folder.parent, arm, r, pin, call, 20)
            finally:
                model.generate = original
        else:
            d = decode.own(folder.parent, arm, r, pin, call, 20)
        verify_saved(d, arm, r, pin, tok, 20)
        assert d["inputs"] == {k:r[k] for k in "XG"}
        docs.append(json.loads(f.read_bytes()))
        print(PROTOCOL,len(docs),q,flush=True)
        if stage == "full" and i+1 == PILOT:
            assert audit(docs,ref) == approved["checks"]
    checks = audit(docs,ref)
    out = gate if stage == "pilot" else folder / "qualification.json"
    atomic(out, dict(identity=identity,protocol=PROTOCOL,checkpoint=pin,gpu=gpu,checks=checks,
                     hashes={r["query_id"]:digest(folder/(r["query_id"]+".json")) for r in rows}))
    print(checks,flush=True)
    return 0 if checks["passed"] else 42


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("weights")
    p.add_argument("stage",choices=["preflight","pilot","full"])
    a=p.parse_args()
    raise SystemExit(run(a.base,a.weights,a.stage))
