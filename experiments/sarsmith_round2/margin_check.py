"""Isolate verified negatives when natural minibatches contain no eligible anchors."""

import json, sys, random, torch
from pathlib import Path
from sarsmith_model.round2 import (
    Arm,
    SEED,
    MODULES,
    epoch,
    code,
    encode,
    forward,
    margin,
)
from sarsmith_model.round2_training import Engine, digest
from sarsmith_model.backbone import build_arm


def prepare(root):
    import pandas as pd

    frame = pd.read_parquet(root / "dataset/train.parquet")
    order = epoch(frame[frame.eligible].to_dict("records"), Arm("A4"), 0)
    sampled = {r["pair_uid"] for r, m in order if "Y" in m}
    pools = {"C1": {}, "C2": {}}
    path = root / "v3/pairs.jsonl"
    for line in path.read_text().splitlines():
        x = json.loads(line)
        if x["reason"] == "accepted" and not x["heldout"] and x["anchor"] in sampled:
            pools[x["mode"]].setdefault(x["anchor"], x["wrong"])
    common = set(pools["C1"]) & set(pools["C2"])
    rate = min(map(len, pools.values()))
    assert rate == 11
    out = {}
    for arm, pool in pools.items():
        ids = sorted(pool, key=lambda uid: (uid not in common, code(SEED, 0, uid)))[
            :rate
        ]
        group = sorted(order, key=lambda x: x[0]["pair_uid"] not in ids)[:16]
        assert {
            r["pair_uid"] for r, m in group if r["pair_uid"] in ids and "Y" in m
        } == set(ids)
        out[arm] = dict(
            ledger=digest(path), group=group, negative={k: pool[k] for k in ids}
        )
    (root / "margin_check.json").write_text(json.dumps(out, allow_nan=False))


def emit(**x):
    print(json.dumps(x, allow_nan=False), flush=True)


def run(name, modelpath):
    assert name in ("C1", "C2")
    data = json.loads(Path("../margin_check.json").read_text())[name]
    group = data["group"]
    neg = data["negative"]
    assert (
        len(group) == 16
        and len(neg) == 11
        and all(r["partition"] == "train" and r["eligible"] for r, _ in group)
    )
    random.seed(SEED)
    torch.manual_seed(SEED)
    model, tok, _ = build_arm(
        modelpath, ["shared"], 32, 64, 0.05, MODULES, verbose=False
    )
    arm = Arm(name, "A4")
    engine = Engine(model, tok, arm, 10, negative=neg)
    emit(arm=name, source=data["ledger"], selected=sorted(neg))

    @torch.no_grad()
    def measure():
        model.eval()
        observations = []
        for r, m in group:
            uid = r["pair_uid"]
            if uid not in neg:
                continue
            good, bad = [
                next(encode(tok, row, arm, "Y")) for row in [r, dict(r, S=neg[uid])]
            ]

            def labels(z):
                return [x for x, k in zip(z["ids"], z["labels"]) if k == "Y"]

            assert (
                labels(good) == labels(bad)
                and labels(good)
                and good["ids"] != bad["ids"]
            )
            a, b = [forward(model, arm, z)[0]["Y"].mean() for z in (good, bad)]
            observations.append(
                dict(
                    uid=uid,
                    correct=float(a),
                    wrong=float(b),
                    gap=float(b - a),
                    hinge=float(margin(a, b)),
                )
            )
        assert len(observations) == 11
        emit(
            step=engine.step,
            pairs=observations,
            mean_hinge=sum(x["hinge"] for x in observations) / len(observations),
        )

    measure()
    for _ in range(10):
        u = engine.batch(group, True)
        assert u["negatives"] == 11 and u["grad_norm"] > 0
        emit(
            phase="update",
            loss=u.pop("content"),
            peak=torch.cuda.max_memory_allocated(),
            **u,
        )
    measure()
    emit(done=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        run(*sys.argv[1:3])
