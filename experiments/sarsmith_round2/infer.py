"""Release-only inference. Validation is a distinct job. No test loader for training."""

from pathlib import Path
import argparse, json, os, time, hashlib, sys, fcntl
from collections import Counter
import pandas as pd, torch
from sarsmith_model.round2 import MODULES
from sarsmith_model.round2_training import digest
from sarsmith_model.round2_decode import own, hf_call, LIMITS
from sarsmith_model.backbone import build_arm
from experiments.sarsmith_round2.train import resolve, verify


def queries(root, scope):
    split = "validation" if scope == "qualification" else "test"
    d = pd.read_parquet(
        Path(root) / "dataset" / (split + ".parquet"),
        columns=["X", "G", "query", "core", "prompt_group_M2", "eligible", "partition"],
    )
    if set(d.partition) != {split}:
        raise ValueError("partition")
    if scope in ("qualification", "common"):
        u = d[d.core].copy()
        u["query_id"] = u.prompt_group_M2
    elif scope in ("extended", "parent_only"):
        u = d[
            d.eligible & ((d.G == "") if scope == "parent_only" else (d.G != ""))
        ].copy()
        u["query_id"] = u["query"]
    else:
        raise ValueError(scope)
    records = u[["query_id", "X", "G"]].drop_duplicates().sort_values("query_id")
    if (
        not records.query_id.is_unique
        or len(records)
        != {
            "qualification": 308,
            "common": 520,
            "extended": 4120,
            "parent_only": len(records),
        }[scope]
    ):
        raise ValueError("query census")
    return records.to_dict("records")


def qualify(paths, expected):
    docs = [json.loads(Path(f).read_text()) for f in paths]
    if (
        len(expected) != 308
        or len(docs) != 308
        or {d["query_id"] for d in docs} != set(expected)
    ):
        raise ValueError("common validation incomplete")
    if (
        len(
            {
                (d["checkpoint"], d["model"], json.dumps(d["decode"], sort_keys=True))
                for d in docs
            }
        )
        != 1
    ):
        raise ValueError("mixed qualification")
    rows = []
    for d in docs:
        if [a["attempt_index"] for a in d["attempts"]] != list(range(10)):
            raise ValueError("missing slots")
        for call in d["calls"].values():
            rows.append(
                dict(
                    query=d["query_id"],
                    parent_length=len(d["inputs"]["X"]),
                    task=call["task"],
                    tokens=call["n_new_tokens"],
                    truncated=call["hit_token_limit"],
                    strict=bool(call["fields"]),
                    seconds=call["runtime"],
                )
            )
    df = pd.DataFrame(rows)
    df["length_stratum"] = pd.cut(
        df.parent_length,
        [0, 50, 100, 150, float("inf")],
        labels=["1–50", "51–100", "101–150", "151+"],
    )
    summary = (
        df.groupby(["task", "length_stratum"], observed=True)
        .agg(
            calls=("tokens", "size"),
            truncations=("truncated", "sum"),
            strict=("strict", "sum"),
            median=("tokens", "median"),
            p95=("tokens", lambda z: z.quantile(0.95)),
            maximum=("tokens", "max"),
            seconds=("seconds", "sum"),
        )
        .reset_index()
    )
    ok = set(df.task) == (
        {"Y"}
        if docs[0]["model"] == "A1"
        else {"H", "S", "Y"}
        if "H" in set(df.task)
        else {"HSY"}
    ) and bool((df.groupby("task").truncated.mean() <= 0.01).all())
    return summary, ok


def main(args):
    root = Path(args.root)
    src = Path(args.training) / args.name
    a, release = resolve(root, args.name, "production")
    verify(root)
    approved = release["generators"][a.name]
    if not approved.get("selection_complete") or not approved.get("checkpoint"):
        raise PermissionError("selection")
    if args.scope != "qualification" and not all(
        release.get(k) is True
        for k in [
            "validation_passed",
            "selections_frozen",
            "decoding_frozen",
            "metric_lock",
            "test_authorized",
        ]
    ):
        raise PermissionError("test locked")
    if release["limits"] != LIMITS:
        raise ValueError("decode mismatch")
    for file, h in release["weights"].items():
        if digest(Path(args.model) / file) != h:
            raise ValueError("checkpoint")
    fingerprint = digest(src / "best.pt")
    if fingerprint != approved["checkpoint"]:
        raise ValueError("generator fingerprint")
    rows = queries(root, args.scope)
    assignment = json.loads(Path(args.assignment).read_text())
    if (
        assignment["owner"] != args.owner
        or assignment["scope"] != args.scope
        or assignment["name"] != a.name
        or assignment["checkpoint"] != fingerprint
    ):
        raise PermissionError("assignment")
    start, end = assignment["bounds"]
    if not 0 <= start < end <= len(rows):
        raise ValueError("range")
    rows = rows[start:end]
    if [r["query_id"] for r in rows] != assignment["ids"]:
        raise ValueError("shard membership")
    state = torch.load(src / "best.pt", map_location="cpu", weights_only=True)
    if state["identity"]["mode"] != "production" or state["identity"]["arm"] != vars(a):
        raise ValueError("not a production checkpoint")
    model, tok, ev = build_arm(
        args.model,
        ["shared"] + (["taskH", "taskS", "taskY"] if a.specialized else []),
        a.rank,
        a.rank * 2,
        0.05,
        MODULES,
        checkpointing=False,
        verbose=False,
    )
    params = {n: w for n, w in model.named_parameters() if "lora_" in n}
    if set(params) != {k for k in state["params"] if not k.startswith("head.")}:
        raise ValueError("adapter keys")
    with torch.no_grad():
        for k, w in params.items():
            w.copy_(state["params"][k])
    del state
    call = hf_call(model, tok, a)
    for r in rows:
        out = own(Path(args.out) / args.scope, a, r, fingerprint, call, 10)
        print(
            json.dumps(
                dict(
                    arm=a.name,
                    id=out["query_id"],
                    count=len(out["attempts"]),
                    tokens=sum(c["n_new_tokens"] for c in out["calls"].values()),
                    peak=torch.cuda.max_memory_allocated(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in [
        "root",
        "training",
        "name",
        "scope",
        "model",
        "owner",
        "assignment",
        "out",
    ]:
        ap.add_argument("--" + key, required=True)
    main(ap.parse_args())
