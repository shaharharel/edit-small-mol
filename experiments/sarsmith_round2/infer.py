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
            "parent_only": 1566,
        }[scope]
    ):
        raise ValueError("query census")
    return records.to_dict("records")


def verify_saved(doc, arm, row, checkpoint, tokenizer, k, protocol="wave1-v4"):
    """Reconstruct the entire call graph from recorded tokens, never sample."""
    from sarsmith_model.round2 import prompt, IM_END_ID
    from sarsmith_model.round2_decode import trajectory

    calls = {(c["task"], c["seed"]): c for c in doc["calls"].values()}
    if len(calls) != len(doc["calls"]):
        raise ValueError("duplicate seed")

    def read(visible, task, context, seed):
        c = calls.pop((task, seed), None)
        if not c or c["context"] != context:
            raise ValueError("call lineage")
        x = prompt(tokenizer, visible, task, context, protocol)
        ids = c["ids"]
        if (
            x != c["prompt"]
            or len(tokenizer.encode(x, add_special_tokens=False))
            != c["n_prompt_tokens"]
            or not ids
            or len(ids) != c["n_new_tokens"]
            or len(ids) > LIMITS[task]
            or IM_END_ID in ids[:-1]
            or (ids[-1] != IM_END_ID and len(ids) != LIMITS[task])
            or (ids[-1] != IM_END_ID) != c["hit_token_limit"]
            or tokenizer.decode(ids, skip_special_tokens=False) != c["raw_text"]
        ):
            raise ValueError("token or prompt mismatch")
        return {
            key: c[key]
            for key in (
                "ids",
                "prompt",
                "raw_text",
                "n_new_tokens",
                "n_prompt_tokens",
                "hit_token_limit",
                "runtime",
            )
        }

    rebuilt = trajectory(arm, row, checkpoint, read, k, protocol)
    if calls or doc != rebuilt:
        raise ValueError("saved trajectory mismatch")


def qualify(paths, expected, arm, checkpoint, tokenizer, k=10, *, limits_for=None):
    if k not in (10, 20):
        raise ValueError("unsupported qualification budget")
    expected = {r["query_id"]: r for r in expected}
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
                (d["checkpoint"], d["model"], json.dumps({key:value for key,value in d["decode"].items() if key!="limits" or limits_for is None}, sort_keys=True))
                for d in docs
            }
        )
        != 1
    ):
        raise ValueError("mixed qualification")
    rows = []
    for d in docs:
        original=dict(LIMITS)
        try:
            if limits_for is not None:
                policy=limits_for(expected[d["query_id"]]["X"])
                if policy!=d["decode"]["limits"]:
                    raise ValueError("wrong length policy")
                LIMITS.update(policy)
            verify_saved(d, arm, expected[d["query_id"]], checkpoint, tokenizer, k)
        finally:
            LIMITS.clear()
            LIMITS.update(original)
        if [a["attempt_index"] for a in d["attempts"]] != list(range(k)):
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
    required = {"Y"} if arm.mode == "A1" else {"H", "S", "Y"} if arm.hier else {"HSY"}
    ok = set(df.task) == required and bool(
        (df.groupby("task").truncated.mean() <= 0.01).all()
    )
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
    from experiments.sarsmith_round2.runtime import check_runtime

    check_runtime(args.model, args.out, release, False, torch.cuda.get_device_name())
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
    if a.name=="D4":
        from sarsmith_model.film import restore_film
        restore_film(model,state["params"])
        params.update({"film."+k:v for k,v in model.change.layers.named_parameters()})
    if a.name=="D2":
        from sarsmith_model.change_condition import restore_change
        restore_change(model,state["params"])
        params["change.weight"]=model.change.projection.weight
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
