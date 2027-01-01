"""Ordered, prefix-stable generation. Only X and G are visible to the backend."""

import hashlib, json, re, os, fcntl, time, shutil
from pathlib import Path
from .round2 import FIELDS, code, SEED, prompt, route, IM_END_ID

LIMITS = {"H": 256, "S": 256, "Y": 192, "HSY": 384}


def extract(raw, task):
    s = raw.removesuffix("<|im_end|>").strip()
    out = {}
    for k in task:
        t = FIELDS[k]
        m = re.match("<" + t + ">([^<>]+)</" + t + ">", s, re.S)
        if not m or not m[1].strip():
            return {}
        out[k] = m[1].strip()
        s = s[m.end() :].strip()
    return out if not s else {}


def hf_call(model, tok, arm, protocol="wave1-v4"):
    import torch

    model.eval()
    model.gradient_checkpointing_disable()

    @torch.inference_mode()
    def call(row, task, ctx, seed):
        route(model, arm, task)
        p = prompt(tok, row, task, ctx, protocol)
        x = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
        n = x.input_ids.shape[1]
        if n + LIMITS[task] > model.config.max_position_embeddings:
            raise ValueError("context overflow")
        t = time.monotonic()
        from contextlib import nullcontext
        hook = nullcontext()
        if arm.name in ("D2","D4") and task=="Y":
            hook=model.change.generation(model.get_base_model(),tok.encode("<product>",add_special_tokens=False))
        with hook, torch.random.fork_rng(devices=[model.device.index]):
            torch.manual_seed(seed)
            y = model.generate(
                **x,
                max_new_tokens=LIMITS[task],
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                top_k=0,
                use_cache=True,
                eos_token_id=IM_END_ID,
                pad_token_id=151643,
            )[0, n:].tolist()
        return dict(
            prompt=p,
            raw_text=tok.decode(y, skip_special_tokens=False),
            ids=y,
            n_prompt_tokens=n,
            n_new_tokens=len(y),
            hit_token_limit=y[-1] != IM_END_ID,
            runtime=time.monotonic() - t,
        )

    return call


def trajectory(arm, row, checkpoint, call, k=10, protocol="wave1-v4"):
    assert k in (1, 2, 5, 10, 20)
    q = row["query_id"]
    visible = {a: row[a] for a in "XG"}
    if protocol not in ("extended-dev1", "wave1-v4") and (
        protocol not in ("validation-concise-v2", "validation-tags-v3")
        or row.get("partition") != "validation"
    ):
        raise ValueError("diagnostic prompt requires validation")
    policy = dict(
        version=protocol,
        limits=LIMITS,
        top_p=0.95,
        temperature=0.8,
        top_k=0,
        seed=SEED,
    )
    identity = hashlib.sha256(
        json.dumps([vars(arm), q, visible, checkpoint, policy], sort_keys=True).encode()
    ).hexdigest()
    calls = {}
    plans = []
    attempts = []

    def draw(task, index, ctx):
        key = task + "-" + str(index)
        seed = code(SEED, q, task, index) % (2**63)
        if key not in calls:
            res = call(visible, task, ctx.copy(), seed)
            fields = extract(res["raw_text"], task)
            calls[key] = dict(
                res, task=task, seed=seed, fields=fields, context=ctx.copy()
            )
        assert calls[key]["context"] == ctx
        return calls[key]

    for i in range(k):
        if arm.hier:
            p = i % 10
            hi = p % 5
            h = draw("H", hi, {})
            s = draw("S", p, h["fields"]) if h["fields"] else {}
            ctx = {**h["fields"], **s.get("fields", {})}
            if i < 10:
                plans.append(
                    dict(
                        plan_index=p,
                        hypothesis_index=hi,
                        strategy_index=p // 5,
                        hypothesis=ctx.get("H"),
                        strategy=ctx.get("S"),
                        ok="S" in ctx,
                        hypothesis_call=h if p < 5 else None,
                        **s,
                    )
                )
            out = draw("Y", i, ctx) if "S" in ctx else {}
        else:
            p = i
            out = draw("Y" if arm.mode == "A1" else "HSY", i, {})
            if arm.mode != "A1":
                ctx = out["fields"]
                plans.append(
                    dict(
                        plan_index=i,
                        hypothesis_index=i,
                        hypothesis=ctx.get("H"),
                        strategy=ctx.get("S"),
                        ok="S" in ctx,
                        **out,
                    )
                )
        fields = out.get("fields", {})
        attempts.append(
            dict(
                out,
                attempt_id=identity + "-" + str(i),
                query_id=q,
                attempt_index=i,
                plan_index=p,
                product_slot_in_plan=i // 10 if arm.hier else 0,
                status="plan_malformed"
                if not out
                else "ok"
                if "Y" in fields
                else "malformed",
                product_smiles_raw=fields.get("Y"),
            )
        )
    return dict(
        query_id=q,
        model=arm.name,
        checkpoint=checkpoint,
        identity=identity,
        inputs=visible,
        decode=policy,
        calls=calls,
        plans=plans,
        attempts=attempts,
    )


def own(directory, arm, row, checkpoint, call, k=10, protocol="wave1-v4"):
    # One authoritative filesystem owner. A cross-site launcher must additionally
    # reserve the complete query set centrally before transferring any shard.
    d = Path(directory) / arm.name
    d.mkdir(parents=True, exist_ok=True)
    q = row["query_id"]
    assert re.fullmatch("[a-zA-Z0-9_-]+", q)
    path = d / (q + ".json")
    with (d / (q + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(d).free < 64 * 2**20:
            raise OSError("insufficient reserve")
        old = json.loads(path.read_text()) if path.exists() else {}

        def cache(v, t, c, s):
            for a in old.get("calls", {}).values():
                if (a["seed"], a["task"]) == (s, t):
                    assert a["context"] == c
                    return a
            return call(v, t, c, s)

        if old:
            if old["checkpoint"] != checkpoint or old["inputs"] != {
                k: row[k] for k in "XG"
            }:
                raise ValueError("conflicting fingerprint")
            k = max(k, len(old["attempts"]))
        doc = trajectory(arm, row, checkpoint, cache, k, protocol)
        if old and old["identity"] != doc["identity"]:
            raise ValueError("protocol mismatch")
        if old and old["attempts"] != doc["attempts"][: len(old["attempts"])]:
            raise ValueError("prefix changed")
        temp = path.with_suffix(".tmp")
        with temp.open("w") as f:
            json.dump(doc, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        return doc
