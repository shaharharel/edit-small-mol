"""Per-revision evidence. Preserve failed attempts, strict parsing and distinct budgets."""

import json, re, math
import pandas as pd
from sarsmith_eval.molkey import mol_key


def audit(root):
    schedule = pd.read_csv(root / "review/sampling.csv")
    totals = []
    details = []
    for f in sorted((root / "evidence").glob("*/*/*/run.jsonl")):
        base = f.parent
        mode = base.parent / "mode"
        if not mode.exists() or mode.read_text().strip() not in (
            "cycle30",
            "replay",
            "reciprocal",
        ):
            continue
        stage = mode.read_text().strip()
        logs = [json.loads(z) for z in f.read_text().splitlines() if z.endswith("}")]
        if (
            not logs
            or not logs[-1].get("done")
            or not (base / "exit").exists()
            or (base / "exit").read_text().strip() != "0"
        ):
            continue
        arm = base.name
        key = dict(arm=arm, revision=base.parent.name, stage=stage)
        updates = [x for x in logs if x.get("phase") == "update"]
        val = [x for x in logs if x.get("phase") == "validation"]
        ck = next(x for x in logs if "sha256" in x)
        attempts = []
        queries = set()
        for p in sorted(base.glob("outputs/*/*.json")):
            d = json.loads(p.read_text())
            assert d["checkpoint"] == ck["sha256"]
            parent = mol_key(d["inputs"]["X"]).key
            for a in d["attempts"]:
                raw = a.get("raw_text", "")
                y = (
                    mol_key(a["product_smiles_raw"]).key
                    if a["status"] == "ok"
                    else None
                )
                cause = (
                    "plan failed"
                    if a["status"] == "plan_malformed"
                    else "limit"
                    if a.get("hit_token_limit")
                    else "malformed"
                    if a["status"] != "ok"
                    else "invalid molecule"
                    if not y
                    else "copy"
                    if y == parent
                    else "changed"
                )
                attempts.append(
                    dict(
                        **key,
                        query=a["query_id"],
                        uid=a["attempt_id"],
                        status=a["status"],
                        cause=cause,
                        valid=bool(y),
                        changed=bool(y and y != parent),
                        tags=" ".join(re.findall(r"<[^<>]{1,40}>", raw)),
                        raw=raw,
                        path=str(p),
                    )
                )
                queries.add(a["query_id"])
        details.extend(attempts)
        n = 30 if stage == "cycle30" else 10
        assert (
            len({a["uid"] for a in attempts}) == len(attempts) == 12
            and len(queries) == 3
        )
        assert [u["step"] for u in updates] == list(range(1, n + 1))
        s = sum(u["seconds"] for u in updates[1:])
        budget = schedule[
            schedule.name
            == ("A1" if arm == "A1" else "A2" if arm in ("A2", "A3") else "A4")
        ].steps
        steps = int(budget.sum())
        checks = len(set(range(0, steps + 1, 10)) | set(budget.cumsum()))
        per_record = sum(r["seconds"] for r in val) / sum(r["records"] for r in val)
        k10 = next(x["seconds"] for x in logs if x.get("k") == 10)
        totals.append(
            dict(
                **key,
                updates=n,
                gradients=all(
                    math.isfinite(u["grad_norm"]) and u["grad_norm"] > 0
                    for u in updates
                ),
                start_Y=val[0]["loss"]["Y"],
                final_Y=val[-1]["loss"]["Y"],
                strict=sum(a["status"] == "ok" for a in attempts),
                valid=sum(a["valid"] for a in attempts),
                changed=sum(a["changed"] for a in attempts),
                slots=len(attempts),
                peak_GiB=max(u["peak"] for u in updates) / 2**30,
                adapter_bytes=ck["size"],
                steps_s=(n - 1) / s,
                tokens_s=sum(u["tokens"] for u in updates[1:]) / s,
                val_seconds_per_record=per_record,
                k10_qph=3600 / k10,
                steps_5epochs=steps,
                checks=checks,
                train_h=steps * s / (n - 1) / 3600,
                monitor_h=checks * 1188 * per_record / 3600,
                extended_h=len(budget) * 9690 * per_record / 3600,
                validation_k10_h=308 * k10 / 3600,
                test_k10_h=520 * k10 / 3600,
            )
        )
    return pd.DataFrame(totals), pd.DataFrame(details)
