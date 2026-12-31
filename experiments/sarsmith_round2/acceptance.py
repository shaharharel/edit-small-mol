"""Conjunction of evidence gates. Decreasing training loss alone cannot pass."""

import json, math, sys
from pathlib import Path
from sarsmith_model.round2 import IDS
from sarsmith_eval.molkey import mol_key
import pandas as pd


def inspect(root):
    results = []
    for name in IDS:
        rec = dict(arm=name)
        for stage in ("overfit", "replay"):
            candidates = []
            for f in (root / "evidence").glob("*/*/" + name + "/run.jsonl"):
                if f.parents[1].name in ("59e9080", "7ff914d"):
                    continue
                mode = f.parents[1] / "mode"
                if (mode.read_text().strip() if mode.exists() else "overfit") == stage:
                    candidates.append(f)
            if not candidates:
                continue
            f = max(candidates, key=lambda p: p.stat().st_mtime)
            data = [
                json.loads(s) for s in f.read_text().splitlines() if s.endswith("}")
            ]
            code = f.parent / "exit"
            if not code.exists():
                if (f.parent / "interruption.txt").exists():
                    rec[stage] = "interrupted"
                    continue
                rec[stage] = "active at last probe"
                continue
            if (
                code.read_text().strip() != "0"
                or not data
                or data[-1].get("done") != True
            ):
                rec[stage] = "failed"
                continue
            rec[stage] = "finished"
            series = lambda k: [r for r in data if r.get("phase") == k]
            fixed = series("fixed")
            val = series("validation")
            updates = series("update")
            if len(fixed) < 2 or len(val) < 2:
                rec[stage] = "missing diagnostics"
                continue
            rec[stage + "_ten_steps"] = set(x["step"] for x in updates) == set(
                range(1, 11)
            )
            rec[stage + "_gradients"] = (
                all(math.isfinite(r["grad"]) and r["grad"] > 0 for r in updates)
                if stage == "overfit"
                else all(
                    math.isfinite(r["grad_norm"]) and r["grad_norm"] > 0
                    for r in updates
                )
            )
            for phase, rows in [("fixed", fixed), ("val", val)]:
                for k in rows[-1]["loss"]:
                    rec[stage + "_" + phase + "_" + k + "_change"] = (
                        rows[-1]["loss"][k] - rows[0]["loss"][k]
                    )
            rec[stage + "_checkpoint"] = any(r.get("size", 0) > 0 for r in data)
            if stage == "overfit":
                rec["resume"] = any(
                    r.get("lr_equal") and r.get("resume_loss_max_delta", 1) < 1e-5
                    for r in data
                )
                rec["adapters"] = sum(r.get("updated", 0) == 336 for r in data) == (
                    4 if name == "A6" else 1
                )
                if name == "A6":
                    rec["isolation"] = any(r.get("isolated", 0) > 0 for r in data)
                if name[0] in "BD":
                    rec["prefix"] = any(
                        r.get("prefix_error") == 0 and r.get("prediction_error") == 0
                        for r in data
                    )
                    rec["alignment_change"] = fixed[-1]["align"] - fixed[0]["align"]
                if name[0] == "C":
                    rec["hinge_active"] = any(r["active"] > 0 for r in updates)
                    rec["hinge_change"] = fixed[-1]["margin"] - fixed[0]["margin"]
                if name == "D1":
                    rec["critic_gradient"] = any(
                        r.get("critic_lora_gradient", 0) > 0 for r in data
                    )
            else:
                paths = list((f.parent / "outputs" / name).glob("*.json"))
                docs = [json.loads(path.read_text()) for path in paths]
                rec["budgets"] = sorted(len(d["attempts"]) for d in docs) == [1, 1, 10]
                rec["fingerprint"] = bool(docs) and all(
                    d["checkpoint"] == next(r["sha256"] for r in data if "sha256" in r)
                    for d in docs
                )
                total = strict = valid = changed = 0
                for d in docs:
                    original = mol_key(d["inputs"]["X"]).key
                    for a in d["attempts"]:
                        total += 1
                        if a["status"] != "ok":
                            continue
                        strict += 1
                        y = mol_key(a["product_smiles_raw"]).key
                        valid += bool(y)
                        changed += bool(y and y != original)
                rec.update(
                    slots=total, strict=strict, valid=valid, valid_changed=changed
                )
                rec["molecule_demonstrated"] = changed > 0
                rec["query_per_hour"] = next(
                    (3600 / r["seconds"] for r in data if r.get("k") == 10), None
                )
        diag = list((root / "evidence").glob("*/*/" + name + "/diagnostic.jsonl"))
        if diag:
            f = max(diag, key=lambda p: p.stat().st_mtime)
            data = [
                json.loads(s) for s in f.read_text().splitlines() if s.endswith("}")
            ]
            rec["reload_error"] = next(
                (r["abs_error"] for r in data if "abs_error" in r), None
            )
            if f.with_suffix(".exit").exists():
                rec["reload"] = (
                    f.with_suffix(".exit").read_text().strip() == "0"
                    and bool(data)
                    and data[-1].get("done")
                    and rec["reload_error"] < 1e-5
                )
        if "failed" in [rec.get("overfit"), rec.get("replay")]:
            rec["verdict"] = "FAIL"
        elif (
            rec.get("overfit") != "finished"
            or rec.get("replay") != "finished"
            or "reload" not in rec
        ):
            rec["verdict"] = "PENDING"
        else:
            bad = [k for k, v in rec.items() if v is False]
            if rec["overfit_fixed_Y_change"] >= 0:
                bad.append("product learning")
            if rec.get("alignment_change", -1) >= 0:
                bad.append("alignment")
            if rec.get("hinge_change", -1) >= 0:
                bad.append("margin")
            if name == "D1":
                bad.append("critic calibration")
            rec["verdict"] = (
                "investigate " + ", ".join(bad) if bad else "development checks only"
            )
        results.append(rec)
    frame = pd.DataFrame(results)
    frame.to_csv(root / "QA.csv", index=False)
    return frame


if __name__ == "__main__":
    print(inspect(Path(sys.argv[1]))[["arm", "verdict"]])
