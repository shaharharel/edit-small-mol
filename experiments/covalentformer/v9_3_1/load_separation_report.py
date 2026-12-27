#!/usr/bin/env python3
"""Separate model load from stepping by SUBTRACTION, and report the series not a median.

    load + fixed overhead  =  wall_seconds  -  SUM(per-attempt runtime_s)

Needs no second point and no assumption of equal shards, which is exactly where the earlier
two-point solve died: it implied -0.867 s/attempt, the wrong sign, because the 37%
shard-to-shard spread exceeded the quantity being estimated.

THE SERIES IS THE REPORT. A median is refused as the headline because the BIU probe descended
monotonically from 50.09 s to ~11.3 s across 20 steps, where the median overstated the per-step
cost twofold. n, min, max, quartiles and the first/last few values all print.

NULLS ARE COUNTED, NOT COERCED. `tokens_generated` is null for a genuine zero-token completion
AND for a backend error -- inference.py stores `n_new_tokens or None` -- so nulls are reported
as their own column and never summed as zero. If any attempt lacks the field entirely the
artifact predates revision 229d4e3 and the subtraction is REFUSED rather than returning the
whole wall time as load.
"""
import argparse
import json
import os
import statistics as st


def load_run(run_dir):
    arts = [f for f in os.listdir(run_dir) if f.startswith("infer_") and f.endswith(".json")]
    if len(arts) != 1:
        raise SystemExit(f"[REFUSED] expected exactly one infer_*.json in {run_dir}, found {arts}")
    doc = json.load(open(os.path.join(run_dir, arts[0])))
    wall_path = os.path.join(run_dir, "WALL_SECONDS")
    if not os.path.exists(wall_path):
        raise SystemExit(f"[REFUSED] {run_dir} has no WALL_SECONDS; load is not derivable")
    wall = float(open(wall_path).read().strip())
    rows = doc.get("rows", [])
    rt, tk, n_null_rt, n_null_tk, n_missing = [], [], 0, 0, 0
    for r in rows:
        for at in r.get("attempts", []):
            if "runtime_s" not in at or "tokens_generated" not in at:
                n_missing += 1
                continue
            if at["runtime_s"] is None:
                n_null_rt += 1
            else:
                rt.append(float(at["runtime_s"]))
            if at["tokens_generated"] is None:
                n_null_tk += 1
            else:
                tk.append(int(at["tokens_generated"]))
    if n_missing:
        raise SystemExit(
            f"[REFUSED] {n_missing} attempts in {run_dir} carry no timing fields at all -- this "
            f"artifact predates revision 229d4e3. The subtraction would return the WHOLE wall "
            f"time as load, which is a confident meaningless number.")
    return {"dir": os.path.basename(run_dir), "artifact": arts[0], "wall_s": wall,
            "runtimes": rt, "tokens": tk, "null_runtime": n_null_rt, "null_tokens": n_null_tk,
            "n_queries": len(rows),
            "budget": doc.get("max_new_tokens"), "task": doc.get("mode")}


def describe(xs):
    xs = sorted(xs)
    if not xs:
        return "n=0 -- NOT MEASURED"
    q = st.quantiles(xs, n=4) if len(xs) > 3 else [float("nan")] * 3
    return (f"n={len(xs)} min={xs[0]:.3f} q1={q[0]:.3f} med={st.median(xs):.3f} "
            f"q3={q[2]:.3f} max={xs[-1]:.3f} mean={st.mean(xs):.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    runs = [load_run(r) for r in a.run]
    report = {"identity": "load + fixed overhead = wall_seconds - SUM(per-attempt runtime_s)",
              "series_not_median": ("a median is not the headline: the BIU probe descended 50.09s "
                                    "-> ~11.3s over 20 steps and its median overstated the cost "
                                    "twofold"),
              "runs": []}
    for r in runs:
        stepping = sum(r["runtimes"])
        load = r["wall_s"] - stepping
        n_att = len(r["runtimes"]) + r["null_runtime"]
        tok = sum(r["tokens"])
        rec = {
            "dir": r["dir"], "task": r["task"], "budget_max_new_tokens": r["budget"],
            "n_queries": r["n_queries"], "n_attempts": n_att,
            "wall_s": round(r["wall_s"], 1),
            "stepping_s_sum_of_attempts": round(stepping, 1),
            "load_plus_overhead_s": round(load, 1),
            "load_share_of_wall": (round(load / r["wall_s"], 4) if r["wall_s"] else None),
            "s_per_attempt_series": describe(r["runtimes"]),
            "s_per_attempt_first5": [round(x, 3) for x in r["runtimes"][:5]],
            "s_per_attempt_last5": [round(x, 3) for x in r["runtimes"][-5:]],
            "tokens_generated_total": tok,
            "tokens_per_s_stepping_only": (round(tok / stepping, 2) if stepping else None),
            "attempts_per_s_stepping_only": (round(len(r["runtimes"]) / stepping, 4)
                                             if stepping else None),
            "null_runtime_attempts": r["null_runtime"],
            "null_tokens_attempts": r["null_tokens"],
            "null_note": ("null = genuine zero OR backend error; counted, never summed as zero"),
        }
        report["runs"].append(rec)
        print(f"--- {rec['dir']} | task {rec['task']} | budget {rec['budget_max_new_tokens']} ---")
        for k in ("n_queries", "n_attempts", "wall_s", "stepping_s_sum_of_attempts",
                  "load_plus_overhead_s", "load_share_of_wall", "s_per_attempt_series",
                  "s_per_attempt_first5", "s_per_attempt_last5", "tokens_generated_total",
                  "tokens_per_s_stepping_only", "attempts_per_s_stepping_only",
                  "null_runtime_attempts", "null_tokens_attempts"):
            print(f"   {k:30s} {rec[k]}")
        print()
    if len(runs) >= 2:
        loads = [x["load_plus_overhead_s"] for x in report["runs"]]
        report["load_reproducibility"] = {
            "loads_s": loads, "spread_s": round(max(loads) - min(loads), 1),
            "spread_share_of_min": (round((max(loads) - min(loads)) / min(loads), 4)
                                    if min(loads) else None),
            "note": "one load is one observation; two give a spread and nothing more"}
        print("load reproducibility:", report["load_reproducibility"])
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
