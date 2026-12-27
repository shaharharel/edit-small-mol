#!/usr/bin/env python3
"""Validation hypothesis loss against THREE x-axes: unique exposure, repeated exposure, and steps.

THE MECHANISM TEST. The three axes diverge once a pool starts to saturate, and WHICH ONE validation
tracks is the question:

    tracks UNIQUE exposure and not steps      -> exhaustion is the axis
    tracks STEPS regardless of unique exposure -> exhaustion is NOT the axis
    tracks REPEATED exposure                   -> repetition, not exhaustion, is the axis

Reported per arm against ITS OWN pool. Nothing pooled across arms, and an arm's pool is its own
required+output fields rather than the panel's row count.

CORRELATION, NOT CAUSALITY: with two arms, one of them trained on a contaminated panel, nothing here
establishes that exhaustion CAUSES the turn. The nested-subset rungs are what convert it into a test.
The verdict line says so in every run.
"""
import argparse
import json
import os
import re

PANELS = {
    "fit_only_v3": "data/covf_v93_panels/fit_only_v3.jsonl",
    "core_safe_v2": "data/covf_v93_panels_historical_safe/"
                    "matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl",
    "core_v2_scoped_UNSAFE": "data/covf_v93_panels_uncapped/pair_level/"
                             "matched_core_train_v2_scoped.jsonl",
    "m5h_safe": "data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl",
}
RESCORE = os.path.expanduser("~/Documents/SARsmith_overnight_artifacts_20261226/rescore_per_paper")
# task -> the fields a row must carry to be eligible, so a pool is never the panel's row count
TASK_FIELDS = {"M3-R": ("hypothesis", "strategy"), "M5-H": ("hypothesis",)}


def nz(r, k):
    return str(r.get(k) or "").strip() not in ("", "None", "nan")


def presentations(log, before_step=None):
    """Every consumed pair_uid WITH multiplicity -- repeats are the point of this axis."""
    out = []
    for line in open(log):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("step") is None:
            continue
        if before_step is not None and r["step"] >= before_step:
            continue
        for e in (r.get("example_ids") or []):
            p = str(e).split("|")
            if len(p) >= 3:
                out.append(p[2])
    return out


def identify_panel(log):
    uids = set(presentations(log))
    if not uids:
        return None, {}
    sc = {}
    for name, path in PANELS.items():
        if os.path.exists(path):
            s = {json.loads(l)["pair_uid"] for l in open(path) if l.strip()}
            sc[name] = len(uids & s) / len(uids)
    best = max(sc, key=sc.get) if sc else None
    return (best if best and sc[best] >= 0.999 else None), sc


def validation(arm_key, run_dir):
    f = os.path.join(RESCORE, "MONITOR_RESCORE_%s.json" % arm_key) if arm_key else None
    if f and os.path.exists(f):
        pts = []
        for c in json.load(open(f)).get("checkpoints") or []:
            v = (c.get("field_values") or {}).get("hypothesis")
            if v is None:
                continue
            lab = str(c.get("label"))
            pts.append((int("".join(ch for ch in lab if ch.isdigit()) or 0), float(v),
                        "frozen" not in lab))
        return sorted(pts), f
    es = os.path.join(run_dir or "", "early_stopping.json")
    if run_dir and os.path.exists(es):
        hist = json.load(open(es)).get("history") or []

        def ck(h):
            m = re.search(r"step_(\d+)", str(h.get("ckpt") or ""))
            return int(m.group(1)) if m else None
        spe = next((ck(h) / float(h["epoch"]) for h in hist
                    if ck(h) is not None and h.get("epoch")), None)
        pts = []
        for h in hist:
            v = ((h.get("detail") or {}).get("field_values") or {}).get("hypothesis")
            if v is None:
                continue
            st = ck(h)
            if st is None:
                if spe is None:
                    continue
                st = int(round(float(h.get("epoch") or 0) * spe))
            pts.append((st, float(v), bool(h.get("is_trained"))))
        return sorted(pts), es
    return [], None


def spearman(xs, ys):
    """Rank correlation without scipy. Ties averaged. None below 3 points."""
    n = len(xs)
    if n < 3:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    return (num / (dx * dy)) if dx and dy else None


ARMS = [
    {"name": "historical M3-R", "task": "M3-R", "rescore_key": "M3R",
     "log": "review_packages/training_review_v5.1/runs/m3r/train_log.jsonl", "run_dir": None},
    {"name": "expanded M3-R (contaminated)", "task": "M3-R", "rescore_key": None,
     "log": "data/covf_v93_runs/expanded_m3r/train_log.jsonl",
     "run_dir": "data/covf_v93_runs/expanded_m3r"},
    {"name": "expanded M3-R (CLEAN)", "task": "M3-R", "rescore_key": None,
     "log": "data/covf_v93_runs/expanded_m3r_clean/train_log.jsonl",
     "run_dir": "data/covf_v93_runs/expanded_m3r_clean"},
    {"name": "M5-H", "task": "M5-H", "rescore_key": None,
     "log": "data/covf_v93_runs/m5h/train_log.jsonl", "run_dir": "data/covf_v93_runs/m5h"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/THREE_AXIS_MECHANISM.json")
    a = ap.parse_args()
    doc = {"axes": ["unique_hypotheses", "repeated_hypothesis_presentations", "optimizer_steps"],
           "caveat": "CORRELATION, NOT CAUSALITY: two arms, one contaminated. The nested-subset "
                     "rungs are what convert this into a test.",
           "pooling": "none; each arm against its own task-eligible pool", "arms": {}}
    print("=" * 120)
    print("THREE-AXIS MECHANISM TEST   validation HYPOTHESIS loss vs unique / repeated / steps")
    print("   tracks UNIQUE not steps -> exhaustion is the axis")
    print("   tracks STEPS regardless -> exhaustion is NOT the axis")
    print("   tracks REPEATED         -> repetition, not exhaustion, is the axis")
    print("   CORRELATION ONLY: 2 arms, one contaminated. The nested rungs make it a test.")
    print("=" * 120)
    for spec in ARMS:
        name = spec["name"]
        if not os.path.exists(spec["log"]):
            print("\n   %-30s LOG ABSENT -- reported, not skipped" % name)
            doc["arms"][name] = {"status": "log_absent", "log": spec["log"]}
            continue
        pname, sc = identify_panel(spec["log"])
        if pname is None:
            print("\n   %-30s PANEL NOT IDENTIFIABLE -- refusing a denominator" % name)
            doc["arms"][name] = {"status": "panel_unidentifiable", "resolution": sc}
            continue
        panel = {}
        for line in open(PANELS[pname]):
            if line.strip():
                r = json.loads(line)
                panel[r["pair_uid"]] = r
        req = TASK_FIELDS[spec["task"]]
        pool = {str(r["hypothesis"]) for r in panel.values()
                if all(nz(r, f) for f in req)}
        vpts, vsrc = validation(spec["rescore_key"], spec["run_dir"])
        print("\n   %s   [task %s]" % (name, spec["task"]))
        print("        panel %s (%.1f%% resolution) · ELIGIBLE POOL %d unique hypotheses"
              % (pname, 100 * sc[pname], len(pool)))
        if pname.endswith("UNSAFE"):
            print("        *** CONTAMINATED PANEL -- not comparable to a clean arm ***")
        if not vpts:
            print("        NO VALIDATION POINTS YET")
            doc["arms"][name] = {"status": "no_validation_points", "panel": pname,
                                 "eligible_pool": len(pool)}
            continue
        print("        %6s %9s %12s %14s %10s"
              % ("step", "valid", "uniq hyp", "repeated pres", "coverage"))
        rows = []
        for st, v, trained in vpts:
            if not trained:
                continue
            pres = [u for u in presentations(spec["log"], st) if u in panel]
            elig = [panel[u] for u in pres if all(nz(panel[u], f) for f in req)]
            uh = len({str(r["hypothesis"]) for r in elig})
            rep = len(elig) - uh          # presentations beyond the first of each hypothesis
            print("        %6d %9.4f %12s %14d %9.1f%%"
                  % (st, v, "%d/%d" % (uh, len(pool)), rep, 100.0 * uh / len(pool)))
            rows.append({"step": st, "validation_hypothesis": v, "unique_hypotheses": uh,
                         "repeated_presentations": rep,
                         "coverage_pct": 100.0 * uh / len(pool)})
        if len(rows) >= 3:
            su = spearman([r["unique_hypotheses"] for r in rows],
                          [r["validation_hypothesis"] for r in rows])
            sr = spearman([r["repeated_presentations"] for r in rows],
                          [r["validation_hypothesis"] for r in rows])
            ss = spearman([r["step"] for r in rows],
                          [r["validation_hypothesis"] for r in rows])
            print("        Spearman(validation, axis)  unique %+.3f · repeated %+.3f · steps %+.3f"
                  % (su, sr, ss))
            print("        n=%d points -- too few to separate axes that move together; reported as"
                  " a description" % len(rows))
            doc["arms"][name] = {"panel": pname, "eligible_pool": len(pool),
                                 "contaminated": pname.endswith("UNSAFE"),
                                 "validation_source": vsrc, "series": rows,
                                 "spearman": {"unique": su, "repeated": sr, "steps": ss},
                                 "n_points": len(rows)}
        else:
            print("        fewer than 3 trained points: no rank correlation reported")
            doc["arms"][name] = {"panel": pname, "eligible_pool": len(pool),
                                 "validation_source": vsrc, "series": rows,
                                 "spearman": None, "n_points": len(rows)}
    json.dump(doc, open(a.out, "w"), indent=1)
    print("\n   wrote %s" % a.out)
    print("   VERDICT: correlation over %d arm(s) with points; not causality."
          % sum(1 for v in doc["arms"].values() if v.get("series")))


if __name__ == "__main__":
    main()
