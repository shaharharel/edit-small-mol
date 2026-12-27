#!/usr/bin/env python3
"""Premature-convergence error analysis: duplicate supervision, deterioration, cohort, conflicts.

FOUR MEASUREMENTS, and the second one is bounded by what the artifacts can support:

1. DUPLICATE SUPERVISION REACHING THE OPTIMIZER -- not what the panel CONTAINS but what the sampler
   PRESENTED, read from the logged `example_ids` and joined on `pair_uid` (the THIRD field of the id,
   never `rowN`, which indexes the eligible list and silently stays in range when joined wrongly).

2. WORST-DETERIORATING VALIDATION UNITS. The re-score carries `paper_values` with 24 entries and NO
   per-example values -- checked, not assumed: the only row-level keys are `rows_scored` and
   `rows_excluded`, which are counts. **So "the 30 worst deteriorating EXAMPLES" is NOT DERIVABLE from
   it**; 24 papers is the finest granularity that exists. The papers are ranked and printed
   individually, and the monitor rows inside the worst papers are printed and CLASSIFIED -- because
   the per-example CLASSIFICATION is derivable from the panel even though the per-example LOSS is not.
   Producing per-example losses needs a re-score at example granularity, which needs a GPU.

3. GPT- vs CLAUDE-EXTRACTED SUPERVISION, from the panel's own `engine` field.

4. CONFLICTING LABELS: the same input with different targets. Reported per task, because the input
   and the target differ by task -- a pair that conflicts for M3-R need not conflict for M1.

Every classification states which of the three it is, because they imply different remedies: a
duplicate wants deduplication, a generic rationale wants supervision quality, a conflicting label
wants adjudication.
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

GENERIC = re.compile(
    r"\b(improve|enhance|increase|decrease|reduce|optimi[sz]e|better|modulate|tune|adjust)\b",
    re.I)
OPERATION = re.compile(
    r"\b(replace|substitut|add|introduc|remov|delet|extend|shorten|cycli[sz]|ring[- ]clos|"
    r"methylat|halogenat|fluorinat|swap|invert|homologat|truncat|append|graft)\w*", re.I)


def parse_example_ids(path):
    """`example_id` is task|paper|pair_uid|plan_id|rowN -- pair_uid is the THIRD field."""
    out = []
    for line in open(path):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        for eid in r.get("example_ids") or []:
            parts = str(eid).split("|")
            if len(parts) >= 3:
                out.append({"step": r.get("step"), "task": parts[0], "paper": parts[1],
                            "pair_uid": parts[2], "plan": parts[3] if len(parts) > 3 else None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/covf_v93_panels/fit_only_v3.jsonl")
    ap.add_argument("--monitor", default="data/covf_v93_panels/monitor_only_v3.jsonl")
    ap.add_argument("--rescore-dir",
                    default=os.path.expanduser("~/Documents/SARsmith_overnight_artifacts_20261226/"
                                               "rescore_per_paper"))
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--worst", type=int, default=30)
    ap.add_argument("--out", default="data/baselines/OVERFITTING_ERROR_ANALYSIS.json")
    a = ap.parse_args()

    panel = [json.loads(l) for l in open(a.panel) if l.strip()]
    mon = [json.loads(l) for l in open(a.monitor) if l.strip()]
    by_uid = {r["pair_uid"]: r for r in panel}
    doc = {}

    print("=" * 118)
    print("PREMATURE-CONVERGENCE ERROR ANALYSIS")
    print("   panel %s (%d rows) · monitor %s (%d rows)"
          % (os.path.basename(a.panel), len(panel), os.path.basename(a.monitor), len(mon)))
    print("=" * 118)

    # ---- 1. duplicate supervision ACTUALLY PRESENTED
    print("\n1. DUPLICATE SUPERVISION REACHING THE OPTIMIZER")
    print("   (what the SAMPLER PRESENTED, from logged example_ids joined on pair_uid -- not what the")
    print("    panel contains. A panel can hold a row the optimizer never drew.)")
    runs = a.run or sorted(glob.glob("data/covf_v93_runs/*/train_log.jsonl"))
    dup = {}
    print("   %-34s %8s %9s %9s %8s %s"
          % ("run", "draws", "distinct", "unresolved", "mean rep", "max rep"))
    for rp in runs:
        ev = parse_example_ids(rp)
        if not ev:
            continue
        uids = [e["pair_uid"] for e in ev]
        unres = sum(1 for u in uids if u not in by_uid)
        c = collections.Counter(uids)
        name = os.path.basename(os.path.dirname(rp))
        print("   %-34s %8d %9d %9d %8.2f %7d"
              % (name[:34], len(uids), len(c), unres, len(uids) / max(1, len(c)), max(c.values())))
        dup[name] = {"draws": len(uids), "distinct": len(c), "unresolved": unres,
                     "mean_repetition": round(len(uids) / max(1, len(c)), 4),
                     "max_repetition": max(c.values()),
                     "pair_uids_seen_3plus": sum(1 for v in c.values() if v >= 3)}
    doc["duplicate_supervision_presented"] = dup
    print("   UNRESOLVED IS A PANEL-SCOPE FIGURE, NOT A JOIN DEFECT: every run is joined against")
    print("   fit_only_v3, so a run trained on a DIFFERENT panel resolves poorly BY CONSTRUCTION --")
    print("   the expanded_* runs use the 9,271-row expanded panel and the r0*_overfit_* runs use")
    print("   their own 12-16 row probes. Read `distinct` and `mean rep` only for the s2_* runs,")
    print("   whose panel this is (unresolved 4-39 of ~200-900).")

    # ---- 2. worst-deteriorating units
    print("\n2. WORST-DETERIORATING VALIDATION UNITS")
    rs = sorted(glob.glob(os.path.join(a.rescore_dir, "MONITOR_RESCORE_*.json")))
    det = {}
    for f in rs:
        d = json.load(open(f))
        cks = d.get("checkpoints") or []
        # SELECTED -> STOP, never frozen -> stop. The frozen reference is the UNTRAINED backbone, so
        # a frozen->final delta is dominated by training working at all and its sign is the opposite
        # of deterioration. The selected checkpoint is the best `snapshot_best_*`; the stop is the
        # last `ck_step_*` that carries a recorded value.
        snaps = [c for c in cks if str(c.get("label", "")).startswith("snapshot_best_")
                 and c.get("paper_values")]
        stops = [c for c in cks if str(c.get("label", "")).startswith("ck_step_")
                 and c.get("paper_values") and c.get("expected_value") is not None]
        if not snaps or not stops:
            print("   %s: SKIPPED -- selected or stop checkpoint has no paper_values"
                  % os.path.basename(f))
            continue
        first = min(snaps, key=lambda c: c.get("expected_value", float("inf")))
        last = stops[-1]
        arm = os.path.basename(f).replace("MONITOR_RESCORE_", "").replace(".json", "")
        deltas = {}
        for p, v in (last["paper_values"] or {}).items():
            v0 = (first["paper_values"] or {}).get(p)
            if v0 is not None:
                deltas[p] = v - v0
        # DETERIORATION is a loss INCREASE, so a POSITIVE delta. Sorting descending puts the worst
        # first only once the sign is right -- the first version compared frozen->final, where every
        # delta is negative, and printed the BEST-IMPROVING papers under a "worst" heading.
        worst = sorted(deltas.items(), key=lambda kv: -kv[1])[:a.worst]
        n_det = sum(1 for v in deltas.values() if v > 0)
        det[arm] = {"from_SELECTED": first.get("label"), "to_STOP": last.get("label"),
                    "selected_value": first.get("expected_value"),
                    "stop_value": last.get("expected_value"),
                    "n_papers": len(deltas), "n_papers_DETERIORATING": n_det,
                    "granularity": "PER PAPER ONLY -- no per-example values exist in the re-score",
                    "sign_convention": "positive delta = loss INCREASED = deterioration",
                    "worst": worst}
        print("   %-6s SELECTED %s (%.5f) -> STOP %s (%.5f) · %d papers, %d DETERIORATING"
              % (arm, first.get("label"), first.get("expected_value") or float("nan"),
                 last.get("label"), last.get("expected_value") or float("nan"),
                 len(deltas), n_det))
        for pid, dv in worst[:10]:
            print("      %-14s %+.5f %s" % (pid, dv, "DETERIORATED" if dv > 0 else "improved"))
    doc["deterioration_per_paper"] = det
    print("   NOT DERIVABLE: the 30 worst deteriorating EXAMPLES. The re-score carries paper_values")
    print("   (24 entries) and no per-example values -- the only row-level keys are rows_scored and")
    print("   rows_excluded, which are counts. 24 papers is the finest granularity that EXISTS.")
    print("   Per-example losses need a re-score at example granularity, which needs a GPU.")

    # ---- 2b. the monitor rows inside the worst papers, CLASSIFIED individually
    print("\n2b. MONITOR ROWS IN THE WORST-DETERIORATING PAPERS -- printed individually and CLASSIFIED")
    print("    (the per-example LOSS is unavailable; the per-example CLASSIFICATION is derivable)")
    hyp_count = collections.Counter(r["hypothesis"] for r in mon)
    combo_count = collections.Counter((r["parent_smiles"], r["objective"]) for r in mon)
    target_by_input = collections.defaultdict(set)
    for r in mon:
        target_by_input[(r["parent_smiles"], r["objective"])].add((r["hypothesis"], r["strategy"]))
    rows_out = []
    arm0 = "M3R" if "M3R" in det else (sorted(det)[0] if det else None)
    worst_papers = [p for p, dv in det.get(arm0, {}).get("worst", []) if dv > 0][:6] \
        if arm0 else []
    for p in worst_papers:
        rr = [r for r in mon if r["paper_id"] == p]
        print("    paper %s -- %d monitor rows" % (p, len(rr)))
        for r in rr[:6]:
            tags = []
            if hyp_count[r["hypothesis"]] > 1:
                tags.append("DUPLICATE(hypothesis x%d)" % hyp_count[r["hypothesis"]])
            if combo_count[(r["parent_smiles"], r["objective"])] > 1:
                tags.append("DUPLICATE(input x%d)" % combo_count[(r["parent_smiles"], r["objective"])])
            txt = "%s %s" % (r["hypothesis"], r["strategy"])
            if GENERIC.search(txt) and not OPERATION.search(txt):
                tags.append("GENERIC(goal, no operation)")
            if len(target_by_input[(r["parent_smiles"], r["objective"])]) > 1:
                tags.append("CONFLICTING(%d targets for one input)"
                            % len(target_by_input[(r["parent_smiles"], r["objective"])]))
            if not tags:
                tags.append("none of the three")
            print("       %-18s %s" % (r["pair_uid"][:18], " · ".join(tags)))
            print("          hypothesis: %s" % str(r["hypothesis"])[:96])
            rows_out.append({"paper_id": p, "pair_uid": r["pair_uid"], "tags": tags,
                             "hypothesis": r["hypothesis"], "strategy": r["strategy"]})
    doc["worst_paper_rows_classified"] = rows_out

    # ---- 3. cohort
    print("\n3. GPT- vs CLAUDE-EXTRACTED SUPERVISION   (panel field `engine`)")
    eng = collections.Counter(r.get("engine") for r in panel)
    engm = collections.Counter(r.get("engine") for r in mon)
    print("   training panel: %s" % dict(eng))
    print("   monitor       : %s" % dict(engm))
    for e in sorted(set(eng) | set(engm)):
        sub = [r for r in panel if r.get("engine") == e]
        if not sub:
            continue
        hl = [len(str(r.get("hypothesis") or "").split()) for r in sub]
        gen = sum(1 for r in sub if GENERIC.search(str(r.get("hypothesis")) + " " +
                                                   str(r.get("strategy")))
                  and not OPERATION.search(str(r.get("hypothesis")) + " " + str(r.get("strategy"))))
        print("   %-8s rows %5d · pubs %4d · hypothesis words median %3d · GENERIC (goal, no "
              "operation) %5d = %.1f%%"
              % (e, len(sub), len({r["paper_id"] for r in sub}), statistics.median(hl), gen,
                 100.0 * gen / len(sub)))
    doc["cohort"] = {"panel": dict(eng), "monitor": dict(engm)}

    # ---- 4. conflicting labels
    print("\n4. CONFLICTING LABELS -- the same input with different targets, PER TASK")
    conf = {}
    for task, inp, tgt in (("M1 / M3-M  (p,o)->product", ("parent_smiles", "objective"), ("product",)),
                           ("M3-R       (p,o)->H,S", ("parent_smiles", "objective"),
                            ("hypothesis", "strategy")),
                           ("M5-H       (p,o)->H", ("parent_smiles", "objective"), ("hypothesis",))):
        m = collections.defaultdict(set)
        for r in panel:
            m[tuple(str(r[f]) for f in inp)].add(tuple(str(r[f]) for f in tgt))
        multi = {k: len(v) for k, v in m.items() if len(v) > 1}
        rows_affected = sum(1 for r in panel
                            if tuple(str(r[f]) for f in inp) in multi)
        print("   %-28s inputs %5d · WITH >1 TARGET %5d (%.1f%%) · rows affected %5d (%.1f%%) · "
              "max targets %d"
              % (task, len(m), len(multi), 100.0 * len(multi) / len(m), rows_affected,
                 100.0 * rows_affected / len(panel), max(multi.values()) if multi else 0))
        conf[task] = {"inputs": len(m), "inputs_with_multiple_targets": len(multi),
                      "rows_affected": rows_affected,
                      "max_targets_for_one_input": max(multi.values()) if multi else 0}
    doc["conflicting_labels"] = conf
    print("   A multi-target input is NOT automatically a defect: several published products from one")
    print("   parent are legitimate. It IS duplicate supervision on the prompt, and for the reasoning")
    print("   tasks it means one prompt is trained toward several different rationales.")

    json.dump(doc, open(a.out, "w"), indent=1)
    print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
