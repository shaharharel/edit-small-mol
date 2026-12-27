#!/usr/bin/env python3
"""Per-component table: frozen / best / best step / final / train-validation gap / exposure.

PRIMARY READOUTS are held-out CONTENT loss and the GENERALIZATION GAP. ||dW|| is demoted to
descriptive and does not appear here at all: a weight-norm change says how far the adapter moved, not
whether what it learned generalises.

TRAIN values come from each run's own `field_losses` in train_log.jsonl. VALIDATION values come from
the monitor re-score. The gap is train MINUS validation on the SAME field -- never across fields,
which have different scales and different denominators.

A GAP THAT WIDENS WHILE TRAIN FALLS IS OVERFITTING, NOT SATURATION, and the two are distinguishable
only by having both series. A train curve alone cannot tell them apart, which is why this table exists
rather than a train-loss plot.

Rows-averaged-over is printed per field per evaluation, because `dedupe_plans` collapses the M3-R
monitor from 240 rows to 39 prompts and that is INVISIBLE in the aggregate.
"""
import argparse
import collections
import glob
import json
import os
import statistics

RESCORE = os.path.expanduser("~/Documents/SARsmith_overnight_artifacts_20261226/rescore_per_paper")
LOGS = "review_packages/training_review_v5.1/runs"
EXTRA_LOGS = "data/covf_v93_runs"
CONTENT = ("hypothesis", "strategy", "product")
# component -> which arm it belongs to, as the user specified
COMPONENTS = [("M3-R", ("hypothesis", "strategy", "_structure")),
              ("M3-M", ("product", "_structure")),
              ("M1", ("product", "_structure"))]


def train_series(run):
    for base in (LOGS, EXTRA_LOGS):
        p = os.path.join(base, run, "train_log.jsonl")
        if os.path.exists(p):
            break
    else:
        return None, None
    out = collections.defaultdict(list)
    for line in open(p):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        fl = r.get("field_losses") or {}
        if not isinstance(fl, dict) or r.get("step") is None:
            continue
        for k, v in fl.items():
            if isinstance(v, (int, float)):
                out[k].append((r["step"], float(v)))
    return out, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/COMPONENT_TABLE.json")
    a = ap.parse_args()
    expo = json.load(open("data/baselines/UNIQUE_SUPERVISION_AT_MINIMUM.json"))
    doc = {"primary_readouts": ["held-out content loss", "generalization gap"],
           "dW_note": "||dW|| is DESCRIPTIVE ONLY and is deliberately absent: a weight-norm change "
                      "says how far the adapter moved, not whether what it learned generalises.",
           "gap_definition": "train MINUS validation on the SAME field; never across fields",
           "components": {}}
    print("=" * 122)
    print("PER-COMPONENT TABLE   primary readouts: HELD-OUT CONTENT LOSS and the GENERALIZATION GAP")
    print("   ||dW|| demoted to descriptive and absent here by design.")
    print("   gap = train - validation on the SAME field. A gap that WIDENS while train FALLS is")
    print("   OVERFITTING, not saturation -- and only having BOTH series distinguishes them.")
    print("=" * 122)

    for arm, fields in COMPONENTS:
        key = {"M3-R": "M3R", "M3-M": "M3M", "M1": "M1"}[arm]
        run = {"M3-R": "m3r", "M3-M": "m3m", "M1": "m1"}[arm]
        f = os.path.join(RESCORE, "MONITOR_RESCORE_%s.json" % key)
        if not os.path.exists(f):
            print("\n   %s: re-score ABSENT (%s) -- reported, not skipped" % (arm, f))
            continue
        d = json.load(open(f))
        cks = [c for c in (d.get("checkpoints") or []) if c.get("field_values")]
        tr, trp = train_series(run)
        print("\n   %s    validation: %s" % (arm, os.path.basename(f)))
        print("        train: %s" % (trp or "LOG ABSENT"))
        print("        monitor rows scored %s · prompts %s   <- dedupe_plans collapses rows to"
              " prompts; invisible in the aggregate"
              % (cks[0].get("rows_scored") if cks else "?",
                 cks[0].get("n_prompts") if cks else "?"))
        print("        %-12s %9s %9s %11s %9s %11s" % ("field", "frozen", "best", "best step",
                                                       "final", "train-val gap"))
        doc["components"][arm] = {"fields": {}, "monitor_rows_scored":
                                  cks[0].get("rows_scored") if cks else None,
                                  "monitor_prompts": cks[0].get("n_prompts") if cks else None,
                                  "train_log": trp}
        for fld in fields:
            series = [(c.get("label"), (c.get("field_values") or {}).get(fld)) for c in cks
                      if (c.get("field_values") or {}).get(fld) is not None]
            if not series:
                print("        %-12s NOT PRESENT in this arm's field_values" % fld)
                doc["components"][arm]["fields"][fld] = {"status": "not_present"}
                continue
            froz = next((v for l, v in series if "frozen" in str(l)), None)
            trained = [(l, v) for l, v in series if "frozen" not in str(l)]
            blab, bval = min(trained, key=lambda kv: kv[1]) if trained else (None, None)
            flab, fval = trained[-1] if trained else (None, None)
            gap = None
            if tr and fld in tr and bval is not None:
                # train value nearest the SELECTED step, so the gap is read at the same point
                step = int("".join(ch for ch in str(blab) if ch.isdigit()) or 0)
                near = min(tr[fld], key=lambda sv: abs(sv[0] - step))
                gap = near[1] - bval
            print("        %-12s %9s %9s %11s %9s %11s"
                  % (fld,
                     ("%.5f" % froz) if froz is not None else "--",
                     ("%.5f" % bval) if bval is not None else "--",
                     str(blab).replace("snapshot_best_step_000", "best_"),
                     ("%.5f" % fval) if fval is not None else "--",
                     ("%+.4f" % gap) if gap is not None else "no train series"))
            doc["components"][arm]["fields"][fld] = {
                "frozen": froz, "best": bval, "best_step": blab, "final": fval,
                "train_minus_validation_at_best": gap, "series": series}
        e = expo.get(run)
        if e:
            print("        unique supervision AT THE MINIMUM (step %s): %d records · %d prompts · "
                  "%d distinct hyp · %d distinct strat · %d distinct products"
                  % (e["selected_step"], e["records"], e["prompts"], e["distinct_hypotheses"],
                     e["distinct_strategies"], e["distinct_products"]))
            doc["components"][arm]["exposure_at_minimum"] = e

    # The overfitting series the question turns on, reproduced per component where both exist.
    print("\n" + "=" * 122)
    print("   TRAIN vs VALIDATION, the overfitting question. A train series alone cannot answer it.")
    for run, arm in (("expanded_m3r", "M3-R expanded"), ("m3r", "M3-R production"),
                     ("m2", "M2 production")):
        tr, trp = train_series(run)
        if not tr:
            print("      %-18s train log ABSENT -- reported, not skipped" % arm)
            continue
        for fld in ("hypothesis", "strategy"):
            if fld not in tr:
                continue
            s = sorted(tr[fld])
            lo, hi = s[0], s[-1]
            print("      %-18s %-11s train %.4f (step %d) -> %.4f (step %d)   delta %+.4f"
                  % (arm, fld, lo[1], lo[0], hi[1], hi[0], hi[1] - lo[1]))
    json.dump(doc, open(a.out, "w"), indent=1)
    print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
