#!/usr/bin/env python3
"""Does AGGREGATE early stopping terminate a component that is still improving?

No GPU: this reads the per-field values already recorded in the monitor re-score for the four
production arms. The stop rule fires on the AGGREGATE, so a field still falling can in principle be
cut off by a saturated one -- and that would be a defect of our own design rather than a property of
the data.

WHAT COUNTS AS AN ANSWER, fixed before the numbers are read:
  - a component is STILL IMPROVING at the selected checkpoint if its own value at a LATER evaluated
    checkpoint is LOWER than at the selected one, by more than the stop rule's own relative threshold
  - the aggregate is what selected, so if ANY component's own minimum sits at a LATER checkpoint than
    the aggregate's, the aggregate cut that component off
  - 'no later checkpoint exists' is NOT evidence either way and is reported as such
Per-field values are only comparable within one field: the fields have different scales and different
denominators, so no cross-field ranking is drawn.
"""
import argparse
import glob
import json
import os

THRESHOLD = 0.005          # the production stop rule's relative improvement threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore-dir",
                    default=os.path.expanduser("~/Documents/SARsmith_overnight_artifacts_20261226/"
                                               "rescore_per_paper"))
    ap.add_argument("--out", default="data/baselines/AGGREGATE_STOP_VS_COMPONENT.json")
    a = ap.parse_args()

    doc = {"threshold": THRESHOLD, "arms": {},
           "question": "does aggregate early stopping terminate a component still improving?"}
    print("=" * 112)
    print("AGGREGATE STOP vs PER-COMPONENT MINIMA   (no GPU: reads the recorded per-field re-score)")
    print("   a component's own minimum at a LATER checkpoint than the aggregate's = the aggregate")
    print("   cut it off. Fields are compared only to THEMSELVES: different scales, different")
    print("   denominators, so no cross-field ranking is drawn.")
    print("=" * 112)

    for f in sorted(glob.glob(os.path.join(a.rescore_dir, "MONITOR_RESCORE_*.json"))):
        arm = os.path.basename(f).replace("MONITOR_RESCORE_", "").replace(".json", "")
        d = json.load(open(f))
        cks = [c for c in (d.get("checkpoints") or []) if c.get("field_values")]
        if len(cks) < 2:
            print("\n   %s: fewer than 2 checkpoints carry field_values -- NOT EXAMINABLE" % arm)
            doc["arms"][arm] = {"status": "not_examinable_fewer_than_two_field_value_checkpoints"}
            continue
        # order: frozen, then the snapshots, then the ck_step_* by step
        def rank(c):
            lab = str(c.get("label", ""))
            if "frozen" in lab:
                return -1
            try:
                return int("".join(ch for ch in lab if ch.isdigit()) or 0)
            except Exception:
                return 0
        cks.sort(key=rank)
        labels = [c.get("label") for c in cks]
        fields = sorted({k for c in cks for k in (c.get("field_values") or {})})

        # the AGGREGATE minimum, over the checkpoints that carry a recorded aggregate
        agg = [(c.get("label"), c.get("expected_value")) for c in cks
               if c.get("expected_value") is not None and "frozen" not in str(c.get("label"))]
        agg_min_lab = min(agg, key=lambda kv: kv[1])[0] if agg else None

        print("\n   %s   checkpoints: %s" % (arm, " -> ".join(str(l) for l in labels)))
        print("      aggregate minimum at: %s" % agg_min_lab)
        rows = {}
        for fld in fields:
            series = [(c.get("label"), (c.get("field_values") or {}).get(fld)) for c in cks
                      if (c.get("field_values") or {}).get(fld) is not None
                      and "frozen" not in str(c.get("label"))]
            if len(series) < 2:
                print("      %-12s fewer than 2 trained points -- NOT EXAMINABLE" % fld)
                rows[fld] = {"status": "not_examinable"}
                continue
            lab_min, v_min = min(series, key=lambda kv: kv[1])
            at_agg = dict(series).get(agg_min_lab)
            later = lab_min != agg_min_lab and rank(
                next(c for c in cks if c.get("label") == lab_min)) > rank(
                next(c for c in cks if c.get("label") == agg_min_lab))
            rel = ((at_agg - v_min) / at_agg) if (at_agg and at_agg > 0) else None
            verdict = ("CUT OFF: own minimum is LATER than the aggregate's, by %.2f%% > %.1f%%"
                       % (100 * rel, 100 * THRESHOLD)) if (later and rel is not None
                                                           and rel > THRESHOLD) else \
                      ("later minimum but only %.2f%% -- INSIDE the stop threshold"
                       % (100 * rel) if (later and rel is not None) else
                       "own minimum is at or before the aggregate's: NOT cut off")
            print("      %-12s own min %s (%.5f) · at aggregate min %s · %s"
                  % (fld, lab_min, v_min,
                     ("%.5f" % at_agg) if at_agg is not None else "n/a", verdict))
            rows[fld] = {"own_minimum_at": lab_min, "own_minimum": v_min,
                         "value_at_aggregate_minimum": at_agg,
                         "relative_gap": rel, "cut_off": bool(later and rel and rel > THRESHOLD),
                         "series": series}
        doc["arms"][arm] = {"aggregate_minimum_at": agg_min_lab, "fields": rows,
                            "checkpoints": labels}

    cut = [(arm, fld) for arm, v in doc["arms"].items()
           for fld, r in (v.get("fields") or {}).items() if r.get("cut_off")]
    print("\n" + "=" * 112)
    print("   COMPONENTS CUT OFF BY THE AGGREGATE: %d" % len(cut))
    for arm, fld in cut:
        print("      %s / %s" % (arm, fld))
    if not cut:
        print("      none -- on these checkpoints no component's own minimum is later than the")
        print("      aggregate's by more than the stop threshold. That is a statement about the")
        print("      CHECKPOINTS THAT EXIST, not about every step: evaluation points are sparse")
        print("      (27/54/81/108), so a component improving BETWEEN them is invisible here.")
    doc["components_cut_off"] = [{"arm": a_, "field": f_} for a_, f_ in cut]
    json.dump(doc, open(a.out, "w"), indent=1)
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
