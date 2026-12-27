#!/usr/bin/env python3
"""Old-monitor and new-monitor values SIDE BY SIDE, each with its own denominator.

THE TWO ARE DIFFERENT INSTRUMENTS, NOT TWO READINGS, and this script will not let them be averaged,
differenced or ranked against one another:

    old monitor   240 rows ·  39 distinct combos for M3-R/M5-H · 24 publications · ALL historical TRAIN
    new monitor   240 rows · 240 distinct combos                · 100 publications · ALL historical VALIDATION

So the old monitor was a held-out SELECTION and the new one is held out BY PARTITION. A historical
figure is NEVER restated against the new instrument: the columns sit beside each other and the script
REFUSES to compute a delta between them.

TWO PROPERTIES OF THE NEW MONITOR THAT MUST TRAVEL WITH ITS NUMBERS:
  - 157 distinct hypotheses against 61 distinct strategies, so a hypothesis-vs-strategy comparison on
    this monitor is NOT comparing like denominators and must not be read as one.
  - its decidable-claim rate is close to training's, which makes it a CORRECT validation sample -- and
    is exactly why validation loss alone cannot separate learned chemistry from learned register.
"""
import argparse
import glob
import json
import os
import statistics

NEW_MONITOR_FACTS = {
    "rows": 240, "distinct_combinations": 240, "publications": 100,
    "partition": "historical VALIDATION (all 100)",
    "distinct_hypotheses": 157, "distinct_strategies": 61,
    "sha256_16": "11a92b9a039f9b76",
}
OLD_MONITOR_FACTS = {
    "rows": 240, "distinct_combinations_reasoning_arms": 39, "publications": 24,
    "partition": "historical TRAIN (all 24)",
    "distinct_hypotheses": 26, "max_hypothesis_repeats": 48,
}


def read(dirpath):
    out = {}
    for f in sorted(glob.glob(os.path.join(dirpath, "*", "MONITOR_RESCORE_*.json"))
                    + sorted(glob.glob(os.path.join(dirpath, "MONITOR_RESCORE_*.json")))):
        d = json.load(open(f))
        arm = os.path.basename(f).replace("MONITOR_RESCORE_", "").replace(".json", "")
        out[arm] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="directory of the OLD-monitor re-score")
    ap.add_argument("--new", help="directory of the NEW-monitor re-score (absent until it runs)")
    ap.add_argument("--out", default="data/baselines/MONITOR_SIDE_BY_SIDE.json")
    a = ap.parse_args()

    old = read(a.old)
    new = read(a.new) if a.new and os.path.isdir(a.new) else {}
    print("=" * 112)
    print("MONITOR VALUES SIDE BY SIDE -- TWO INSTRUMENTS, NOT TWO READINGS")
    print("   OLD  %s" % OLD_MONITOR_FACTS)
    print("   NEW  %s" % NEW_MONITOR_FACTS)
    print("   No delta between the columns is computed anywhere in this file, by design.")
    print("=" * 112)
    if not new:
        print("   NEW-MONITOR COLUMN: pending_gpu -- the re-score has not run yet. This is an ABSENT")
        print("   MEASUREMENT, not a zero and not a blank: run_rescore_new_monitor.sh produces it.")
    doc = {"old_monitor": OLD_MONITOR_FACTS, "new_monitor": NEW_MONITOR_FACTS,
           "never_restate": ("A figure measured on the old monitor is NEVER restated against the new "
                             "one. The old monitor is 39 distinct combinations for the reasoning arms "
                             "and all its publications are historical TRAIN; the new one is 240 "
                             "distinct and all historical VALIDATION."),
           "new_monitor_caveats": [
               "157 distinct hypotheses against 61 distinct strategies: a hypothesis-vs-strategy "
               "comparison on this monitor is NOT comparing like denominators.",
               "its decidable-claim rate is close to training's, which makes it a correct validation "
               "sample and is why validation loss alone cannot separate learned chemistry from "
               "learned register."],
           "arms": {}}

    print()
    print("   %-8s %-28s %14s %14s" % ("arm", "checkpoint", "OLD (240/39)", "NEW (240/240)"))
    for arm in sorted(set(old) | set(new)):
        od = {c.get("label"): c.get("expected_value") for c in (old.get(arm, {}).get("checkpoints") or [])}
        nd = {c.get("label"): c.get("expected_value") for c in (new.get(arm, {}).get("checkpoints") or [])}
        doc["arms"][arm] = {"old": od, "new": nd or "pending_gpu"}
        for ck in sorted(set(od) | set(nd)):
            ov, nv = od.get(ck), nd.get(ck)
            print("   %-8s %-28s %14s %14s"
                  % (arm, str(ck)[:28],
                     ("%.6f" % ov) if isinstance(ov, (int, float)) else (ov or "none"),
                     ("%.6f" % nv) if isinstance(nv, (int, float)) else
                     ("pending_gpu" if not nd else (nv or "none"))))
    json.dump(doc, open(a.out, "w"), indent=1)
    print()
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
