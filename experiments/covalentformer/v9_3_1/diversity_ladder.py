#!/usr/bin/env python3
"""Exposure x generalization LADDER across arms spanning 463 -> 983 -> 2,977 unique hypotheses.

THE QUESTION: does expanding the pool of unique hypotheses improve generalization and DELAY
overfitting? Three arms span that range, so this is a ladder rather than three separate runs.

NOTHING IS POOLED. Each arm is reported against ITS OWN denominator, confirmed by reading its panel
rather than inferred -- the 37% error was exactly a numerator from one population over a denominator
from another.

OVERFITTING-ONSET RULE, FIXED BEFORE THE NUMBERS AND APPLIED IDENTICALLY TO EVERY ARM:
    the FIRST validation point AFTER the minimum at which the gap EXCEEDS its value at the minimum.
A rule chosen after seeing the curves would be chosen to fit them.

THE AXIS IS UNIQUE EXPOSURE, NOT STEPS. Validation hypothesis loss is plotted against unique
hypotheses consumed, because that is the pairing the question asks for and the two axes diverge: an
arm that saturates its pool stacks its last points at one x value while its gap keeps opening.

Validation is the HYPOTHESIS field specifically -- not the aggregate, which is ~95% formatting, and
not content-pooled, which mixes fields with different scales.
"""
import argparse
import collections
import glob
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


def nz(r, k):
    return str(r.get(k) or "").strip() not in ("", "None", "nan")


def load_panel(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            rows[r["pair_uid"]] = r
    return rows


def consumed_uids(log, before_step=None):
    """pair_uids consumed strictly BEFORE before_step (None = the whole log)."""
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
    """Which panel did this run train on? Decided by pair_uid resolution, never inferred."""
    uids = set(consumed_uids(log))
    if not uids:
        return None, {}
    scores = {}
    for name, path in PANELS.items():
        if not os.path.exists(path):
            continue
        s = {json.loads(l)["pair_uid"] for l in open(path) if l.strip()}
        scores[name] = len(uids & s) / len(uids)
    best = max(scores, key=scores.get) if scores else None
    return (best if best and scores[best] >= 0.999 else None), scores


def train_field(log, field):
    out = []
    for line in open(log):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        fl = r.get("field_losses") or {}
        if isinstance(fl, dict) and r.get("step") is not None and isinstance(fl.get(field),
                                                                            (int, float)):
            out.append((r["step"], float(fl[field])))
    return out


def validation_points(arm_key, run_dir):
    """(step, hypothesis validation loss, is_trained) from whichever record the arm has."""
    f = os.path.join(RESCORE, "MONITOR_RESCORE_%s.json" % arm_key)
    if os.path.exists(f):
        pts = []
        for c in json.load(open(f)).get("checkpoints") or []:
            v = (c.get("field_values") or {}).get("hypothesis")
            if v is None:
                continue
            lab = str(c.get("label"))
            st = int("".join(ch for ch in lab if ch.isdigit()) or 0)
            pts.append((st, float(v), "frozen" not in lab))
        return sorted(pts), f
    es = os.path.join(run_dir or "", "early_stopping.json")
    if run_dir and os.path.exists(es):
        hist = json.load(open(es)).get("history") or []
        # The step must come from a `step_NNNNNN` token, never from loose digits in a path: a run
        # directory named with a timestamp supplies digits that read as a plausible step number.
        def ckpt_step(h):
            m = re.search(r"step_(\d+)", str(h.get("ckpt") or ""))
            return int(m.group(1)) if m else None
        # Most entries carry only `epoch`. Derive steps-per-epoch from an entry that has BOTH a
        # step-bearing checkpoint and an epoch, and REFUSE if none does -- a hardcoded scale would
        # silently mislabel every point.
        spe = None
        for h in hist:
            cs, ep = ckpt_step(h), h.get("epoch")
            if cs is not None and ep:
                spe = cs / float(ep)
                break
        pts = []
        for h in hist:
            d = h.get("detail") or {}
            v = (d.get("field_values") or {}).get("hypothesis")
            if v is None:
                continue
            st = ckpt_step(h)
            if st is None:
                if spe is None:
                    continue  # unlabellable: dropped rather than given a wrong step
                st = int(round(float(h.get("epoch") or 0) * spe))
            pts.append((st, float(v), bool(h.get("is_trained"))))
        return sorted(pts), es
    return [], None


def onset(rows):
    """first validation point AFTER the minimum whose gap EXCEEDS the gap at the minimum."""
    tr = [r for r in rows if r["is_trained"] and r["gap"] is not None]
    if len(tr) < 2:
        return None
    mn = min(tr, key=lambda r: r["validation_hypothesis"])
    after = [r for r in tr if r["step"] > mn["step"]]
    for r in after:
        if r["gap"] > mn["gap"]:
            return r
    return None


ARMS = [
    {"name": "historical M3-R", "rescore_key": "M3R",
     "log": "review_packages/training_review_v5.1/runs/m3r/train_log.jsonl", "run_dir": None},
    {"name": "expanded M3-R", "rescore_key": None,
     "log": "data/covf_v93_runs/expanded_m3r/train_log.jsonl",
     "run_dir": "data/covf_v93_runs/expanded_m3r"},
    {"name": "M5-H", "rescore_key": None,
     "log": "data/covf_v93_runs/m5h/train_log.jsonl", "run_dir": "data/covf_v93_runs/m5h"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/DIVERSITY_LADDER.json")
    a = ap.parse_args()
    doc = {"question": "does expanding unique hypotheses improve generalization and delay "
                       "overfitting?",
           "onset_rule": "first validation point AFTER the minimum at which the gap EXCEEDS its "
                         "value at the minimum; fixed before the numbers, identical for all arms",
           "axis": "unique hypotheses consumed, NOT steps",
           "validation_field": "hypothesis (not aggregate, not content-pooled)",
           "pooling": "NONE -- each arm against its own denominator", "arms": {}}
    print("=" * 118)
    print("DIVERSITY LADDER   validation HYPOTHESIS loss against UNIQUE HYPOTHESES CONSUMED")
    print("   onset rule, fixed BEFORE the numbers: first validation point after the minimum whose")
    print("   gap EXCEEDS the gap at the minimum. Applied identically to every arm.")
    print("   NO POOLING. Each arm uses its OWN panel denominator, read from the panel.")
    print("=" * 118)
    for spec in ARMS:
        name = spec["name"]
        if not os.path.exists(spec["log"]):
            print("\n   %-18s TRAINING LOG ABSENT (%s) -- reported, not skipped"
                  % (name, spec["log"]))
            doc["arms"][name] = {"status": "log_absent", "log": spec["log"]}
            continue
        panel_name, scores = identify_panel(spec["log"])
        if panel_name is None:
            print("\n   %-18s PANEL NOT IDENTIFIABLE -- refusing to assign a denominator." % name)
            print("        resolution: %s"
                  % "  ".join("%s %.1f%%" % (k, 100 * v) for k, v in sorted(scores.items())))
            doc["arms"][name] = {"status": "panel_unidentifiable", "resolution": scores}
            continue
        panel = load_panel(PANELS[panel_name])
        total = len({str(r["hypothesis"]) for r in panel.values() if nz(r, "hypothesis")})
        tr = train_field(spec["log"], "hypothesis")
        vpts, vsrc = validation_points(spec["rescore_key"], spec["run_dir"])
        print("\n   %s" % name)
        print("        panel %s  (%d rows, %d unique hypotheses) -- identified by pair_uid "
              "resolution at %.1f%%" % (panel_name, len(panel), total, 100 * scores[panel_name]))
        print("        validation source: %s" % (vsrc or "NONE"))
        if panel_name.endswith("UNSAFE"):
            print("        *** this panel carries historically held-out publications; its "
                  "generalization figures are")
            print("            not comparable to a clean arm's for the onset question ***")
        if not vpts:
            print("        NO VALIDATION POINTS -- the arm has not produced any yet")
            doc["arms"][name] = {"status": "no_validation_points", "panel": panel_name,
                                 "total_unique_hypotheses": total}
            continue
        print("        %6s %9s %9s %9s %14s %9s" % ("step", "train", "valid", "gap",
                                                    "uniq hyp", "coverage"))
        rows = []
        for st, v, trained in vpts:
            if not trained:
                print("        %6s %9s %9.4f %9s %14s %9s"
                      % ("frozen", "--", v, "--", "0/%d" % total, "0.0%"))
                rows.append({"step": 0, "is_trained": False, "train_hypothesis": None,
                             "validation_hypothesis": v, "gap": None,
                             "unique_hypotheses": 0, "coverage_pct": 0.0})
                continue
            res = [panel[u] for u in consumed_uids(spec["log"], st) if u in panel]
            uh = len({str(r["hypothesis"]) for r in res if nz(r, "hypothesis")})
            t = min(tr, key=lambda sv: abs(sv[0] - st))[1] if tr else None
            gap = (v - t) if t is not None else None
            print("        %6d %9s %9.4f %9s %14s %8.1f%%"
                  % (st, ("%.4f" % t) if t is not None else "--", v,
                     ("%+.4f" % gap) if gap is not None else "--",
                     "%d/%d" % (uh, total), 100.0 * uh / total))
            rows.append({"step": st, "is_trained": True, "train_hypothesis": t,
                         "validation_hypothesis": v, "gap": gap, "unique_hypotheses": uh,
                         "coverage_pct": 100.0 * uh / total})
        on = onset(rows)
        mn = min([r for r in rows if r["is_trained"]],
                 key=lambda r: r["validation_hypothesis"], default=None)
        if mn:
            print("        MINIMUM  step %d · validation %.4f · coverage %.1f%%"
                  % (mn["step"], mn["validation_hypothesis"], mn["coverage_pct"]))
        if on:
            print("        ONSET    step %d · coverage AT ONSET %.1f%% · gap %+.4f (vs %+.4f at "
                  "the minimum)" % (on["step"], on["coverage_pct"], on["gap"], mn["gap"]))
        else:
            print("        ONSET    NOT YET REACHED under the stated rule -- not 'no overfitting'")
        doc["arms"][name] = {"panel": panel_name, "panel_rows": len(panel),
                            "total_unique_hypotheses": total,
                            "panel_identified_by_resolution": scores[panel_name],
                            "carries_held_out_publications": panel_name.endswith("UNSAFE"),
                            "validation_source": vsrc, "series": rows,
                            "minimum": mn, "onset": on}
    json.dump(doc, open(a.out, "w"), indent=1)
    print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
