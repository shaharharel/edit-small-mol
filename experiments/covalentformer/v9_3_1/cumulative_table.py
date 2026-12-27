#!/usr/bin/env python3
"""THE CUMULATIVE EVIDENCE TABLE. One file. Recomputes nothing.

Every column is EXTRACTED from an artifact already on disk and the artifact is named in the row, so a
cell cannot drift from the finding it displays and the table cannot become a second implementation of a
metric that already exists.

RANKING, fixed in advance:
    1 held-out content loss · 2 reasoning quality and lightweight generation
    3 generalization gap · 4 unique supervision at the best checkpoint · 5 efficiency

NEVER RANK A CONFIGURATION UP FOR A SMALLER GAP CAUSED BY UNDERFITTING. The small rungs of a scaling
ladder produce exactly that, and a gap column alone cannot distinguish it from genuine regularization.
So the ABSOLUTE held-out loss prints beside every gap, in the same row, and a row whose validation loss
is worse than the frozen reference is marked UNDERFIT rather than credited with a small gap.

Absences are typed, never zero:
    pending_gen   the run has not produced this yet
    not_exam      the measurement is not examinable on this artifact
    input_absent  computable in principle, the input is not on this machine
    UNOBTAIN      no such field exists anywhere; never a zero
"""
import argparse
import collections
import glob
import json
import os

RESCORE = os.path.expanduser("~/Documents/SARsmith_overnight_artifacts_20261226/rescore_per_paper")
SRC = {
    "ladder": "data/baselines/DIVERSITY_LADDER.json",
    "component": "data/baselines/COMPONENT_TABLE.json",
    "content_gap": "data/baselines/CONTENT_ONLY_GAP.json",
    "exposure": "data/baselines/EXPOSURE_X_GENERALIZATION.json",
    "stream": "data/baselines/PRESENTED_STREAM_AUDIT.json",
}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def runtime_from_log(log):
    """Total stepping seconds and step count. EXCLUDES model load -- stated, not smoothed."""
    if not os.path.exists(log):
        return None, None
    tot, n = 0.0, 0
    for line in open(log):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        s = r.get("step_seconds")
        if isinstance(s, (int, float)):
            tot += float(s)
            n += 1
    return (tot if n else None), (n or None)


# configuration -> (rescore key, train log, panel label, status)
CONFIGS = [
    ("M1 historical", "M1", "review_packages/training_review_v5.1/runs/m1/train_log.jsonl",
     "fit_only_v3", "complete"),
    ("M2 historical", "M2", "review_packages/training_review_v5.1/runs/m2/train_log.jsonl",
     "fit_only_v3", "complete"),
    ("M3-M historical", "M3M", "review_packages/training_review_v5.1/runs/m3m/train_log.jsonl",
     "fit_only_v3", "complete"),
    ("M3-R historical", "M3R", "review_packages/training_review_v5.1/runs/m3r/train_log.jsonl",
     "fit_only_v3", "complete"),
    ("M3-R expanded (contam)", "LADDER:expanded M3-R",
     "data/covf_v93_runs/expanded_m3r/train_log.jsonl",
     "core_v2_scoped_UNSAFE", "stopped/quarantined"),
    ("M3-M expanded (contam)", None, "data/covf_v93_runs/expanded_m3m/train_log.jsonl",
     "core_v2_scoped_UNSAFE", "stopped/quarantined"),
    ("M3-R expanded (clean)", None, "data/covf_v93_runs/expanded_m3r_clean/train_log.jsonl",
     "core_safe_v2", "running"),
    ("P-H (M5-H) 987 pool", None, "data/covf_v93_runs/m5h/train_log.jsonl",
     "m5h_safe (arms-restricted)", "running"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/CUMULATIVE_TABLE.txt")
    ap.add_argument("--json-out", default="data/baselines/CUMULATIVE_TABLE.json")
    a = ap.parse_args()
    src = {k: load(v) for k, v in SRC.items()}
    L = []
    W = L.append
    W("=" * 150)
    W("CUMULATIVE EVIDENCE TABLE   every cell EXTRACTED from a named artifact; nothing recomputed")
    W("")
    W("RANKING, fixed in advance: 1 held-out content loss · 2 reasoning quality · 3 gap ·")
    W("                          4 unique supervision at best · 5 efficiency")
    W("")
    W("*** A SMALLER GAP CAUSED BY UNDERFITTING IS NOT AN IMPROVEMENT. The absolute held-out loss")
    W("    prints beside every gap in the same row, and a row whose validation loss is WORSE than its")
    W("    own frozen reference is marked UNDERFIT rather than credited with a small gap. ***")
    W("")
    W("Absences are typed: pending_gen · not_exam · input_absent · UNOBTAIN. Never zero.")
    W("=" * 150)
    W("")
    hdr = ("%-24s %-20s %9s %9s %9s %7s %16s %9s %10s %-8s"
           % ("configuration", "panel", "frozen", "train", "valid", "best", "uniq cov @best",
              "gap", "runtime", "status"))
    W(hdr)
    W("-" * len(hdr))
    out = {"ranking": ["held-out content loss", "reasoning quality", "generalization gap",
                       "unique supervision at best", "efficiency"],
           "underfit_rule": "a row whose validation loss exceeds its own frozen reference is "
                            "UNDERFIT; a small gap there is not an improvement",
           "sources": {k: (v if os.path.exists(v) else "ABSENT") for k, v in SRC.items()},
           "rows": {}}
    for name, key, log, panel, status in CONFIGS:
        froz = tr = va = best = cov = gap = None
        notes = []
        # held-out + gap come from the content-only artifact where it exists, else the re-score
        _rk = key if (key and not str(key).startswith("LADDER:")) else None
        cg = (src["content_gap"] or {}).get(_rk) if _rk else None
        if cg and cg.get("series"):
            s = cg["series"]
            mn = min(s, key=lambda r: r["validation"])
            tr, va, best, gap = mn["train"], mn["validation"], mn["step"], mn["gap"]
        exp = (src["exposure"] or {}).get("arms", {}).get(_rk) if _rk else None
        if exp:
            froz = exp.get("frozen_content_only")
            # Coverage is DERIVED from unique_hypotheses over the panel total; this artifact
            # records no coverage_pct, and guessing a key name is how a clean zero gets made.
            total = (src["exposure"] or {}).get("distinct_hypotheses_in_panel")
            if best is not None and total:
                m = [r for r in exp.get("series", []) if r.get("step") == best]
                if m and m[0].get("unique_hypotheses") is not None:
                    cov = 100.0 * m[0]["unique_hypotheses"] / total
                elif m:
                    notes.append("series row present but carries no unique_hypotheses; "
                                 "keys: %s" % sorted(m[0].keys()))
        # An arm with no re-score key may still have measured points in the LADDER artifact.
        # Reporting pending_gen for a measurement that exists is a FALSE ABSENCE, which is the
        # same defect as a zero for an absence, pointing the other way.
        if va is None and key and str(key).startswith("LADDER:") and src["ladder"]:
            lad = (src["ladder"].get("arms") or {})
            want = str(key).split(":", 1)[1]
            hit = lad.get(want)
            if hit is None:
                notes.append("ladder arm %r NOT FOUND; present: %s" % (want, sorted(lad)))
            if hit and hit.get("minimum"):
                mnl = hit["minimum"]
                tr = mnl.get("train_hypothesis")
                va = mnl.get("validation_hypothesis")
                best = mnl.get("step")
                gap = mnl.get("gap")
                cov = mnl.get("coverage_pct")
                notes.append("held-out is the HYPOTHESIS field from the ladder artifact, not "
                             "content-only: NOT comparable to the content-only rows above")
                froz = None
        if cov is None and src["ladder"]:
            for armname, v in (src["ladder"].get("arms") or {}).items():
                if v.get("minimum") and armname.lower().replace(" ", "").endswith(
                        name.split()[0].lower().replace("-", "")):
                    cov = v["minimum"].get("coverage_pct")
        rt, nst = runtime_from_log(log)
        if not os.path.exists(log):
            notes.append("log absent")
            status = status if status != "complete" else "pending_gen"
        underfit = (froz is not None and va is not None and va >= froz)
        fmt = lambda x, f="%.4f": (f % x) if isinstance(x, (int, float)) else (x or "pending_gen")
        W("%-24s %-20s %9s %9s %9s %7s %16s %9s %10s %-8s"
          % (name, panel[:20], fmt(froz), fmt(tr), fmt(va),
             (str(best) if best is not None else "--"),
             ("%.1f%%" % cov) if isinstance(cov, (int, float)) else "pending_gen",
             ("%+.4f" % gap) if isinstance(gap, (int, float)) else "pending_gen",
             ("%.0fs" % rt) if rt else "not_exam",
             status))
        if underfit:
            W("%-24s   ^^ UNDERFIT: held-out loss %.4f is NOT better than its frozen reference %.4f;"
              " a small gap here is not an improvement" % ("", va, froz))
        if notes:
            W("%-24s   note: %s" % ("", "; ".join(notes)))
        out["rows"][name] = {"panel": panel, "status": status, "frozen_content": froz,
                             "train_content": tr, "validation_content": va, "best_step": best,
                             "unique_coverage_at_best_pct": cov, "gap_at_best": gap,
                             "stepping_seconds": rt, "steps_logged": nst,
                             "underfit": underfit, "notes": notes}
    W("")
    W("RUNTIME EXCLUDES MODEL LOAD. Measured load on this backbone is 22.1-23.0 s warm (2.5% of")
    W("wall); a COLD load is not measured by any artifact here and is plausibly far larger.")
    W("")
    # the stream audit, as its own block: these are properties of the data, not of a configuration
    if src["stream"]:
        W("PRESENTED-STREAM PROPERTIES (data, not configuration) -- from PRESENTED_STREAM_AUDIT.json")
        W("   %-22s %13s %13s %8s %11s %9s"
          % ("arm", "presentations", "distinct rows", "repeat", "exact dup %", "max/paper"))
        for arm, v in (src["stream"].get("arms") or {}).items():
            if not v.get("presentations"):
                continue
            dup = v.get("exact_input_target_duplicate_presentations") or 0
            W("   %-22s %13d %13d %7.2fx %10.1f%% %9s"
              % (arm, v["presentations"], v["distinct_rows"],
                 v["presentations"] / max(v["distinct_rows"], 1),
                 100.0 * dup / max(v["presentations"], 1),
                 str(v.get("paper_id_max_presentations", "not_exam"))))
        W("")
    W("WHAT THIS TABLE CANNOT SHOW, stated rather than left blank:")
    W("   reasoning quality and lightweight generation -- rank 2 of the criteria -- are pending_gen")
    W("   for every row; no generation has been run against any of these checkpoints.")
    W("   S (verified series recovery) is UNOBTAIN: no series field exists in any panel.")
    txt = "\n".join(L)
    open(a.out, "w").write(txt + "\n")
    json.dump(out, open(a.json_out, "w"), indent=1)
    print(txt)
    print("\n   wrote %s and %s" % (a.out, a.json_out))


if __name__ == "__main__":
    main()
