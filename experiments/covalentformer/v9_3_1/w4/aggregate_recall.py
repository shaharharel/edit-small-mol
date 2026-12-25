#!/usr/bin/env python3
"""W4: aggregate the publication-first recall assessment and UNBLIND X/Y to the two engines.

Phase 1 read 20 publications cold and inventoried what reasoning each paper actually supports.
Phase 2 judged both extractions against that inventory, blind to which system produced which and
with the X/Y label randomised PER PAPER. That randomisation is why a raw "X column" is a mixture
of both systems and means nothing until unblinded here -- two of the comparators spotted and
flagged this themselves, unprompted.

Per-engine rates are reported with a cluster bootstrap over PUBLICATIONS, because items inside
one paper are plainly not independent: on several papers a single defect accounts for most of one
engine's losses.

`omission_appropriate` is carried alongside `recovery` and never folded into it. A missed item
that the comparator judged `yes_appropriate` is not a recall failure, and a headline recall rate
computed without it understates both systems by an unequal margin.
"""
from __future__ import annotations
import json, os, sys, glob
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
from cluster_stats import cluster_bootstrap, wilson  # noqa: E402

# Vocabulary as the comparators actually wrote it. An earlier version of this list spelled the
# two partial categories "comparison_only"/"reasoning_only"; 134 of 554 judgements then fell into
# the unexpected bucket and disappeared from the printed breakdown. The recovered counts and the
# sign test were unaffected, but the partial-recovery category is the single most informative
# cell in this table -- "the pair and its numbers survived, the authors' reason did not" -- so
# losing it from the display was worse than a cosmetic bug. The unexpected-value check is what
# surfaced it; it stays.
RECOVERY = ["recovered", "recovered_reasoning_only", "recovered_comparison_only",
            "mis_stated", "missed"]
APPROP = ["yes_appropriate", "borderline", "no_real_loss"]


def main():
    design = json.load(open(os.path.join(OUT, "w4_recall_design.json")))
    xy = (design.get("xy_assignment_DO_NOT_SHIP") or design.get("paper_xy_DO_NOT_SHIP")
          or design.get("xy_DO_NOT_SHIP") or {})
    if not xy:
        print("FATAL: no X/Y assignment map in w4_recall_design.json; keys:",
              list(design.keys()))
        return 1

    rows, files = [], sorted(glob.glob(os.path.join(OUT, "w4_recall_out", "phase2", "*.json")))
    for f in files:
        d = json.load(open(f))
        for pa in (d["papers"] if isinstance(d, dict) else d):
            pid = pa.get("paper")
            m = xy.get(pid)
            if not m:
                print(f"  WARNING: no X/Y map for {pid}; its items are skipped")
                continue
            for it in pa.get("per_item") or []:
                for slot in ("X", "Y"):
                    blk = it.get(slot) or {}
                    if not blk.get("recovery"):
                        continue
                    rows.append({
                        "paper": pid, "item": it.get("item_id"),
                        "engine": m[slot],
                        "recovery": str(blk["recovery"]).strip().lower(),
                        "appropriate": (str(blk.get("omission_appropriate")).strip().lower()
                                        if blk.get("omission_appropriate") else None),
                    })
    print(f"files {len(files)}  judgements {len(rows)}  "
          f"papers {len({r['paper'] for r in rows})}")
    if not rows:
        return 1

    rep = {"n_judgements": len(rows), "n_papers": len({r["paper"] for r in rows}),
           "files": [os.path.basename(f) for f in files], "per_engine": {}}
    for eng in sorted({r["engine"] for r in rows}):
        er = [r for r in rows if r["engine"] == eng]
        rc = Counter(r["recovery"] for r in er)
        ap = Counter(r["appropriate"] for r in er if r["appropriate"])
        # "recall" counting an appropriate omission as NOT a failure
        adj_ok = sum(1 for r in er if r["recovery"] == "recovered"
                     or r["appropriate"] == "yes_appropriate")
        rep["per_engine"][eng] = {
            "n": len(er),
            "recovery_counts": {k: rc.get(k, 0) for k in RECOVERY},
            "unexpected_recovery_values": {k: v for k, v in rc.items() if k not in RECOVERY},
            "appropriateness_counts": {k: ap.get(k, 0) for k in APPROP},
            "recovered_rate_clustered": cluster_bootstrap(
                er, lambda r: r["paper"], lambda r: 1 if r["recovery"] == "recovered" else 0),
            "recovered_or_appropriately_omitted_clustered": cluster_bootstrap(
                er, lambda r: r["paper"],
                lambda r: 1 if (r["recovery"] == "recovered"
                                or r["appropriate"] == "yes_appropriate") else 0),
            "adjusted_numerator": adj_ok,
            "partial_recovery_counts": {
                "recovered_comparison_only_PAIR_KEPT_REASON_LOST":
                    rc.get("recovered_comparison_only", 0),
                "recovered_reasoning_only_REASON_KEPT_PAIR_LOST":
                    rc.get("recovered_reasoning_only", 0)},
            "any_trace_recovered_clustered": cluster_bootstrap(
                er, lambda r: r["paper"],
                lambda r: 1 if r["recovery"].startswith("recovered") else 0),
        }
    # per-paper direction: who recovered more on each paper (the only interpretable ranking unit)
    direction = {}
    for p in sorted({r["paper"] for r in rows}):
        c = {e: sum(1 for r in rows if r["paper"] == p and r["engine"] == e
                    and r["recovery"] == "recovered") for e in rep["per_engine"]}
        best = sorted(c.items(), key=lambda kv: -kv[1])
        direction[p] = {"recovered": c,
                        "leader": (best[0][0] if len(best) > 1 and best[0][1] > best[1][1]
                                   else "tie")}
    rep["per_paper_direction"] = direction
    wins = Counter(v["leader"] for v in direction.values())
    rep["papers_led"] = dict(wins)
    # Exact two-sided sign test over papers with a decisive leader.
    import math
    es = sorted(rep["per_engine"])
    if len(es) == 2:
        a, b = wins.get(es[0], 0), wins.get(es[1], 0)
        n_dec, k = a + b, max(a, b)
        pv = None
        if n_dec:
            tail = sum(math.comb(n_dec, i) for i in range(k, n_dec + 1)) / 2 ** n_dec
            pv = min(1.0, 2 * tail)
        rep["sign_test_over_papers"] = {
            "leader": (es[0] if a > b else es[1] if b > a else None),
            "papers_led": {es[0]: a, es[1]: b}, "ties": wins.get("tie", 0),
            "n_decisive_papers": n_dec, "two_sided_p": (round(pv, 5) if pv is not None else None),
            "why_this_test": ("the publication is the independent unit; item-level counts inside "
                              "a paper are clustered and a single defect can account for most of "
                              "one engine's losses on it"),
            "what_no_comparator_could_see": ("each comparator saw 4 papers with X/Y randomised "
                                             "per paper, so a consistent direction is invisible "
                                             "at that scale; three of them reported the direction "
                                             "'flipping' and that is exactly what a consistent "
                                             "effect looks like through a 4-paper blinded window"),
        }
    rep["sign_test_note"] = (
        "Per-paper leadership is the only interpretable ranking unit, and with 20 papers it "
        "cannot separate the systems unless one leads on nearly all of them. Three of the five "
        "comparators independently reported that the direction reverses between papers and that "
        "per-paper variance swamps the between-system difference.")
    json.dump(rep, open(os.path.join(OUT, "w4_recall_results.json"), "w"), indent=1)

    print(f"\n{'engine':8} {'n':>5} {'full':>5} {'cmp_only':>9} {'rsn_only':>9} "
          f"{'missed':>7}   {'full rate [95%]':>22}   {'any-trace [95%]':>22}")
    for e, d in rep["per_engine"].items():
        r, a = d["recovered_rate_clustered"], d["any_trace_recovered_clustered"]
        c = d["recovery_counts"]
        print(f"{e:8} {d['n']:5} {c['recovered']:5} {c['recovered_comparison_only']:9} "
              f"{c['recovered_reasoning_only']:9} {c['missed']:7}   "
              f"{r['point']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]   "
              f"{a['point']:.3f} [{a['lo']:.3f},{a['hi']:.3f}]")
        if d["unexpected_recovery_values"]:
            print(f"         UNEXPECTED: {d['unexpected_recovery_values']}")
    print("\npapers led:", dict(wins))
    st = rep.get("sign_test_over_papers")
    if st:
        print(f"sign test over papers: leader={st['leader']} "
              f"{st['papers_led']} ties={st['ties']} two-sided p={st['two_sided_p']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
