#!/usr/bin/env python3
"""W4 S2d: semantic agreement and applicability on shared hypothesis-bearing pairs.

Unblinds the X/Y assignment ONLY at aggregation, from the DO_NOT_SHIP map, so per-engine support
and applicability can be reported separately. Readers never see it.

Three judgements are kept apart throughout, because collapsing them is the specific error this
stratum exists to avoid:
  (a) between the two readings  -- the six-way taxonomy
  (b) source support, per engine
  (c) applicability, per engine
Two readings can be EQUIVALENT to each other and both unsupported by the publication.

Rates are clustered on the publication and reported on two estimands (per combination, per pair).
Reader agreement is reported with po, pe and modal share beside kappa, because kappa collapses
under skew and a bare kappa near zero on a 95%-one-category axis means nothing.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
BUILD = "w4-supplement-2026-12-25-sixway"
TAXONOMY = ["EQUIVALENT", "COMPATIBLE", "COMPLEMENTARY", "CONTRADICTORY", "MISATTRIBUTED",
            "UNCLEAR"]
SUPPORT = ["supported", "overstated", "retrospective_only", "unsupported", "unverifiable"]
APPLIC = ["explicit_pair_specific", "applicable_series_level", "unsupported_inference",
          "retrospective_explanation", "insufficient_evidence"]

from cluster_stats import taxonomy_table, cluster_bootstrap, wilson  # noqa: E402


def kappa(pairs):
    """Cohen's kappa with po, pe and modal share -- never kappa alone."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    modal = max(Counter([a for a, _ in pairs] + [b for _, b in pairs]).values()) / (2 * n)
    k = (po - pe) / (1 - pe) if pe < 1 else None
    return {"n": n, "po": round(po, 4), "pe": round(pe, 4),
            "kappa": (round(k, 4) if k is not None else None),
            "modal_category_share": round(modal, 4),
            "kappa_caveat": ("kappa is uninformative when one category dominates; read po and "
                             "the modal share with it" if modal > 0.8 else None)}


def norm(v):
    return v.strip().upper() if isinstance(v, str) else None


def main():
    blind = json.load(open(os.path.join(OUT, "w4_blinding_report.json")))
    xy = blind["supplement"]["paired_case_xy_assignment_DO_NOT_SHIP"]
    sup = {c["case_id"]: c for c in json.load(
        open(os.path.join(OUT, "w4_sample_supplement.json")))["cases"]}

    readings = defaultdict(dict)   # case_id -> packet -> verdict
    loaded, rejected = [], []
    for pk in sorted(os.listdir(os.path.join(OUT, "w4_packets"))):
        vp = os.path.join(OUT, "w4_readings", pk, "verdicts.json")
        cp = os.path.join(OUT, "w4_packets", pk, "cases.json")
        if not (os.path.exists(vp) and os.path.exists(cp)):
            continue
        pack = json.load(open(cp))
        if pack.get("packet_build_id") != BUILD:
            continue
        try:
            v = json.load(open(vp))
        except Exception as e:
            rejected.append((pk, f"unparseable: {e}")); continue
        if v.get("packet_build_id") != BUILD:
            rejected.append((pk, f"build id {v.get('packet_build_id')!r} != {BUILD!r}")); continue
        valid = {c["case_id"] for c in pack["cases"]}
        rows = v.get("cases") or v.get("verdicts") or []
        unknown = [r for r in rows if r.get("case_id") not in valid]
        if rows and len(unknown) / len(rows) > 0.2:
            rejected.append((pk, f"{len(unknown)}/{len(rows)} case_ids not in this packet"))
            continue
        for r in rows:
            if r.get("case_id") in valid:
                readings[r["case_id"]][pk] = r
        loaded.append(pk)

    s2d = [cid for cid in readings
           if sup.get(cid, {}).get("sub_stratum") == "paired_hypothesis_semantic_v2"]
    print(f"packets loaded {len(loaded)}  rejected {len(rejected)}  "
          f"S2d cases with >=1 reading {len(s2d)}")
    for pk, why in rejected:
        print(f"  REJECTED {pk}: {why}")
    both = [c for c in s2d if len(readings[c]) == 2]
    print(f"S2d cases with BOTH readers: {len(both)}")
    if not both:
        print("no doubly-read S2d cases yet -- nothing to aggregate")
        return 0

    # ---- reader agreement on the three paired questions ----
    agree = {}
    for q in ("hypothesis_comparison", "objective_comparison", "strategy_comparison"):
        prs = []
        for c in both:
            a, b = [readings[c][p].get(q) for p in sorted(readings[c])]
            if norm(a) and norm(b):
                prs.append((norm(a), norm(b)))
        agree[q] = kappa(prs)

    # ---- adjudicated verdict: concordant cases only; discordant listed for adjudication ----
    conc, disc = [], []
    for c in both:
        a, b = [norm(readings[c][p].get("hypothesis_comparison")) for p in sorted(readings[c])]
        (conc if a == b and a else disc).append(c)
    print(f"hypothesis_comparison: {len(conc)} concordant, {len(disc)} needing adjudication")

    def mk(cid, verdict):
        f = sup[cid]["focus"]
        return {"case_id": cid, "paper": sup[cid]["paper_id"], "verdict": verdict,
                "mult": f["combination_pair_multiplicity"]}
    cases = [mk(c, norm(readings[c][sorted(readings[c])[0]].get("hypothesis_comparison")))
             for c in conc]
    tab = taxonomy_table(cases, lambda c: c["verdict"], lambda c: c["paper"],
                         lambda c: c["mult"], TAXONOMY, 379) if cases else None

    # ---- per-engine support and applicability, unblinded here and only here ----
    per_engine = {}
    for eng in ("gpt", "claude"):
        sup_c, app_c = Counter(), Counter()
        for c in both:
            m = xy.get(c) or {}
            slot = "X" if m.get("X") == eng else ("Y" if m.get("Y") == eng else None)
            if not slot:
                continue
            for p in readings[c]:
                blk = readings[c][p].get(slot) or {}
                if blk.get("support_verdict"):
                    sup_c[str(blk["support_verdict"]).strip().lower()] += 1
                if blk.get("applicability"):
                    app_c[str(blk["applicability"]).strip().lower()] += 1
        per_engine[eng] = {
            "support_verdict_counts": dict(sup_c), "n_support_judgements": sum(sup_c.values()),
            "applicability_counts": dict(app_c), "n_applicability_judgements": sum(app_c.values()),
            "supported_rate_wilson": wilson(sup_c.get("supported", 0), sum(sup_c.values())),
            "pair_specific_rate_wilson": wilson(app_c.get("explicit_pair_specific", 0),
                                                sum(app_c.values())),
            "NOTE": ("counts are reader-judgements, two per case, NOT independent cases; the "
                     "Wilson interval here is indicative and ignores both the pairing and the "
                     "clustering"),
        }

    # ---- coverage of the secondary comparisons ----
    cov = {}
    for q, key in (("objective_comparison", "objective_comparable"),
                   ("strategy_comparison", "strategy_comparable")):
        frame = sum(1 for c in both if sup[c]["focus"].get(key))
        got = sum(1 for c in both
                  if norm(readings[c][sorted(readings[c])[0]].get(q)) not in (None, "NOT_COMPARABLE"))
        cov[q] = {"comparable_by_frame": frame, "answered_by_readers": got,
                  "of_n_cases": len(both),
                  "verdict": ("too few cases to support any rate" if frame < 10 else "reportable")}

    rep = {"build": BUILD, "packets_loaded": loaded, "packets_rejected": rejected,
           "n_s2d_doubly_read": len(both), "n_concordant": len(conc),
           "n_needing_adjudication": len(disc), "cases_needing_adjudication": sorted(disc),
           "reader_agreement": agree, "taxonomy_concordant_only": tab,
           "per_engine": per_engine, "secondary_comparison_coverage": cov}
    json.dump(rep, open(os.path.join(OUT, "w4_s2d_results.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("reader_agreement", "secondary_comparison_coverage")},
                     indent=1))
    if tab:
        print("\ncategory            n   per-combination [95%]      per-pair [95%]")
        for cat in TAXONOMY:
            d = tab["categories"][cat]
            pc, pp = d["per_combination_clustered"], d["per_pair_weighted_clustered"]
            print(f"{cat:18} {d['count']:3}   {pc['point']:.3f} "
                  f"[{pc['lo']:.3f},{pc['hi']:.3f}]   {pp['point']:.3f} "
                  f"[{pp['lo']:.3f},{pp['hi']:.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
