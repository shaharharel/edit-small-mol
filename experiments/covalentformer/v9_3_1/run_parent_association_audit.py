#!/usr/bin/env python3
"""Arm P: parent-association corroboration, BOTH cohorts (directive item 4).

The directive is explicit: "Arithmetic alone cannot establish parent correctness."
This arm therefore issues NO VERDICTS on any parent. It collects the four admissible
independent signals and reports corroboration and contradiction counts, so a human can
adjudicate the small set where the signals actually conflict.

  S1 REPEATED MEASUREMENTS within one paper and one assay.
     If label `12` is recorded with IC50 = 5 nM in one pair and 50 nM in another pair
     of the SAME paper and SAME endpoint+units, then at least one of those two pairs
     has attached the wrong value to that label, which is the observable shadow of a
     wrong parent association. Values are compared in nanomolar where the units permit;
     the tolerance is 3x, the band already used by the ChEMBL cross-validation, so the
     two arms are commensurable.

  S2 ORIGINAL EVIDENCE REFERENCE.
     Does the pair's own quoted evidence -- change_quote, comparison_quote,
     intent_pair_link_quote -- name the parent label? A pair whose parent appears in no
     quoted evidence rests on the annotator's reading alone.

  S3 DUPLICATE READINGS.
     56 Claude papers were read twice and the GPT corpus carries 149 duplicates. For a
     product label read by both, do the two readings name the SAME parent?

  S4 INDEPENDENTLY MATCHED ChEMBL ASSAYS.
     Reported from the existing cross-validation artifact at corpus level. A per-pair
     ChEMBL join is NOT performed here; see limitations.

Read-only. Nothing is modified. No parent is corrected.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from covalentformer_eval.audit.values import parse_measurement, to_nanomolar  # noqa: E402
from run_author_stated_audit import label_pattern  # noqa: E402

CLAUDE_ROOT = os.path.join(REPO, "data", "v93_claude_cohort", "workspaces")
TOLERANCE = 3.0


def norm_endpoint(e, u):
    if not e:
        return None
    e = re.sub(r"\s+", " ", str(e)).strip().casefold()
    u = re.sub(r"\s+", " ", str(u or "")).strip().casefold()
    return f"{e}|{u}"


def comparable_value(raw, units):
    """A float comparable across rows, or None with a reason."""
    m = parse_measurement(raw)
    if m.value is None:
        return None, f"unparseable:{m.reason}"
    if m.censor:
        return None, f"censored:{m.censor}"
    nm = to_nanomolar(m.value, units)
    if nm is not None:
        return nm, "nanomolar"
    return m.value, "raw_units_assumed_identical"


def collect(cohort_rows):
    """paper -> endpoint_key -> label -> list of (value, basis, pair_key, which_side)"""
    idx = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in cohort_rows:
        ek = norm_endpoint(r["endpoint"], r["units"])
        if not ek:
            continue
        for side, lab, raw in (("before", r["before_label"], r["value_before"]),
                               ("after", r["after_label"], r["value_after"])):
            if not lab or raw is None:
                continue
            v, basis = comparable_value(raw, r["units"])
            if v is None or v <= 0:
                continue
            idx[r["paper_id"]][ek][str(lab).strip().casefold()].append(
                (v, basis, r["pair_key"], side))
    return idx


def s1(cohort_rows):
    idx = collect(cohort_rows)
    checked = consistent = inconsistent = 0
    singletons = 0
    bad = []
    for doc, eks in idx.items():
        for ek, labs in eks.items():
            for lab, obs in labs.items():
                if len(obs) < 2:
                    singletons += 1
                    continue
                checked += 1
                vals = [o[0] for o in obs]
                lo, hi = min(vals), max(vals)
                if hi / lo > TOLERANCE:
                    inconsistent += 1
                    bad.append({
                        "paper_id": doc, "endpoint_key": ek, "label": lab,
                        "n_observations": len(obs), "min": lo, "max": hi,
                        "ratio": hi / lo,
                        "ratio_is_decade": round(hi / lo) in (10, 100, 1000),
                        "observations": [
                            {"value": o[0], "basis": o[1], "pair_key": o[2], "side": o[3]}
                            for o in obs[:8]
                        ],
                    })
                else:
                    consistent += 1
    return {
        "label_endpoint_groups_with_2plus_observations": checked,
        "groups_with_a_single_observation_not_testable": singletons,
        "consistent_within_3x": consistent,
        "inconsistent_beyond_3x": inconsistent,
        "contradiction_rate_of_testable": inconsistent / checked if checked else None,
        "affected_papers": len({b["paper_id"] for b in bad}),
        "affected_pairs": len({(b["paper_id"], o["pair_key"])
                               for b in bad for o in b["observations"]}),
        "decade_shaped_ratios": sum(1 for b in bad if b["ratio_is_decade"]),
    }, bad


def s2_claude():
    """Does quoted evidence name the parent label? Claude submissions."""
    c = Counter()
    unnamed = []
    subs = [p for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/answers/*.json")
            if not p.endswith(".meta.json")]
    for path in sorted(subs):
        doc = os.path.basename(path)[:-5]
        ws = path.split(os.sep)[-3]
        try:
            j = json.load(open(path))
        except Exception:
            continue
        for ep in j.get("episodes") or []:
            for pi, p in enumerate(ep.get("pair_changes") or []):
                bl = p.get("before")
                pat, kind = label_pattern(bl)
                if pat is None:
                    c["no_parent_label"] += 1
                    continue
                ev = " \n ".join(
                    str(p.get(k) or "") for k in
                    ("change_quote", "comparison_quote", "intent_pair_link_quote")
                )
                if not ev.strip():
                    c["no_quoted_evidence_at_all"] += 1
                    unnamed.append({"paper_id": doc, "workspace": ws, "pair_index": pi,
                                    "before": bl, "after": p.get("after"),
                                    "reason": "no_quoted_evidence",
                                    "before_inferred": p.get("before_inferred"),
                                    "pair_evidence": p.get("pair_evidence")})
                elif pat.search(ev):
                    c["evidence_names_parent"] += 1
                else:
                    c["evidence_does_not_name_parent"] += 1
                    unnamed.append({"paper_id": doc, "workspace": ws, "pair_index": pi,
                                    "before": bl, "after": p.get("after"),
                                    "reason": "parent_absent_from_quoted_evidence",
                                    "before_inferred": p.get("before_inferred"),
                                    "pair_evidence": p.get("pair_evidence"),
                                    "evidence_head": ev[:200]})
    return c, unnamed


def s2_gpt():
    import pandas as pd
    t = os.path.join(REPO, "data", "v93_production_reference", "tables", "pairs.parquet")
    pairs = pd.read_parquet(t)
    c = Counter()
    unnamed = []
    for r in pairs.itertuples():
        pat, _ = label_pattern(r.before_label)
        if pat is None:
            c["no_parent_label"] += 1
            continue
        ev = " \n ".join(str(getattr(r, k, "") or "") for k in
                         ("change_quote", "comparison_quote", "intent_pair_link_quote"))
        if not ev.strip():
            c["no_quoted_evidence_at_all"] += 1
            unnamed.append({"paper_id": r.paper_id, "pair_uid": r.pair_uid,
                            "before": r.before_label, "after": r.after_label,
                            "reason": "no_quoted_evidence",
                            "before_inferred": str(getattr(r, "before_inferred", None)),
                            "pair_evidence": getattr(r, "pair_evidence", None)})
        elif pat.search(ev):
            c["evidence_names_parent"] += 1
        else:
            c["evidence_does_not_name_parent"] += 1
            unnamed.append({"paper_id": r.paper_id, "pair_uid": r.pair_uid,
                            "before": r.before_label, "after": r.after_label,
                            "reason": "parent_absent_from_quoted_evidence",
                            "before_inferred": str(getattr(r, "before_inferred", None)),
                            "pair_evidence": getattr(r, "pair_evidence", None),
                            "evidence_head": ev[:200]})
    return c, unnamed


def s3_claude():
    """Duplicate readings: same product label, same parent?"""
    dpath = os.path.join(REPO, "data", "v93_claude_cohort", "DUPLICATE_READINGS.json")
    if not os.path.exists(dpath):
        return {"status": "DUPLICATE_READINGS.json absent"}, []
    dups = json.load(open(dpath)).get("pairs") or {}
    agree = disagree = only_one = 0
    rows = []
    for doc, wss in dups.items():
        parents = []
        for ws in wss:
            p = os.path.join(CLAUDE_ROOT, ws, "answers", f"{doc}.json")
            if not os.path.exists(p):
                parents.append(None)
                continue
            try:
                j = json.load(open(p))
            except Exception:
                parents.append(None)
                continue
            m = {}
            for ep in j.get("episodes") or []:
                for pc in ep.get("pair_changes") or []:
                    a = str(pc.get("after") or "").strip().casefold()
                    b = str(pc.get("before") or "").strip().casefold()
                    if a:
                        m.setdefault(a, set()).add(b)
            parents.append(m)
        if len(parents) != 2 or any(p is None for p in parents):
            continue
        a, b = parents
        for prod in set(a) & set(b):
            if a[prod] & b[prod]:
                agree += 1
            else:
                disagree += 1
                rows.append({"paper_id": doc, "workspaces": wss, "product": prod,
                             "parents_reading_1": sorted(a[prod]),
                             "parents_reading_2": sorted(b[prod])})
        only_one += len(set(a) ^ set(b))
    n = agree + disagree
    return {
        "papers_double_read": len(dups),
        "products_read_by_both": n,
        "products_seen_by_only_one_reading": only_one,
        "same_parent": agree, "different_parent": disagree,
        "disagreement_rate_of_comparable": disagree / n if n else None,
    }, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "data", "v93_audit"))
    args = ap.parse_args()
    from run_author_stated_audit import load_claude2k, load_gpt3k

    gpt, cla = load_gpt3k(), load_claude2k()
    print(f"gpt {len(gpt)} claude {len(cla)}", flush=True)

    res, details = {}, {}
    for cohort, rows in (("v9.3-GPT-3K", gpt), ("v9.3-Claude-2K", cla)):
        st, bad = s1(rows)
        res[cohort] = {"S1_repeated_measurements": st}
        details[f"{cohort}:S1"] = bad

    cg, ug = s2_gpt()
    cc, uc = s2_claude()
    res["v9.3-GPT-3K"]["S2_evidence_names_parent"] = dict(cg.most_common())
    res["v9.3-Claude-2K"]["S2_evidence_names_parent"] = dict(cc.most_common())
    for key, counter in (("v9.3-GPT-3K", cg), ("v9.3-Claude-2K", cc)):
        named = counter["evidence_names_parent"]
        tot = sum(counter.values())
        res[key]["S2_evidence_names_parent"]["pairs_total"] = tot
        res[key]["S2_evidence_names_parent"]["named_rate"] = named / tot if tot else None
    details["v9.3-GPT-3K:S2"] = ug[:2000]
    details["v9.3-Claude-2K:S2"] = uc[:2000]

    s3, s3rows = s3_claude()
    res["v9.3-Claude-2K"]["S3_duplicate_readings"] = s3
    details["v9.3-Claude-2K:S3"] = s3rows
    res["v9.3-GPT-3K"]["S3_duplicate_readings"] = {
        "status": "NOT RUN -- the authoritative adapter selects ONE primary passing "
                  "reading per paper by design, so the duplicate readings are not "
                  "exposed as competing parent assignments in the frozen tables."
    }

    cv = os.path.join(REPO, "data", "v93_claude_cohort", "chembl_crossval_summary.json")
    s4 = json.load(open(cv)) if os.path.exists(cv) else {"status": "absent"}
    out = {
        "date": str(date.today()), "originals_modified": False,
        "arm": "P  parent-association corroboration (directive item 4)",
        "NO_VERDICTS_ISSUED": (
            "Arithmetic cannot establish parent correctness. Every number here is a "
            "corroboration or contradiction SIGNAL for human adjudication."
        ),
        "signals": res,
        "S4_chembl_corpus_level": s4,
        "limitations": [
            "S1 detects a value that disagrees with itself across pairs. That is the "
            "SHADOW of a wrong parent, not the parent itself: the same shadow is cast "
            "by a mis-transcribed value, a units slip, or two genuinely different "
            "assays sharing one endpoint string.",
            "S1 compares only values that parse and are uncensored, and only across "
            "identical endpoint+units strings. Papers reporting one endpoint under two "
            "spellings are not compared at all.",
            "S2 is a LABEL-IN-TEXT test. A quote that says 'the parent compound' "
            "without the numeral is scored as not naming the parent although it does "
            "name it in prose.",
            "S3 covers 56 Claude papers; it cannot be run on the GPT tables because the "
            "adapter deliberately exposes one primary reading per paper.",
            "S4 is corpus-level. A per-pair ChEMBL join keyed on parent identity was "
            "NOT performed; the prior ChEMBL run reported 99.91% unmatched from a mu "
            "codepoint and an endpoint-vs-standard_type confusion, and redoing that "
            "join correctly is its own piece of work.",
        ],
    }
    with open(os.path.join(args.out, "parent_association_signals.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    with open(os.path.join(args.out, "parent_association_details.json"), "w") as fh:
        json.dump({k: v[:800] if isinstance(v, list) else v
                   for k, v in details.items()}, fh, indent=2, default=str)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
