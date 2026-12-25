#!/usr/bin/env python3
"""W6 follow-up 2: the measurement-agreement arithmetic, reconciled exactly.

TWO THINGS ARE DELIVERED HERE.

(1) THE ARITHMETIC. W3 reported "agreement is 99.4%" and "one genuine value disagreement".
    99.4% of 925 is ~919.5, which does not sit with a single disagreement. The reconciliation
    is that 925 was never the denominator of the 99.4%: 925 = 5,763 shared pairs minus the
    4,838 whose (endpoint, units) labels do not match, and it still contains 274 pairs where
    one engine recorded no quantitative outcome at all. The 99.4% is 647/651. Every category
    is enumerated below with its exact count, and every rate carries the denominator it was
    computed on.

(2) THE COMPARABILITY CONSTRAINT, which is the more important half.
    The user's tightened rule: endpoint normalisation must preserve assay identity, target,
    experimental conditions, units and censoring -- IDENTICAL NUMERICAL TUPLES ALONE CANNOT
    ESTABLISH COMPARABLE MEASUREMENTS.
    W3's 98.8% identical-(value_before, value_after) figure is evidence that the two engines
    READ THE SAME CELLS. It is NOT evidence that the measurements are comparable, and it
    actively invites that inference. This step measures, on the very pairs that carry an
    identical tuple, how often the surrounding measurement context nevertheless differs:
    units, censoring state, endpoint text, and the cited source cell. It also records what the
    record format cannot supply at all -- neither cohort's outcome schema carries an assay
    identifier, a target, or experimental conditions, so comparability cannot be established
    from these records by any amount of numeric matching.

Screens are negative-controlled or externally validated:
  * the censoring regex is validated against the GPT ingest's own censored_before /
    censored_after / censored_any columns, which were derived independently at ingest time;
  * the "same source cell" test is reported beside the rate at which randomly paired shared
    pairs from the same paper cite the same cell, so a test that cannot fail is visible as one.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from common import OUT, shared300_roster  # noqa: E402
from run_analyses_ab import index_identity, values_agree  # noqa: E402

CMD = ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
       "run_measurement_reconciliation.py")

# Censoring / qualifier markers on a raw measured value, applied IDENTICALLY to both engines.
CENSOR_RE = re.compile(r"(?:^|\s)(>=?|<=?|≥|≤|~|≈|ca\.|>|<)\s*\d")


def censor_marker(v):
    if v is None:
        return None
    s = unicodedata.normalize("NFKC", str(v)).strip()
    m = CENSOR_RE.search(" " + s)
    if not m:
        return None
    g = m.group(1)
    return {">=": ">=", "≥": ">=", "<=": "<=", "≤": "<=", "≈": "~", "ca.": "~"}.get(g, g)


def ep(o):
    return str(o["endpoint"] or "").strip().casefold()


def un(o):
    return str(o["units"] or "").strip().casefold()


def cell(o):
    return (str(o.get("table_id") or "").strip().casefold(),
            str(o.get("column") or "").strip().casefold())


def tuples(rows):
    return {(round(o["vb"], 6), round(o["va"], 6))
            for r in rows for o in r["outcomes"]
            if o["vb"] is not None and o["va"] is not None}


def quant_outcomes(rows):
    return [o for r in rows for o in r["outcomes"]
            if o["vb"] is not None and o["va"] is not None]


def main():
    roster = shared300_roster()
    papers = set(roster)
    g_rows = extract.gpt_pairs(papers)
    c_rows = extract.claude_pairs(papers)
    gi, ci = index_identity(g_rows), index_identity(c_rows)
    both = set(gi) & set(ci)
    N = len(both)

    # ------------------------------------------------------------------
    # (1) the arithmetic, recomputed from scratch
    # ------------------------------------------------------------------
    verdicts = Counter(values_agree(gi[k], ci[k]) for k in both)
    comparable_keys = {k for k in both if values_agree(gi[k], ci[k]) in (
        "all_shared_endpoints_agree", "partial_agreement", "shared_endpoint_values_disagree")}
    n_comparable = len(comparable_keys)
    n_agree = verdicts["all_shared_endpoints_agree"]
    n_partial = verdicts["partial_agreement"]
    n_disagree = verdicts["shared_endpoint_values_disagree"]
    n_mismatch = verdicts["endpoint_or_unit_label_mismatch"]
    n_onesided = verdicts["no_quantitative_outcome_one_side"]

    arithmetic = {
        "question": ("Reconcile '99.4% agreement' with 'one genuine disagreement among 925 "
                     "comparable pairs'."),
        "answer": ("925 was never the denominator of the 99.4%. The 99.4% is "
                   f"{n_agree}/{n_comparable} = {round(n_agree / n_comparable, 5)}. 925 is "
                   f"{N} shared pairs minus the {n_mismatch} endpoint/unit label mismatches, "
                   f"and it still contains {n_onesided} pairs where one engine recorded no "
                   "quantitative outcome at all -- those are not comparable and were never in "
                   "the agreement denominator."),
        "exact_numerator": n_agree,
        "exact_denominator": n_comparable,
        "exact_rate": round(n_agree / n_comparable, 5),
        "where_925_comes_from": {
            "shared_pairs": N,
            "minus_endpoint_or_unit_label_mismatch": n_mismatch,
            "equals": N - n_mismatch,
            "of_which_no_quantitative_outcome_one_side": n_onesided,
            "of_which_comparable": n_comparable,
            "check": n_onesided + n_comparable == N - n_mismatch,
        },
        "every_category": {
            "endpoint_or_unit_label_mismatch": n_mismatch,
            "no_quantitative_outcome_one_side": n_onesided,
            "all_shared_endpoints_agree": n_agree,
            "partial_agreement": n_partial,
            "shared_endpoint_values_disagree": n_disagree,
            "total": sum(verdicts.values()),
        },
        "discrepancy_categories_only": {
            "shared_endpoint_values_disagree": {
                "n": n_disagree, "denominator": n_comparable,
                "rate": round(n_disagree / n_comparable, 5),
                "meaning": "both engines matched an (endpoint, units) label and the numbers "
                           "differ by more than 5% relative"},
            "partial_agreement": {
                "n": n_partial, "denominator": n_comparable,
                "rate": round(n_partial / n_comparable, 5),
                "meaning": "more than one endpoint matched; some agreed and some did not. These "
                           "are NOT clean agreements and are excluded from the numerator."},
        },
        "tolerance": "relative 5% on both value_before and value_after (run_analyses_ab.values_agree)",
    }

    # the individual disagreement and the partials, so the claim is inspectable
    detail = []
    for k in comparable_keys:
        v = values_agree(gi[k], ci[k])
        if v == "all_shared_endpoints_agree":
            continue
        # FIRST-wins, exactly as run_analyses_ab.values_agree does (it uses setdefault). A
        # dict comprehension would be LAST-wins and would display values the verdict was not
        # computed from -- which is how a "partial" can look like a clean agreement on screen.
        A, B = {}, {}
        for o in quant_outcomes(gi[k]):
            A.setdefault((ep(o), un(o)), (o["vb_raw"], o["va_raw"], o["vb"], o["va"]))
        for o in quant_outcomes(ci[k]):
            B.setdefault((ep(o), un(o)), (o["vb_raw"], o["va_raw"], o["vb"], o["va"]))
        detail.append({"verdict": v, "paper_id": k[0],
                       "shared_endpoint_units": sorted(str(x) for x in (set(A) & set(B))),
                       "gpt": {str(kk): {"raw": [str(vv[0]), str(vv[1])],
                                         "parsed": [vv[2], vv[3]]}
                               for kk, vv in A.items() if kk in set(A) & set(B)},
                       "claude": {str(kk): {"raw": [str(vv[0]), str(vv[1])],
                                            "parsed": [vv[2], vv[3]]}
                                  for kk, vv in B.items() if kk in set(A) & set(B)},
                       "n_gpt_rows_for_this_identity": len(gi[k]),
                       "n_claude_rows_for_this_identity": len(ci[k])})
    arithmetic["the_non_agreeing_comparable_pairs_in_full"] = detail
    arithmetic["what_the_four_non_agreements_actually_are"] = (
        "All four are inspectable above and all four are metadata failures, not transcription "
        "failures. doc_36669 (the one 'genuine' disagreement): GPT records 0.2 -> 0.6, Claude "
        "'0.4 +/- 0.1' -> 0.2 for the same endpoint -- the direction is REVERSED, and Claude's "
        "value_before carries a dispersion the parser strips. The three doc_38175 'partials' "
        "are one failure repeated: on the DPP-8 endpoint GPT records '>100000' (censored; it "
        "parses to 100000) and Claude records a point value (8000 / 5000 / 30000). The DPP-4 "
        "endpoint agrees exactly in all three. So the comparable set contains ONE direction "
        "reversal and THREE censored-versus-point mismatches -- 4 of 651 (0.61%), every one of "
        "them in exactly the metadata the tightened constraint names (censoring, dispersion). "
        "Quoting 'one genuine disagreement' understates it: the honest figure is 647 clean "
        "agreements out of 651 comparable pairs, with 4 non-agreements of two distinct kinds.")

    # ------------------------------------------------------------------
    # decomposition of the 4,838 label mismatches -- what exactly fails to match?
    # ------------------------------------------------------------------
    decomp = Counter()
    for k in both:
        if values_agree(gi[k], ci[k]) != "endpoint_or_unit_label_mismatch":
            continue
        ga, ca = quant_outcomes(gi[k]), quant_outcomes(ci[k])
        eg, ec = {ep(o) for o in ga}, {ep(o) for o in ca}
        ug, uc = {un(o) for o in ga}, {un(o) for o in ca}
        e_ok, u_ok = bool(eg & ec), bool((ug & uc) - {""})
        decomp["endpoint_text_matches_units_differ" if (e_ok and not u_ok) else
               "units_match_endpoint_text_differs" if (u_ok and not e_ok) else
               "neither_endpoint_text_nor_units_match" if not (e_ok or u_ok) else
               "both_match_individually_but_no_single_pairing_does"] += 1

    # ------------------------------------------------------------------
    # (2) comparability of the pairs carrying an identical value tuple
    # ------------------------------------------------------------------
    tuple_keys = {k for k in both if tuples(gi[k]) & tuples(ci[k])}
    ctx = Counter()
    unit_pairs = Counter()
    censor_pairs = Counter()
    examples = {"unit_differs": [], "censoring_differs": [], "endpoint_differs": []}
    rng = random.Random(20261224)
    for k in sorted(tuple_keys):
        ga, ca = quant_outcomes(gi[k]), quant_outcomes(ci[k])
        shared_t = tuples(gi[k]) & tuples(ci[k])
        # restrict to the outcomes that actually carry a shared tuple
        gm = [o for o in ga if (round(o["vb"], 6), round(o["va"], 6)) in shared_t]
        cm = [o for o in ca if (round(o["vb"], 6), round(o["va"], 6)) in shared_t]
        ug, uc = {un(o) for o in gm}, {un(o) for o in cm}
        eg, ec = {ep(o) for o in gm}, {ep(o) for o in cm}
        cg = {censor_marker(o["vb_raw"]) for o in gm} | {censor_marker(o["va_raw"]) for o in gm}
        cc = {censor_marker(o["vb_raw"]) for o in cm} | {censor_marker(o["va_raw"]) for o in cm}
        cellg, cellc = {cell(o) for o in gm}, {cell(o) for o in cm}

        u_ok = bool((ug & uc) - {""})
        e_ok = bool((eg & ec) - {""})
        cen_ok = (cg - {None}) == (cc - {None})
        cell_ok = bool((cellg & cellc) - {("", "")})
        ctx["units_in_common"] += int(u_ok)
        ctx["units_NOT_in_common"] += int(not u_ok)
        ctx["endpoint_text_in_common"] += int(e_ok)
        ctx["endpoint_text_NOT_in_common"] += int(not e_ok)
        ctx["same_censoring_state"] += int(cen_ok)
        ctx["censoring_state_DIFFERS"] += int(not cen_ok)
        ctx["cites_the_same_source_cell"] += int(cell_ok)
        ctx["does_not_cite_the_same_source_cell"] += int(not cell_ok)
        ctx["fully_comparable_context_units_endpoint_censoring"] += int(u_ok and e_ok and cen_ok)
        if not u_ok:
            unit_pairs[(",".join(sorted(ug)), ",".join(sorted(uc)))] += 1
            if len(examples["unit_differs"]) < 15:
                examples["unit_differs"].append({
                    "paper_id": k[0], "shared_value_tuples": sorted(str(t) for t in shared_t)[:3],
                    "gpt_units": sorted(ug), "claude_units": sorted(uc),
                    "gpt_endpoints": sorted(eg)[:3], "claude_endpoints": sorted(ec)[:3]})
        if not cen_ok:
            censor_pairs[(",".join(sorted(str(x) for x in cg - {None})) or "none",
                          ",".join(sorted(str(x) for x in cc - {None})) or "none")] += 1
            if len(examples["censoring_differs"]) < 15:
                examples["censoring_differs"].append({
                    "paper_id": k[0],
                    "gpt_raw": sorted({f"{o['vb_raw']} -> {o['va_raw']}" for o in gm})[:3],
                    "claude_raw": sorted({f"{o['vb_raw']} -> {o['va_raw']}" for o in cm})[:3],
                    "gpt_endpoints": sorted(eg)[:3], "claude_endpoints": sorted(ec)[:3]})
        if not e_ok and len(examples["endpoint_differs"]) < 15:
            examples["endpoint_differs"].append({
                "paper_id": k[0], "gpt_endpoints": sorted(eg)[:4],
                "claude_endpoints": sorted(ec)[:4], "gpt_units": sorted(ug),
                "claude_units": sorted(uc)})

    # negative control for the "same source cell" test: pair each GPT identity with a RANDOM
    # Claude identity from the SAME paper. If the cell test fires as often there, it is
    # measuring how few tables a paper has, not that the engines read the same cell.
    by_paper_c = defaultdict(list)
    for k in both:
        by_paper_c[k[0]].append(k)
    ctrl = Counter()
    for k in sorted(tuple_keys):
        cands = [x for x in by_paper_c[k[0]] if x != k]
        if not cands:
            continue
        other = cands[rng.randrange(len(cands))]
        cellg = {cell(o) for o in quant_outcomes(gi[k])}
        cellc = {cell(o) for o in quant_outcomes(ci[other])}
        ctrl["same_cell" if ((cellg & cellc) - {("", "")}) else "different_cell"] += 1

    # validation of the censoring regex against the GPT ingest's own columns
    import pandas as pd
    ou = pd.read_parquet(os.path.join(extract.GPT_TABLES, "outcomes.parquet"))
    ou = ou[ou.paper_id.isin(papers)]
    truthy = {"1", "true", "yes", "True"}
    val = Counter()
    for r in ou.itertuples():
        mine = bool(censor_marker(r.value_before) or censor_marker(r.value_after))
        theirs = str(r.censored_any).strip() in truthy
        val[f"regex={int(mine)}_ingest={int(theirs)}"] += 1
    agree = val["regex=1_ingest=1"] + val["regex=0_ingest=0"]
    tot = sum(val.values())

    comparability = {
        "THE_HEADLINE": (
            "The 98.8% identical-value-tuple figure is evidence the two engines READ THE SAME "
            "CELLS. It is NOT evidence that the measurements are comparable, and it must never "
            "be quoted as if it were. On the very pairs that carry an identical tuple, "
            f"{ctx['units_NOT_in_common']} of {len(tuple_keys)} have no unit string in common, "
            f"{ctx['censoring_state_DIFFERS']} differ in censoring state, and "
            f"{ctx['endpoint_text_NOT_in_common']} name no endpoint in common. Only "
            f"{ctx['fully_comparable_context_units_endpoint_censoring']} of {len(tuple_keys)} "
            f"({round(100 * ctx['fully_comparable_context_units_endpoint_censoring'] / len(tuple_keys), 1)}%) "
            "carry an identical tuple AND a matching unit AND a matching endpoint AND the same "
            "censoring state."),
        "WHAT_THE_RECORD_CANNOT_SUPPLY_AT_ALL": (
            "Neither cohort's outcome schema carries an assay identifier, a target, or "
            "experimental conditions. GPT outcomes.parquet columns are endpoint, value_before, "
            "value_after, units, dispersion, direction, objective_met(+basis), source, "
            "table_id, column, figure_id/ref, fold_change, suspect flags, note, kind, and the "
            "ingest-derived numeric/censoring columns. Claude submission outcomes carry "
            "endpoint, value_before, value_after, units, observed/desired_direction, "
            "objective_met(+basis), source, table_id, column, note, suspect flags, fold_change. "
            "ASSAY IDENTITY, TARGET AND CONDITIONS ARE ABSENT FROM BOTH. No amount of numeric "
            "matching can establish them: they would have to come from the paper, not from the "
            "extraction. Endpoint normalisation that preserves assay identity, target and "
            "conditions therefore CANNOT be built on these fields alone."),
        "n_shared_pairs_with_an_identical_value_tuple": len(tuple_keys),
        "denominator_for_the_988_percent": {
            "numerator": len(tuple_keys),
            "denominator": N - verdicts["no_quantitative_outcome_one_side"],
            "rate": round(len(tuple_keys) / (N - verdicts["no_quantitative_outcome_one_side"]), 4),
            "note": ("W3's 98.8% excludes the pairs where one engine had no quantitative "
                     "outcome; over all 5,763 shared pairs the rate is "
                     f"{round(len(tuple_keys) / N, 4)}."),
        },
        "context_on_those_pairs": dict(ctx),
        "most_common_unit_disagreements": [
            {"gpt_units": a, "claude_units": b, "n": n}
            for (a, b), n in unit_pairs.most_common(20)],
        "censoring_state_disagreements": [
            {"gpt_markers": a, "claude_markers": b, "n": n}
            for (a, b), n in censor_pairs.most_common(20)],
        "same_source_cell_test": {
            "fires_on_true_matches": ctx["cites_the_same_source_cell"],
            "of": len(tuple_keys),
            "rate": round(ctx["cites_the_same_source_cell"] / len(tuple_keys), 4),
            "NEGATIVE_CONTROL_random_other_pair_same_paper": dict(ctrl),
            "control_rate": round(ctrl["same_cell"] / max(1, sum(ctrl.values())), 4),
            "reading": ("a cell test that fired equally on a random other pair from the same "
                        "paper would be measuring how few tables a paper has, not agreement"),
        },
        "censoring_regex_validation": {
            "what": ("the identical regex run on GPT outcomes, checked against the GPT ingest's "
                     "OWN independently derived censored_any column"),
            "n_outcomes": tot,
            "confusion": dict(val),
            "agreement": round(agree / tot, 4),
        },
        "examples": examples,
    }

    out = {
        "date": "2026-12-24",
        "workstream": "W6 follow-up 2: measurement agreement reconciliation",
        "read_only": "no submission, corpus table or label was modified",
        "population": {"shared_directed_structural_pairs": N, "papers": 300},
        "arithmetic_reconciliation": arithmetic,
        "endpoint_label_mismatch_decomposition": {
            "n": n_mismatch, "categories": dict(decomp.most_common()),
            "why_it_matters": ("d5k-ingest's endpoint normalisation has to handle each of these "
                               "differently: a units-only mismatch is a unit conversion, an "
                               "endpoint-text-only mismatch is a synonym map, and a both-differ "
                               "mismatch may not be the same measurement at all.")},
        "comparability_constraint": comparability,
        "command": CMD,
    }
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_measurement_reconciliation.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)

    cp = os.path.join(OUT, "shared300_measurement_reconciliation.csv")
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "category", "n", "denominator", "rate", "note"])
        for k, v in arithmetic["every_category"].items():
            if k == "total":
                continue
            w.writerow(["B3_verdict", k, v, N, round(v / N, 5), "denominator = shared pairs"])
        w.writerow(["agreement", "all_shared_endpoints_agree", n_agree, n_comparable,
                    round(n_agree / n_comparable, 5), "THE 99.4%: numerator/denominator"])
        w.writerow(["agreement", "shared_endpoint_values_disagree", n_disagree, n_comparable,
                    round(n_disagree / n_comparable, 5), "the one genuine disagreement"])
        w.writerow(["agreement", "partial_agreement", n_partial, n_comparable,
                    round(n_partial / n_comparable, 5), "not clean agreements"])
        for k, v in decomp.items():
            w.writerow(["endpoint_mismatch_decomposition", k, v, n_mismatch,
                        round(v / n_mismatch, 5), "within the 4,838 label mismatches"])
        for k, v in ctx.items():
            w.writerow(["identical_value_tuple_context", k, v, len(tuple_keys),
                        round(v / len(tuple_keys), 5),
                        "identical numeric tuple does NOT imply comparable measurement"])
    print(json.dumps(arithmetic, indent=1)[:4000])
    print("\n=== endpoint mismatch decomposition ===", json.dumps(dict(decomp), indent=1))
    print("\n=== comparability ===")
    print(comparability["THE_HEADLINE"])
    print(json.dumps({k: comparability[k] for k in (
        "n_shared_pairs_with_an_identical_value_tuple", "denominator_for_the_988_percent",
        "context_on_those_pairs", "most_common_unit_disagreements",
        "censoring_state_disagreements", "same_source_cell_test",
        "censoring_regex_validation")}, indent=1))
    print("wrote", p, "and", cp)


if __name__ == "__main__":
    main()
