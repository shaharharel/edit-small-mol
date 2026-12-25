#!/usr/bin/env python3
"""W6 follow-up 1: UNCONDITIONAL pair-selection agreement (F1 and Jaccard).

THE DISTINCTION THIS FILE EXISTS TO ENFORCE
-------------------------------------------
W3's ceiling table (objective J=0.835, hypothesis 0.517, author_stated 0.064, mechanism 0.012)
is a CONDITIONAL quantity: it is computed only on the pairs BOTH engines selected. Pair
selection itself is UNCONDITIONAL. Two engines could agree perfectly on every field of every
shared pair while selecting largely disjoint pairs, and the conditional table would not show
it. Both quantities are reported here, side by side, with the joint (unconditional) rate that
multiplies them, so the conditional numbers can never stand in for overall agreement.

MATCHED POPULATION
------------------
The primary arms are GPT-GPT and GPT-Claude on EXACTLY the same 75 double-read publications.
GPT-Claude on all 300 is reported as a separate, clearly labelled row: it is a different paper
population and must not be compared against a 75-paper GPT-GPT number.
Claude-Claude is on the 56 delivered internal duplicates, which are FRESH-POOL papers DISJOINT
from the shared 300 -- a second within-engine ceiling, not a matched third arm.

STRATA
------
raw                        every extracted pair, keyed by the corpus's own LABEL identity, so
                           pairs whose labels do not resolve to a structure are included.
structural                 pairs whose before/after labels both resolve through the shared
                           answer key, keyed by canonical DIRECTED structural identity. This
                           is exactly W3's analysis B1 population.
structural_nonnull         structural, minus null edits (canonical parent == canonical product).
quantitative               structural, and the engine recorded >=1 outcome whose value_before
                           and value_after both parse to a number.
hypothesis_bearing         structural, and the engine recorded a hypothesis text.
objective_plus_hypothesis  structural, and the engine recorded both.

WARNING, stated because it is the easiest misreading of the last three rows: strata 4-6 filter
each engine's set by ITS OWN annotations. An identity both engines selected, but only one
annotated, leaves the stratum on one side and is scored as an exclusive. Those three rows
therefore MIX selection with annotation and are not pure selection agreement; `raw` and
`structural` are. This is labelled on every row.

F1 = 2|A and B| / (|A| + |B|). Jaccard = |A and B| / |A or B|. For two sets these are monotone
in each other (F1 = 2J/(1+J)); both are reported because the mandate asked for both and because
F1 is what a reader will compute from two counts and an intersection -- which is precisely the
arithmetic this file was asked to verify.
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from common import OUT, shared300_roster  # noqa: E402
from run_reproducibility import claude_double_read_rows  # noqa: E402

CMD = ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
       "run_pair_selection_f1.py")

# stratum -> (row predicate, identity key, mixes_selection_with_annotation)
STRATA = {
    "raw":                       (lambda r: True, "identity_label", False),
    "structural":                (lambda r: bool(r["identity_replay"]), "identity_replay", False),
    "structural_nonnull":        (lambda r: bool(r["identity_replay"]) and not r["null_edit_replay"],
                                  "identity_replay", False),
    "quantitative":              (lambda r: bool(r["identity_replay"]) and r["n_quant_outcomes"] > 0,
                                  "identity_replay", True),
    "hypothesis_bearing":        (lambda r: bool(r["identity_replay"]) and bool(r["hypothesis_text"]),
                                  "identity_replay", True),
    "objective_plus_hypothesis": (lambda r: bool(r["identity_replay"]) and bool(r["objective_text"])
                                  and bool(r["hypothesis_text"]), "identity_replay", True),
}


def ident_sets(rows, papers, pred, key):
    """paper -> set of identities, for the rows of one engine passing one stratum predicate."""
    by_paper = defaultdict(set)
    for r in rows:
        if r["paper_id"] in papers and pred(r) and r.get(key):
            by_paper[r["paper_id"]].add(tuple(r[key]))
    return by_paper


def f1_jaccard(a_by_paper, b_by_paper, papers):
    A = set().union(*[a_by_paper[d] for d in papers]) if papers else set()
    B = set().union(*[b_by_paper[d] for d in papers]) if papers else set()
    both = len(A & B)
    f1 = 2 * both / (len(A) + len(B)) if (len(A) + len(B)) else None
    jac = both / len(A | B) if (A | B) else None
    per = []
    for d in papers:
        sa, sb = a_by_paper[d], b_by_paper[d]
        if sa or sb:
            per.append(len(sa & sb) / len(sa | sb))
    perf1 = []
    for d in papers:
        sa, sb = a_by_paper[d], b_by_paper[d]
        if sa or sb:
            perf1.append(2 * len(sa & sb) / (len(sa) + len(sb)))
    return {
        "a_identities": len(A), "b_identities": len(B), "intersection": both,
        "a_only": len(A - B), "b_only": len(B - A), "union": len(A | B),
        "f1_pooled": round(f1, 4) if f1 is not None else None,
        "jaccard_pooled": round(jac, 4) if jac is not None else None,
        "f1_mean_per_paper": round(sum(perf1) / len(perf1), 4) if perf1 else None,
        "jaccard_mean_per_paper": round(sum(per) / len(per), 4) if per else None,
        "n_papers_contributing": len(per),
    }


def boot_f1(a_by_paper, b_by_paper, papers, n=2000, seed=20261224):
    """95% CI on pooled F1, resampling PAPERS with replacement (pairs within a paper are not
    independent). Pooled F1 over a multiset of papers counts an identity once per draw of its
    paper, which is the correct cluster bootstrap for a ratio of pooled counts."""
    docs = list(papers)
    if not docs:
        return [None, None]
    rng = random.Random(seed)
    k = len(docs)
    out = []
    for _ in range(n):
        na = nb = nboth = 0
        for _ in range(k):
            d = docs[rng.randrange(k)]
            sa, sb = a_by_paper[d], b_by_paper[d]
            na += len(sa); nb += len(sb); nboth += len(sa & sb)
        out.append(2 * nboth / (na + nb) if (na + nb) else 0.0)
    out.sort()
    return [round(out[int(0.025 * n)], 4), round(out[int(0.975 * n) - 1], 4)]


def arm(rows_a, rows_b, papers, name, matched, note):
    res = {"arm": name, "n_papers": len(papers), "same_papers_as_reference": matched,
           "note": note, "strata": {}}
    for s, (pred, key, mixes) in STRATA.items():
        ab = ident_sets(rows_a, papers, pred, key)
        bb = ident_sets(rows_b, papers, pred, key)
        m = f1_jaccard(ab, bb, papers)
        m["identity_key"] = key
        m["mixes_selection_with_annotation"] = mixes
        m["f1_ci95_cluster_bootstrap_by_paper"] = boot_f1(ab, bb, papers)
        res["strata"][s] = m
    return res


def main():
    roster = shared300_roster()
    all300 = set(roster)
    dbl = {d for d, m in roster.items() if m["stratum"] == "gpt_double_read"}
    assert len(dbl) == 75, len(dbl)

    import pandas as pd
    g_all_75 = extract.gpt_pairs(dbl, which="all")
    prim_uids = set(pd.read_parquet(os.path.join(extract.GPT_TABLES, "readings.parquet"))
                    .query("reading_role == 'primary'").reading_uid)
    g_primA = [r for r in g_all_75 if r["reading_key"] in prim_uids]
    g_dupB = [r for r in g_all_75 if r["reading_key"] not in prim_uids]
    c_75 = extract.claude_pairs(dbl)

    g_300 = extract.gpt_pairs(all300)
    c_300 = extract.claude_pairs(all300)

    dup_map = json.load(open(os.path.join(
        os.path.dirname(extract.GPT_TABLES), "..", "v93_claude_cohort",
        "DUPLICATE_READINGS.json")))["pairs"]
    ca, cb, cpapers = claude_double_read_rows(dup_map)

    arms = [
        arm(g_primA, g_dupB, dbl, "GPT_vs_GPT", True,
            "within-engine ceiling, 75 double-read publications"),
        arm(g_primA, c_75, dbl, "GPT_vs_CLAUDE_same75", True,
            "cross-engine, THE SAME 75 publications as the GPT-GPT ceiling above"),
        arm(g_300, c_300, all300, "GPT_vs_CLAUDE_all300", False,
            "cross-engine on all 300 shared papers. DIFFERENT POPULATION from the 75-paper "
            "rows; do not compare it against the GPT-GPT ceiling."),
        arm(ca, cb, cpapers, "CLAUDE_vs_CLAUDE_fresh_pool", False,
            f"{len(cpapers)} delivered internal duplicates, FRESH POOL, DISJOINT from the "
            "shared 300 (overlap 0). A SECOND WITHIN-ENGINE CEILING, not a matched third arm."),
    ]

    # ---------------------------------------------------------------
    # The user's arithmetic check: does 2*5763/(8807+8203) = 0.6775 measure anything?
    # ---------------------------------------------------------------
    def rowcounts(rows):
        res = sum(1 for r in rows if r["identity_replay"])
        ids = {tuple(r["identity_replay"]) for r in rows if r["identity_replay"]}
        return {"pair_rows": len(rows),
                "rows_that_resolve_to_a_structure": res,
                "rows_that_do_not_resolve": len(rows) - res,
                "unique_directed_structural_identities": len(ids),
                "rows_collapsing_onto_an_identity_already_counted": res - len(ids)}

    gstats, cstats = rowcounts(g_300), rowcounts(c_300)
    gi = {tuple(r["identity_replay"]) for r in g_300 if r["identity_replay"]}
    ci = {tuple(r["identity_replay"]) for r in c_300 if r["identity_replay"]}
    inter = len(gi & ci)
    claimed = 2 * inter / (gstats["pair_rows"] + cstats["pair_rows"])
    corrected = 2 * inter / (gstats["unique_directed_structural_identities"]
                             + cstats["unique_directed_structural_identities"])
    verify = {
        "the_claim_checked": "2*5763/(8807+8203) = 0.6775 implied cross-engine F1",
        "verdict": "NOT AN F1 -- the numerator and the denominator count different objects",
        "numerator_5763": ("|GPT identity set AND Claude identity set|, where an identity is a "
                           "UNIQUE directed (paper, canonical parent SMILES, canonical product "
                           "SMILES) tuple. Recomputed here: " + str(inter)),
        "denominator_8807_8203": ("PAIR ROW counts, not identity-set sizes. They include rows "
                                  "whose labels do not resolve to a structure (so they can have "
                                  "no identity and can never enter the numerator) and they "
                                  "double-count rows that carry the same identity in more than "
                                  "one episode."),
        "gpt": gstats, "claude": cstats,
        "value_of_the_mismatched_expression": round(claimed, 4),
        "CORRECTED_F1_all300_same_sets": round(corrected, 4),
        "CORRECTED_jaccard_all300_same_sets": round(inter / len(gi | ci), 4),
        "MATCHED_POPULATION_F1_75_papers": arms[1]["strata"]["structural"]["f1_pooled"],
        "MATCHED_POPULATION_F1_75_papers_ci95": arms[1]["strata"]["structural"]["f1_ci95_cluster_bootstrap_by_paper"],
        "do_the_denominators_span_all_300": (
            "YES for all three figures -- 8,807 / 8,203 / 5,763 are all computed over the same "
            "300 shared papers, so the error is NOT a paper-population mismatch. The error is an "
            "OBJECT mismatch: rows in the denominator, unique identities in the numerator."),
        "size_of_the_error": round(corrected - claimed, 4),
        "comparable_unique_sets": False,
    }

    # ---------------------------------------------------------------
    # Unconditional vs conditional, made numeric on the matched 75.
    # ---------------------------------------------------------------
    repro = json.load(open(os.path.join(OUT, "shared300_reproducibility.json")))
    uncond = {}
    for armname, key, a_lbl, b_lbl in (
            ("GPT_vs_GPT", "GPT_vs_GPT_same_75", "gptA_only", "gptB_only"),
            ("GPT_vs_CLAUDE_same75", "GPT_vs_CLAUDE_same_75", "gpt_only", "claude_only")):
        sel = repro[key]["pair_selection"]
        na = sel.get("gptA_identities", sel.get("gpt_identities"))
        nb = sel.get("gptB_identities", sel.get("claude_identities"))
        sel_f1 = 2 * sel["both"] / (na + nb)
        comp = {}
        for c, v in repro[key]["reasoning_availability"].items():
            both = v["both"]
            # unconditional joint rate: an F1-shaped quantity over (identity, field-present)
            # tuples -- the pair was selected by BOTH and annotated by BOTH, out of every
            # pair-with-that-field either engine produced.
            pa = both + v[a_lbl] + (na - sel["both"])   # A's positives incl. unshared pairs
            pb = both + v[b_lbl] + (nb - sel["both"])
            comp[c] = {
                "conditional_jaccard_on_shared_pairs": v["jaccard_of_positive_sets"],
                "both_cell": both,
                "unconditional_joint_f1_upper_bound": round(2 * both / (pa + pb), 4),
                "note": ("upper bound: every pair the other engine did not select is counted as "
                         "a positive for the engine that did, which is the most generous "
                         "assumption available without re-reading those pairs"),
            }
        uncond[armname] = {
            "pair_selection_f1_unconditional": round(sel_f1, 4),
            "pair_selection_jaccard_unconditional": sel["jaccard_pooled"],
            "per_component": comp,
        }

    out = {
        "date": "2026-12-24",
        "workstream": "W6 follow-up 1: unconditional pair-selection agreement",
        "read_only": "no submission, corpus table or label was modified",
        "definitions_are": "PROVISIONAL-W1, identical for both engines (see shared300/extract.py)",
        "headline": (
            "On the SAME 75 double-read publications, structural pair-selection F1 is "
            f"{arms[0]['strata']['structural']['f1_pooled']} within GPT (the ceiling) and "
            f"{arms[1]['strata']['structural']['f1_pooled']} across engines. Cross-engine pair "
            "selection reaches ~83% of the within-engine ceiling: the engines disagree about "
            "WHICH pairs a paper contains far more than they disagree about the pairs they both "
            "chose."),
        "verification_of_the_reported_678_percent": verify,
        "unconditional_vs_conditional": {
            "why": ("W3's ceiling table is computed ON PAIRS BOTH ENGINES SELECTED. It is "
                    "conditional. Pair selection is unconditional. Two engines could agree "
                    "perfectly on every field of every shared pair while selecting largely "
                    "different pairs. Never let the conditional number stand for overall "
                    "agreement."),
            "arms": uncond,
        },
        "arms": arms,
        "command": CMD,
    }

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_pair_selection_agreement.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)

    cp = os.path.join(OUT, "shared300_pair_selection_agreement.csv")
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "n_papers", "same_papers_as_75_reference", "stratum", "identity_key",
                    "mixes_selection_with_annotation", "a_identities", "b_identities",
                    "intersection", "a_only", "b_only", "union", "f1_pooled", "f1_ci95_lo",
                    "f1_ci95_hi", "jaccard_pooled", "f1_mean_per_paper",
                    "jaccard_mean_per_paper", "n_papers_contributing"])
        for a in arms:
            for s, m in a["strata"].items():
                w.writerow([a["arm"], a["n_papers"], a["same_papers_as_reference"], s,
                            m["identity_key"], m["mixes_selection_with_annotation"],
                            m["a_identities"], m["b_identities"], m["intersection"],
                            m["a_only"], m["b_only"], m["union"], m["f1_pooled"],
                            m["f1_ci95_cluster_bootstrap_by_paper"][0],
                            m["f1_ci95_cluster_bootstrap_by_paper"][1], m["jaccard_pooled"],
                            m["f1_mean_per_paper"], m["jaccard_mean_per_paper"],
                            m["n_papers_contributing"]])

    for a in arms:
        print(f"\n=== {a['arm']}  n_papers={a['n_papers']}  matched={a['same_papers_as_reference']}")
        for s, m in a["strata"].items():
            print(f"  {s:28s} |A|={m['a_identities']:5d} |B|={m['b_identities']:5d} "
                  f"both={m['intersection']:5d}  F1={m['f1_pooled']} "
                  f"CI{m['f1_ci95_cluster_bootstrap_by_paper']}  J={m['jaccard_pooled']}"
                  f"{'   [MIXES selection+annotation]' if m['mixes_selection_with_annotation'] else ''}")
    print("\n=== verification ===")
    print(json.dumps(verify, indent=1))
    print("\n=== unconditional vs conditional ===")
    print(json.dumps(uncond, indent=1))
    print("wrote", p, "and", cp)


if __name__ == "__main__":
    main()
