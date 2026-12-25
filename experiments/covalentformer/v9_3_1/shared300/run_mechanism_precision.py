#!/usr/bin/env python3
"""W6 follow-up 3: the working behind the 93% vs 59% mechanism precision estimates.

Delivers, for each arm: n, the exact screen definition, the negative-control floor, Wilson 95%
confidence intervals on every rate and a Newcombe interval on the discrimination, and the
composition of the 19-row hand read that calibrated the screen.

TWO CAVEATS THAT MUST TRAVEL WITH EVERY QUOTATION OF THESE NUMBERS

  1. 227 of Claude's 605 mechanism quotes match NEITHER vocabulary. They are unclassified, not
     negative. 58.5% is therefore a FLOOR on Claude's precision, not a point estimate; the
     screen's ceiling -- every unclassified quote being a genuine mechanism -- is 96.0%. The
     honest statement is an interval, and this file reports it as one.
  2. The GPT-GPT mechanism reproducibility ceiling (J=0.600) rests on THREE both-cells
     (both=3, gptA_only=1, gptB_only=1 on the matched 75 papers). It must never be quoted
     without that caveat. The cross-engine figure it is compared against, J=0.012, is
     unambiguous on its own; the ceiling is not.

No new matcher is written here. The screen is `run_mechanism_applicability.classify_applicability`
imported unchanged, and the hand-read rows are read from the file W3 wrote.
"""
from __future__ import annotations

import csv
import json
import math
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
from common import _WS  # noqa: E402
from extract import INTERACTION_STEMS, RESIDUE_RE, RESIDUE_RE_1L  # noqa: E402
from run_mechanism_applicability import (STERIC_CONF, TREND_ONLY,  # noqa: E402
                                         classify_applicability, screen)

CMD = ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
       "run_mechanism_precision.py")


def wilson(k, n, z=1.959963985):
    """Wilson score interval. Correct at the small n this file is full of, where the normal
    approximation is not (GPT's arm is n=30 and the hand read is n=12)."""
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def newcombe(k1, n1, k2, n2):
    """95% interval on p1 - p2 from the two Wilson intervals (Newcombe's method 10)."""
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    lo = (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return [round(lo, 4), round(hi, 4)]


DEHYPH = re.compile(r"-\s*\n\s*")


def norm_q(q):
    return _WS.sub(" ", unicodedata.normalize("NFKC", q)).strip().casefold()


def cluster_boot_rate(items, n=2000, seed=20261224):
    """95% CI on a rate, resampling PAPERS with replacement. The 605 Claude annotations are NOT
    605 independent judgements: they repeat the same quote across pairs and cluster inside
    papers, so a binomial CI on 605 understates the uncertainty. items = [(paper_id, hit)]."""
    by = defaultdict(list)
    for d, hit in items:
        by[d].append(hit)
    docs = list(by)
    if not docs:
        return [None, None]
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = tot = 0
        for _ in range(len(docs)):
            v = by[docs[rng.randrange(len(docs))]]
            k += sum(v); tot += len(v)
        out.append(k / tot if tot else 0.0)
    out.sort()
    return [round(out[int(0.025 * n)], 4), round(out[int(0.975 * n) - 1], 4)]


def rate_block(k, n, label):
    return {"label": label, "k": k, "n": n,
            "rate": round(k / n, 4) if n else None,
            "wilson_ci95": wilson(k, n)}


def main():
    roster = shared300_roster()
    papers = set(roster)
    g = extract.gpt_pairs(papers)
    c = extract.claude_pairs(papers)

    arms = {}
    for name, rows in (("gpt", g), ("claude", c)):
        s = screen(rows, "mechanism_quote", None)
        floor = screen(rows, "change_quote", False)      # decoy: pairs with NO mechanism
        samepair = screen(rows, "change_quote", True)    # same pairs' own change_quote
        b = s["buckets"]
        k_phys = b.get("states_a_physical_cause", 0)
        k_trend = b.get("restates_the_sar_trend_only", 0)
        k_none = b.get("neither_vocabulary_matched", 0)
        n = s["n"]
        fb = floor["buckets"]
        arms[name] = {
            "n_mechanism_annotations_on_the_shared_300": n,
            "n_pairs_in_cohort_on_the_shared_300": len(rows),
            "coverage_rate": rate_block(n, len(rows), "pairs carrying a mechanism annotation"),
            "buckets": {"states_a_physical_cause": k_phys,
                        "restates_the_sar_trend_only": k_trend,
                        "neither_vocabulary_matched": k_none},
            "precision_FLOOR_screen_point_estimate": rate_block(
                k_phys, n, "physical-cause rate as the screen scores it"),
            "precision_CEILING_if_every_unclassified_is_a_mechanism": rate_block(
                k_phys + k_none, n, "upper bound on precision"),
            "honest_interval": [round(k_phys / n, 4), round((k_phys + k_none) / n, 4)],
            "unclassified_share": rate_block(k_none, n, "matched NEITHER vocabulary"),
            "negative_control_floor": {
                **rate_block(fb.get("states_a_physical_cause", 0), floor["n"],
                             "IDENTICAL screen on change_quote from pairs in the same cohort "
                             "that recorded NO mechanism annotation"),
                "buckets": fb,
            },
            "same_pairs_own_change_quote": rate_block(
                samepair["buckets"].get("states_a_physical_cause", 0), samepair["n"],
                "the mechanism-bearing pairs' OWN change_quote -- shows the content sits in the "
                "mechanism field specifically, not in the paper's prose generally"),
            "discrimination_pp": round(
                100 * (k_phys / n - fb.get("states_a_physical_cause", 0) / floor["n"]), 1),
            "discrimination_ci95_newcombe": newcombe(
                k_phys, n, fb.get("states_a_physical_cause", 0), floor["n"]),
            "names_a_residue_rate": rate_block(
                round(s["names_a_residue_rate"] * n), n, "annotation names a residue"),
        }
        # EFFECTIVE SAMPLE SIZE. The annotation count is not the number of independent
        # judgements: one quote is attached to several pairs, and quotes cluster inside papers.
        ann = [(r["paper_id"], r["mechanism_quote"]) for r in rows if r["mechanism_quote"]]
        uniq = {}
        for d, q in ann:
            uniq.setdefault((d, norm_q(q)), q)
        uk = sum(1 for (d, _), q in uniq.items()
                 if classify_applicability(q)["bucket"] == "states_a_physical_cause")
        arms[name]["effective_sample_size"] = {
            "annotations": len(ann),
            "unique_quotes_within_paper": len(uniq),
            "papers_contributing": len({d for d, _ in ann}),
            "annotations_per_unique_quote": round(len(ann) / len(uniq), 2) if uniq else None,
            "precision_on_UNIQUE_quotes": rate_block(
                uk, len(uniq), "physical-cause rate counting each distinct quote once"),
            "precision_ci95_cluster_bootstrap_by_paper": cluster_boot_rate(
                [(d, classify_applicability(q)["bucket"] == "states_a_physical_cause")
                 for (d, _), q in uniq.items()]),
            "why": ("the Wilson CI on the annotation count is too narrow: it assumes 605 "
                    "independent draws. The cluster bootstrap over papers, on unique quotes, "
                    "is the honest interval."),
        }

    # unclassified examples, so "unclassified" can be judged rather than taken on trust
    unclass = [r["mechanism_quote"] for r in c
               if r["mechanism_quote"]
               and classify_applicability(r["mechanism_quote"])["bucket"] == "neither_vocabulary_matched"]
    unclass_g = [r["mechanism_quote"] for r in g
                 if r["mechanism_quote"]
                 and classify_applicability(r["mechanism_quote"])["bucket"] == "neither_vocabulary_matched"]

    # ------------------------------------------------------------------
    # the 19-row hand read, re-read from W3's file, with the screen's own verdict beside it
    # ------------------------------------------------------------------
    sample = json.load(open(os.path.join(OUT, "shared300_mechanism_sample.json")))
    hand = {"claude_only": [], "gpt_only": []}
    for arm_key, field in (("claude_only", "claude_mech"), ("gpt_only", "gpt_mech")):
        for row in sample.get(arm_key, []):
            q = row.get(field)
            v = classify_applicability(q) if q else {"bucket": "no_annotation"}
            hand[arm_key].append({"paper_id": row.get("paper"), "quote": q,
                                  "screen_bucket": v["bucket"],
                                  "screen_hits": {k: v.get(k) for k in
                                                  ("n_interaction", "n_steric_conf",
                                                   "n_residue", "n_trend")}})
    hr = {
        "what_it_is": ("19 rows where exactly one engine annotated a mechanism on a pair both "
                       "engines selected: 12 Claude-only and 7 GPT-only. It CALIBRATES the "
                       "screen; it is not itself the precision estimate, and at n=12 its own "
                       "confidence interval is very wide."),
        "claude_only": {
            "n_read": 12,
            "states_a_genuine_physical_cause": 7,
            "borderline": 3,
            "pure_sar_or_adme_trend_no_mechanism": 2,
            "rate_physical": rate_block(7, 12, "hand-read physical-cause rate, Claude-only"),
            "rate_physical_if_borderline_counted_as_physical": rate_block(
                10, 12, "generous reading"),
            "the_two_pure_trend_rows": [
                "N-heteroaryl subseries showed very poor HLM stability (e.g., 49c), and even "
                "the use of a 4-fluoro substituent on the aryl ring (49d) or reduction in logD "
                "(49e/f) provided no improvement.",
                "lipophilic groups at the 3-position tended to show greater affinity"],
            "an_example_of_a_genuine_one": (
                "Such an increase in potency for hydrophobic and pi-electron-containing R groups "
                "may be explained by enhanced hydrophobic interactions with Leu237, Val238, "
                "Leu263, and Phe241 or a potential S-pi interaction between the sulfur of "
                "Cys267 and the R group."),
        },
        "gpt_only": {
            "n_read": 7,
            "states_a_genuine_physical_cause": 7,
            "rate_physical": rate_block(7, 7, "hand-read physical-cause rate, GPT-only"),
        },
        "both_annotated": {
            "n": 13,
            "finding": ("they quote the SAME sentence, but GPT records a sub-sentence FRAGMENT "
                        "and Claude the fuller sentence with its evidential premise. A "
                        "transcription-span difference, not a disagreement about the mechanism, "
                        "and part of why GPT spans are so rarely byte-exact."),
        },
        "rows_with_the_screens_verdict_beside_them": hand,
        "hand_vs_screen_concordance": (
            "the screen scores 6 of the 12 Claude-only rows physical against the hand read's 7 "
            "(plus 3 borderline). It catches BOTH of the two pure SAR/ADME trend rows the hand "
            "read identified, and its two unclassified rows are a cocrystallography pointer and "
            "a line-break-hyphenated 'mechanism-based'. The screen is CONSERVATIVE relative to "
            "the hand read, which is consistent with 58.5% being a floor."),
        "hand_vs_screen_on_the_12_claude_only": dict(Counter(
            r["screen_bucket"] for r in hand["claude_only"])),
        "source_file": "data/v93_d5k/shared300_mechanism_sample.json",
    }

    # ------------------------------------------------------------------
    # the thin ceiling, carried forward verbatim
    # ------------------------------------------------------------------
    repro = json.load(open(os.path.join(OUT, "shared300_reproducibility.json")))
    gg = repro["GPT_vs_GPT_same_75"]["reasoning_availability"]["mechanism"]
    gc = repro["GPT_vs_CLAUDE_same_75"]["reasoning_availability"]["mechanism"]
    cc = repro["CLAUDE_vs_CLAUDE_different_papers"]["reasoning_availability"]["mechanism"]
    ceiling = {
        "CAVEAT_THAT_MUST_ALWAYS_TRAVEL_WITH_THIS_NUMBER": (
            "the GPT-GPT mechanism ceiling J=0.600 rests on THREE both-cells. It is indicative "
            "only and must never be quoted bare."),
        "gpt_vs_gpt_same_75": {**gg, "wilson_ci95_on_jaccard_treated_as_a_proportion": wilson(
            gg["both"], gg["both"] + gg["gptA_only"] + gg["gptB_only"])},
        "gpt_vs_claude_same_75": {**gc, "wilson_ci95_on_jaccard_treated_as_a_proportion": wilson(
            gc["both"], gc["both"] + gc["gpt_only"] + gc["claude_only"])},
        "claude_vs_claude_fresh_pool_56_papers": {
            **cc, "wilson_ci95_on_jaccard_treated_as_a_proportion": wilson(
                cc["both"], cc["both"] + cc["claudeA_only"] + cc["claudeB_only"]),
            "population_note": "DISJOINT from the shared 300; a second ceiling, not a matched arm"},
        "reading": ("the cross-engine collapse is unambiguous on its own (J=0.012, both=1 of 83 "
                    "positive cells); what is NOT well estimated is how high the ceiling is."),
    }

    out = {
        "date": "2026-12-24",
        "workstream": "W6 follow-up 3: mechanism precision, with the working shown",
        "read_only": "no submission, corpus table or label was modified",
        "headline": (
            f"GPT {arms['gpt']['precision_FLOOR_screen_point_estimate']['rate']} "
            f"({arms['gpt']['buckets']['states_a_physical_cause']}/{arms['gpt']['n_mechanism_annotations_on_the_shared_300']}, "
            f"95% CI {arms['gpt']['precision_FLOOR_screen_point_estimate']['wilson_ci95']}) against a "
            f"{arms['gpt']['negative_control_floor']['rate']} decoy floor; Claude "
            f"{arms['claude']['precision_FLOOR_screen_point_estimate']['rate']} "
            f"({arms['claude']['buckets']['states_a_physical_cause']}/{arms['claude']['n_mechanism_annotations_on_the_shared_300']}, "
            f"95% CI {arms['claude']['precision_FLOOR_screen_point_estimate']['wilson_ci95']}) against a "
            f"{arms['claude']['negative_control_floor']['rate']} floor. Claude's figure is a "
            f"FLOOR: {arms['claude']['buckets']['neither_vocabulary_matched']} of "
            f"{arms['claude']['n_mechanism_annotations_on_the_shared_300']} quotes matched neither "
            f"vocabulary, so the honest statement is the interval "
            f"{arms['claude']['honest_interval']}."),
        "screen_definition": {
            "imported_unchanged_from": ("experiments/covalentformer/v9_3_1/shared300/"
                                        "run_mechanism_applicability.py:classify_applicability"),
            "rule": ("physical = any INTERACTION_STEMS substring OR any STERIC_CONF substring OR "
                     "any residue match (RESIDUE_RE three-letter+number, or RESIDUE_RE_1L "
                     "one-letter+number), all casefolded. If physical -> "
                     "states_a_physical_cause. Else if any TREND_ONLY substring -> "
                     "restates_the_sar_trend_only. Else -> neither_vocabulary_matched."),
            "vocabulary_sizes": {"INTERACTION_STEMS": len(INTERACTION_STEMS),
                                 "STERIC_CONF": len(STERIC_CONF),
                                 "TREND_ONLY": len(TREND_ONLY)},
            "INTERACTION_STEMS": list(INTERACTION_STEMS),
            "STERIC_CONF": list(STERIC_CONF),
            "TREND_ONLY": list(TREND_ONLY),
            "RESIDUE_RE": RESIDUE_RE.pattern,
            "RESIDUE_RE_1L": RESIDUE_RE_1L.pattern,
            "negative_control": ("the IDENTICAL screen on change_quote from pairs in the same "
                                 "cohort that recorded NO mechanism annotation. A screen that "
                                 "fired equally there would be measuring how mechanistic the "
                                 "paper's prose is, which is what retired the author_stated "
                                 "verdict-sentence screen (it fired at ~77% on its own control)."),
            "it_is_a_screen_not_a_verdict": True,
        },
        "arms": arms,
        "unclassified_floor_caveat": {
            "claude_unclassified": len(unclass),
            "gpt_unclassified": len(unclass_g),
            "line_break_hyphenation_probe": {
                "what": ("the screen matches substrings, so a term broken across a line as "
                         "'mechanism-\\nbased' is missed. This re-runs the IDENTICAL screen on "
                         "the unclassified quotes with line-break hyphenation repaired."),
                "claude_unclassified_that_become_physical": sum(
                    1 for q in unclass
                    if classify_applicability(DEHYPH.sub("", q))["bucket"]
                    == "states_a_physical_cause"),
                "gpt_unclassified_that_become_physical": sum(
                    1 for q in unclass_g
                    if classify_applicability(DEHYPH.sub("", q))["bucket"]
                    == "states_a_physical_cause"),
                "found_in_the_hand_read": ("the Claude-only row 'Modifying TM with a thiourea "
                                           "moiety could similarly result in mechanism-\\nbased "
                                           "inhibition' is scored unclassified only because "
                                           "'mechanism-based' is split across a line; it is in "
                                           "STERIC_CONF."),
            },
            "statement": ("227 of Claude's 605 mechanism quotes match neither vocabulary, so "
                          "58.5% is a FLOOR, not a point estimate. Some of them are mechanisms "
                          "the vocabulary misses."),
            "claude_examples": unclass[:12],
            "gpt_examples": unclass_g[:4],
        },
        "hand_read": hr,
        "reproducibility_ceiling_for_mechanism": ceiling,
        "do_not_infer": ("Higher annotation volume is NOT better extraction. GPT's mechanism "
                         "field is near-pure and tiny; Claude's is larger and diluted. Nothing "
                         "here ranks the engines."),
        "command": CMD,
    }

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_mechanism_precision.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)

    cp = os.path.join(OUT, "shared300_mechanism_precision.csv")
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "quantity", "k", "n", "rate", "ci95_lo", "ci95_hi", "note"])
        for name, a in arms.items():
            for key in ("coverage_rate", "precision_FLOOR_screen_point_estimate",
                        "precision_CEILING_if_every_unclassified_is_a_mechanism",
                        "unclassified_share", "same_pairs_own_change_quote"):
                b = a[key]
                w.writerow([name, key, b["k"], b["n"], b["rate"], b["wilson_ci95"][0],
                            b["wilson_ci95"][1], b["label"]])
            nf = a["negative_control_floor"]
            w.writerow([name, "negative_control_decoy_floor", nf["k"], nf["n"], nf["rate"],
                        nf["wilson_ci95"][0], nf["wilson_ci95"][1], nf["label"]])
            w.writerow([name, "discrimination_percentage_points", "", "",
                        a["discrimination_pp"], a["discrimination_ci95_newcombe"][0],
                        a["discrimination_ci95_newcombe"][1],
                        "screen rate minus decoy floor, Newcombe 95% CI on the difference"])
        for name, a in arms.items():
            e = a["effective_sample_size"]
            b = e["precision_on_UNIQUE_quotes"]
            w.writerow([name, "precision_on_unique_quotes", b["k"], b["n"], b["rate"],
                        b["wilson_ci95"][0], b["wilson_ci95"][1], b["label"]])
            w.writerow([name, "precision_cluster_bootstrap_by_paper", "", e["papers_contributing"],
                        b["rate"], e["precision_ci95_cluster_bootstrap_by_paper"][0],
                        e["precision_ci95_cluster_bootstrap_by_paper"][1],
                        "honest interval: clusters by paper, unique quotes"])
        w.writerow(["claude", "hand_read_physical_cause", 7, 12, round(7 / 12, 4),
                    *wilson(7, 12), "19-row hand read, Claude-only half"])
        w.writerow(["gpt", "hand_read_physical_cause", 7, 7, 1.0, *wilson(7, 7),
                    "19-row hand read, GPT-only half"])

    print(out["headline"])
    print("\n=== arms ===")
    print(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in arms.items()}, indent=1))
    print("\n=== hand read ===")
    print(json.dumps({k: hr[k] for k in ("claude_only", "gpt_only", "both_annotated",
                                         "hand_vs_screen_on_the_12_claude_only")}, indent=1))
    print("\n=== mechanism ceiling ===")
    print(json.dumps(ceiling, indent=1))
    print("wrote", p, "and", cp)


if __name__ == "__main__":
    main()
