#!/usr/bin/env python3
"""Step 7: the mechanism gap, split into VOLUME / GROUNDING / APPLICABILITY.

Volume and grounding are measured elsewhere (run_metric_table.py, run_quote_grounding.py, and
the reused data/v93_audit/mechanism_quote_audit.json). This step is the third axis only.

APPLICABILITY SCREEN. A mechanism annotation is scientifically applicable if it states a
PHYSICAL cause -- an interaction, a named residue, a steric or conformational effect -- rather
than restating the SAR trend. Calibrated against a 12-row hand read of Claude-only
disagreements and a 7-row read of GPT-only ones (data/v93_d5k/shared300_mechanism_sample.json):
roughly 7/12 of Claude-only annotations state a physical cause, 2/12 are pure SAR or ADME
trends with no mechanism, the rest borderline; 7/7 of GPT-only ones state a physical cause.

THE CONTROL THAT MAKES THE SCREEN MEAN ANYTHING. The author_stated verdict-sentence screen was
retired because it fired at ~77% on rows from the same papers that claimed no verdict -- it
measured paper richness, not attribution correctness. The analogous control here is to run the
IDENTICAL screen on ``change_quote`` from pairs in the SAME papers that recorded NO mechanism
annotation. If the screen fires equally there, it measures how mechanistic the paper's prose is
and says nothing about the annotation. The decoy floor is reported beside every rate, and no
rate is quoted without it.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from common import OUT, shared300_roster  # noqa: E402
from extract import INTERACTION_STEMS, RESIDUE_RE, RESIDUE_RE_1L  # noqa: E402

# A physical-cause claim. Deliberately broader than INTERACTION_STEMS alone: steric and
# conformational causes are mechanisms too, and a vocabulary that only admits binding
# interactions would score "the methyl group hinders binding" as non-mechanistic.
STERIC_CONF = ("steric", "hinder", "clash", "conformation", "torsion", "dihedral", "planar",
               "coplanar", "rotation", "rigid", "flexib", "chelat", "coordinat", "geometry",
               "orient", "buried", "solvent-exposed", "exposed to solvent", "occupanc",
               "accommodat", "access to", "gain access", "fit into", "bulk", "pocket",
               "cleft", "channel", "groove", "cavity", "mechanism-based", "covalent",
               "warhead", "adduct", "bioisoster", "tautomer", "protonat", "charge")
# Pure outcome / SAR-trend language, with no physical cause. Presence of these ALONE, with no
# physical-cause term, is the "restates the SAR" bucket.
TREND_ONLY = ("tended to show", "showed very poor", "no improvement", "was detrimental",
              "could be detrimental", "optimal at", "greater affinity", "less active",
              "more active", "improved potency", "reduced potency", "loss of activity")


def classify_applicability(q: str) -> dict:
    if not isinstance(q, str) or not q.strip():
        return {"bucket": "no_annotation"}
    low = q.casefold()
    inter = [s for s in INTERACTION_STEMS if s in low]
    ster = [s for s in STERIC_CONF if s in low]
    res = set(m.group(0) for m in RESIDUE_RE.finditer(q)) | set(
        m.group(0) for m in RESIDUE_RE_1L.finditer(q))
    trend = [s for s in TREND_ONLY if s in low]
    physical = bool(inter or ster or res)
    if physical:
        b = "states_a_physical_cause"
    elif trend:
        b = "restates_the_sar_trend_only"
    else:
        b = "neither_vocabulary_matched"
    return {"bucket": b, "n_interaction": len(inter), "n_steric_conf": len(ster),
            "n_residue": len(res), "n_trend": len(trend),
            "names_a_residue": bool(res), "physical": physical}


def screen(rows, field, only_with_mechanism):
    c = Counter()
    res = Counter()
    n = 0
    for r in rows:
        q = r.get(field)
        if not isinstance(q, str) or not q.strip():
            continue
        if only_with_mechanism is True and not r["mechanism_quote"]:
            continue
        if only_with_mechanism is False and r["mechanism_quote"]:
            continue
        v = classify_applicability(q)
        c[v["bucket"]] += 1
        res["names_a_residue" if v["names_a_residue"] else "no_residue"] += 1
        n += 1
    return {"n": n, "buckets": dict(c.most_common()),
            "physical_cause_rate": round(c["states_a_physical_cause"] / n, 4) if n else None,
            "names_a_residue_rate": round(res["names_a_residue"] / n, 4) if n else None}


def main():
    roster = shared300_roster()
    papers = set(roster)
    g = extract.gpt_pairs(papers)
    c = extract.claude_pairs(papers)

    out = {
        "date": "2026-12-24",
        "workstream": "W3 shared-300, step 7: mechanism applicability (third axis)",
        "do_not_infer": ("Higher annotation volume is NOT better extraction. This step asks only "
                         "whether the EXTRA annotations state a physical cause, and it is a "
                         "SCREEN calibrated on 19 hand-read rows, not a verdict."),
        "volume": {
            "shared300_gpt_pairs_with_mechanism": sum(1 for r in g if r["mechanism_quote"]),
            "shared300_gpt_pairs": len(g),
            "shared300_claude_pairs_with_mechanism": sum(1 for r in c if r["mechanism_quote"]),
            "shared300_claude_pairs": len(c),
            "corpus_wide_reused_from_v93_audit": {
                "gpt": "192 of 91,073 pairs (0.21%)",
                "claude": "5,097 of 65,467 pairs (7.79%)"},
        },
        "applicability": {
            "gpt_mechanism_quotes": screen(g, "mechanism_quote", None),
            "claude_mechanism_quotes": screen(c, "mechanism_quote", None),
        },
        "negative_control_decoy": {
            "what": ("the IDENTICAL screen on change_quote from pairs in the same cohort that "
                     "recorded NO mechanism annotation -- the floor a paper's own prose gives"),
            "gpt_change_quote_on_pairs_without_mechanism": screen(g, "change_quote", False),
            "claude_change_quote_on_pairs_without_mechanism": screen(c, "change_quote", False),
            "gpt_change_quote_on_pairs_WITH_mechanism": screen(g, "change_quote", True),
            "claude_change_quote_on_pairs_WITH_mechanism": screen(c, "change_quote", True),
        },
        "hand_read_calibration": {
            "claude_only_disagreements_read": 12,
            "claude_only_states_physical_cause": 7,
            "claude_only_borderline": 3,
            "claude_only_pure_sar_or_adme_trend": 2,
            "gpt_only_disagreements_read": 7,
            "gpt_only_states_physical_cause": 7,
            "observation_on_the_13_both_annotated": (
                "where both engines annotate the same pair they quote the SAME sentence, but "
                "GPT records a sub-sentence FRAGMENT and Claude the fuller sentence including "
                "the evidential premise. That is a transcription-span difference, not a "
                "disagreement about the mechanism, and it is part of why GPT's quotes are "
                "almost never byte-exact."),
            "sample_file": "data/v93_d5k/shared300_mechanism_sample.json",
        },
        "command": ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
                    "run_mechanism_applicability.py"),
    }
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_mechanism_applicability.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("volume", "applicability", "negative_control_decoy")},
                     indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
