#!/usr/bin/env python3
"""Arm H4/H5: does `author_stated` DISCRIMINATE, and do the two engines AGREE?

H3 (run_author_stated_audit.py) showed the evidential-support screen fires on 61.8%
of GPT author_stated rows and 82.1% of Claude's, against a decoy-paper floor of
31-35%. That comparison is confounded: a paper rich in verdict sentences inflates
both the screen AND the extractor's opportunity to attribute. Two controls settle it.

  H4 DISCRIMINATION  Run the identical screen on annotator_judgement rows and on
                     basis=None rows FROM THE SAME PAPERS. If author_stated rows
                     screen no better than its own cohort's annotator_judgement rows,
                     the field carries no evidential information and the rate
                     comparison between engines means nothing.

  H5 PAIR AGREEMENT  On the shared 300 papers both engines read the same text. Match
                     pairs across cohorts by (paper_id, before_label, after_label) and
                     report, for the pairs BOTH engines extracted, whether they agree
                     on the attribution. Rates alone cannot distinguish over-use from
                     under-use; agreement on a shared pair can.

Read-only. Nothing is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

from run_author_stated_audit import (  # noqa: E402
    SHARED300, load_claude2k, load_gpt3k, paper_text_claude, paper_text_gpt,
    screen_pair, sentences,
)


def norm_label(x):
    if x is None:
        return None
    s = str(x).strip()
    return s.casefold() if s else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "data", "v93_audit"))
    ap.add_argument("--per-basis", type=int, default=4000,
                    help="rows sampled per comparison basis in H4")
    args = ap.parse_args()
    rng = random.Random(20261224)

    shared = set()
    with open(SHARED300) as fh:
        next(fh)
        for line in fh:
            if line.strip():
                shared.add(line.split(",")[0].strip())

    gpt, cla = load_gpt3k(), load_claude2k()
    print(f"gpt rows {len(gpt)}  claude rows {len(cla)}", flush=True)

    # ---------------- H4 discrimination -------------------------------------
    cache: dict[str, list[str]] = {}

    def sents_for(cohort, doc, getter):
        k = f"{cohort}:{doc}"
        if k not in cache:
            t = getter(doc)
            cache[k] = sentences(t) if isinstance(t, str) else []
        return cache[k]

    h4 = {}
    for cohort, rows, getter in (("v9.3-GPT-3K", gpt, paper_text_gpt),
                                 ("v9.3-Claude-2K", cla, paper_text_claude)):
        auth_papers = {r["paper_id"] for r in rows
                       if (r["objective_met_basis"] or "") == "author_stated"}
        per_basis = {}
        for basis in ("author_stated", "annotator_judgement", "None"):
            # SAME PAPERS as the author_stated rows: this is the control that removes
            # the paper-richness confound.
            pool = [r for r in rows
                    if (r["objective_met_basis"] or "None") == basis
                    and r["paper_id"] in auth_papers]
            samp = pool if len(pool) <= args.per_basis else rng.sample(pool, args.per_basis)
            b = Counter()
            for r in samp:
                ss = sents_for(cohort, r["paper_id"], getter)
                if not ss:
                    b["paper_text_unavailable"] += 1
                    continue
                b[screen_pair(r["after_label"], r["before_label"], ss)["bucket"]] += 1
            tot = sum(b.values())
            pos = b["verdict_sentence_names_BOTH_labels"] + b["verdict_sentence_names_after_label"]
            per_basis[basis] = {
                "pool_size_same_papers": len(pool), "sampled": len(samp),
                "screen_positive": pos, "screen_positive_rate": pos / tot if tot else None,
                "buckets": dict(b.most_common()),
            }
        a = per_basis["author_stated"]["screen_positive_rate"]
        j = per_basis["annotator_judgement"]["screen_positive_rate"]
        per_basis["discrimination_author_stated_minus_annotator_judgement"] = (
            None if a is None or j is None else a - j
        )
        h4[cohort] = per_basis

    # ---------------- H5 pair-level agreement on the shared 300 -------------
    def index_pairs(rows):
        """paper -> (before,after) -> set of bases used on that pair's outcomes"""
        idx = defaultdict(lambda: defaultdict(set))
        for r in rows:
            if r["paper_id"] not in shared:
                continue
            key = (norm_label(r["before_label"]), norm_label(r["after_label"]))
            if key == (None, None):
                continue
            idx[r["paper_id"]][key].add(r["objective_met_basis"] or "None")
        return idx

    gi, ci = index_pairs(gpt), index_pairs(cla)
    both_papers = sorted(set(gi) & set(ci))

    def uses_auth(bases):
        return "author_stated" in bases

    tab = Counter()
    disagreements = []
    for doc in both_papers:
        gk, ck = set(gi[doc]), set(ci[doc])
        for key in gk & ck:
            ga, ca = uses_auth(gi[doc][key]), uses_auth(ci[doc][key])
            tab[(ga, ca)] += 1
            if ga != ca:
                disagreements.append({
                    "paper_id": doc, "before": key[0], "after": key[1],
                    "gpt_author_stated": ga, "claude_author_stated": ca,
                    "gpt_bases": sorted(gi[doc][key]), "claude_bases": sorted(ci[doc][key]),
                })
        tab[("gpt_only_pair", None)] += len(gk - ck)
        tab[(None, "claude_only_pair")] += len(ck - gk)

    both = tab[(True, True)]
    g_only = tab[(True, False)]
    c_only = tab[(False, True)]
    neither = tab[(False, False)]
    n_shared_pairs = both + g_only + c_only + neither
    h5 = {
        "shared300_papers_in_both_cohorts": len(both_papers),
        "pairs_extracted_by_both_engines": n_shared_pairs,
        "pairs_only_in_gpt": tab[("gpt_only_pair", None)],
        "pairs_only_in_claude": tab[(None, "claude_only_pair")],
        "on_pairs_both_extracted": {
            "both_say_author_stated": both,
            "gpt_only_says_author_stated": g_only,
            "claude_only_says_author_stated": c_only,
            "neither": neither,
            "gpt_attribution_rate": (both + g_only) / n_shared_pairs if n_shared_pairs else None,
            "claude_attribution_rate": (both + c_only) / n_shared_pairs if n_shared_pairs else None,
            "agreement_raw": (both + neither) / n_shared_pairs if n_shared_pairs else None,
            "jaccard_of_the_attributed_sets": (
                both / (both + g_only + c_only) if (both + g_only + c_only) else None
            ),
        },
        "interpretation_guard": (
            "Matching by (before_label, after_label) is a LABEL match, not a structural "
            "one. Two engines can write the same pair with different labels and be "
            "counted as separate pairs; that inflates the engine-only counts and is a "
            "floor on agreement, not a measure of disagreement."
        ),
        "disagreement_sample": rng.sample(disagreements, min(40, len(disagreements))),
    }

    out = {
        "date": str(date.today()), "originals_modified": False,
        "arm": "H4 discrimination control + H5 shared-300 pair agreement",
        "H4_discrimination": h4,
        "H5_shared300_pair_agreement": h5,
    }
    with open(os.path.join(args.out, "author_stated_shared300.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps({"H4": h4, "H5": {k: v for k, v in h5.items()
                                       if k != "disagreement_sample"}},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
