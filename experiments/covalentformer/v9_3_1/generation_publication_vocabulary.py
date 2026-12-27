#!/usr/bin/env python3
"""Does the model's GENERATED vocabulary carry the held-out publication's identity?

The 85.7x finding is on the SOURCE vocabulary: it shows the training targets' wording carries
publication identity, and NOT that the model learned it. That has to be measured on outputs, which is
what this does. Implemented against PUBLICATION_VOCABULARY_EXPERIMENT_SCOPE.md, frozen before the
numbers existed.

TWO DISTANCES per generated rationale on a held-out query, Jaccard over the token policy already in
use (lowercased alphabetic runs >= 3):

    A  to the reference reasoning of ITS OWN held-out publication
    B  to its nearest TRAINING text

    IF IT MEMORISED PUBLICATION VOCABULARY   A >> its own shuffled null
    IF IT REPRODUCES TRAINING PHRASING       B >> A, and A ~ null

THE NULL IS THE WHOLE INSTRUMENT: a DERANGEMENT of the publication assignment, not a resample --
fixed points would leave rationales matched to their own publication while being counted as the null,
diluting it toward the real condition.

THE LIMIT TRAVELS IN THE ARTIFACT, not in a message: this CANNOT separate "learned publication
identity" from "inferred it from the molecule". A model reasoning correctly about a congeneric series
would also match that series' vocabulary. The within-paper chemistry instrument (+0.0199) is the
companion measurement, not a substitute.
"""
import argparse
import importlib.util
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

_spec = importlib.util.spec_from_file_location(
    "reasoning_consistency", os.path.join(HERE, "reasoning_consistency.py"))
_rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rc)

_sspec = importlib.util.spec_from_file_location(
    "reasoning_specificity", os.path.join(HERE, "reasoning_specificity.py"))
_rs = importlib.util.module_from_spec(_sspec)
_sspec.loader.exec_module(_rs)

#: Shared with the specificity sweep. A FALLBACK here would be the worst kind of defect: if the
#: helper could not be found, an empty unit list reports every arm INELIG -- a manufactured verdict
#: in the exact cell this measurement exists to fill. So it REFUSES instead.
for _need in ("generation_units",):
    if not hasattr(_rs, _need):
        raise SystemExit(f"REFUSED: reasoning_specificity has no {_need!r}. Falling back would make "
                         f"every arm report INELIG, which is a manufactured verdict rather than a "
                         f"measurement.")
import re as _re
_TOK = _re.compile(r"[a-z]{3,}")


def TOKENS(t):
    return set(_TOK.findall((t or "").lower()))

SEED = 20261227


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def derange(keys, rng):
    """A DERANGEMENT, not a resample: no key keeps its own value. A fixed point would leave a
    rationale matched to its own publication while being counted as the null."""
    keys = list(keys)
    if len(keys) < 2:
        return None
    for _ in range(2000):
        shuf = keys[:]
        rng.shuffle(shuf)
        if all(a != b for a, b in zip(keys, shuf)):
            return dict(zip(keys, shuf))
    rot = keys[1:] + keys[:1]                                           # guaranteed derangement
    return dict(zip(keys, rot))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=PANEL")
    ap.add_argument("--panel", required=True, help="E2Dev scoring panel: reference reasoning + paper_id")
    ap.add_argument("--training", required=True)
    ap.add_argument("--restrict-to", help="frozen query panel")
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    ref_by_paper, paper_of = {}, {}
    for q, v in panel.items():
        pid = v.get("paper_id")
        rz = v.get("reasoning") or {}
        txt = ((rz.get("hypothesis") or "") + " " + (rz.get("strategy") or "")).strip()
        if pid:
            paper_of[q] = pid
            if txt:
                ref_by_paper.setdefault(pid, set()).update(TOKENS(txt))
    if not ref_by_paper:
        raise SystemExit("REFUSED: the panel yielded no reference reasoning. An absent reference is "
                         "not a null result -- check that reasoning is nested under `reasoning`.")

    train_tok = []
    for line in open(a.training):
        if not line.strip():
            continue
        r = json.loads(line)
        t = ((r.get("hypothesis") or "") + " " + (r.get("strategy") or "")).strip()
        if t:
            train_tok.append(TOKENS(t))
    if not train_tok:
        raise SystemExit("REFUSED: no training reasoning text was read.")

    restrict = None
    if a.restrict_to:
        restrict = set(json.load(open(a.restrict_to))["query_ids"])

    out = {"seed": SEED, "n_null_derangements": a.n_null,
           "token_policy": "lowercased alphabetic runs >= 3, Jaccard",
           "n_training_texts": len(train_tok), "n_papers_with_reference_reasoning": len(ref_by_paper),
           "restrict_to": a.restrict_to,
           "THE_LIMIT": ("This CANNOT separate 'learned publication identity' from 'inferred it from "
                         "the molecule'. A model reasoning correctly about a congeneric series would "
                         "also match that series' vocabulary. The within-paper chemistry instrument "
                         "(+0.0199, 41 of 46 queries) is the COMPANION measurement, not a substitute."),
           "null_is_a_derangement_not_a_resample": True,
           "no_significance_test": ("each text appears in many pairs, so a p-value would be "
                                    "manufactured; distributions and the null are reported instead"),
           "NOT_THE_SAME_SCALE_AS_THE_85_7x_SOURCE_FIGURE": (
               "The source finding is a NEAREST-NEIGHBOUR AGREEMENT RATE against a base rate (a text's "
               "most similar OTHER text is same-publication 5.4%% of the time against a 0.062%% base). "
               "The ratio here is a MEDIAN JACCARD against a deranged null. They answer the same "
               "question and are different quantities on different scales, so 85.7x and this figure "
               "must never be subtracted, divided or plotted on one axis. This project has already "
               "had to disown one numerical coincidence (an 85.7x LIFT read as an 85.4%% SHARE)."),
           "resolution_rule": ("an effect smaller than the null's OWN spread across derangements is "
                               "not resolvable, however far it is from the null's centre"),
           "arms": {}}

    for spec in a.arm:
        label, _, path = spec.partition("=")
        rows = json.load(open(path))
        rows = rows.get("rows", rows) if isinstance(rows, dict) else rows
        # The arm's OWN unit: plans for a chain, attempts otherwise. Shared with the specificity
        # sweep rather than reimplemented, so a unit fix cannot reach one metric and miss the other.
        pairs = _rs.generation_units(rows)
        units = []                       # (query_id, paper_id, token_set)
        dropped_no_paper = 0
        for q, txt in pairs:
            if restrict is not None and q not in restrict:
                continue
            pid = paper_of.get(q)
            if not pid or pid not in ref_by_paper:
                dropped_no_paper += 1
                continue
            tk = TOKENS(txt)
            if tk:
                units.append((q, pid, tk))
        if not units:
            out["arms"][label] = {
                "verdict": "INELIG",
                "why": ("this arm emits no reasoning on this panel, so publication vocabulary is "
                        "structurally unmeasurable. INELIG, never 0 -- a zero here would read as "
                        "perfect independence from the publication."),
                "n_units": 0}
            continue

        A = [jac(tk, ref_by_paper[pid]) for _, pid, tk in units]
        B = [max(jac(tk, t) for t in train_tok) for _, _, tk in units]

        rng = random.Random(SEED)
        papers = sorted({pid for _, pid, _ in units})
        null_meds = []
        for _ in range(a.n_null):
            m = derange(papers, rng)
            if m is None:
                break
            null_meds.append(statistics.median(
                [jac(tk, ref_by_paper[m[pid]]) for _, pid, tk in units]))

        medA = statistics.median(A)
        medB = statistics.median(B)
        medN = statistics.median(null_meds) if null_meds else None

        if medN is None:
            verdict, why = "not_examinable", ("fewer than two publications, so no derangement "
                                              "exists and the null cannot be formed")
        elif abs(medA - medN) < 1e-9:
            verdict, why = "not_examinable", ("the real pairing and its shuffled null COINCIDE, so "
                                              "the measure has no resolution here; A must not be "
                                              "read as a low number")
        elif medA > medN:
            verdict, why = "A_above_null", ("generated vocabulary is closer to its OWN held-out "
                                            "publication than to a shuffled one")
        else:
            verdict, why = "A_at_or_below_null", ("no evidence that generated vocabulary carries the "
                                                  "held-out publication's identity")

        out["arms"][label] = {
            "verdict": verdict, "why": why, "n_units": len(units),
            "n_queries": len({q for q, _, _ in units}), "n_papers": len(papers),
            "units_dropped_no_paper_or_no_reference": dropped_no_paper,
            "A_to_own_publication": {"median": round(medA, 4),
                                     "p90": round(statistics.quantiles(A, n=10)[-1], 4) if len(A) > 9 else None},
            "A_shuffled_null": {"median_of_medians": round(medN, 4) if medN is not None else None,
                                "n_derangements": len(null_meds),
                                "spread": [round(min(null_meds), 4), round(max(null_meds), 4)] if null_meds else None},
            "B_to_nearest_training_text": {"median": round(medB, 4)},
            "A_minus_null": round(medA - medN, 4) if medN is not None else None,
            "A_over_null": round(medA / medN, 3) if medN else None,
            "B_minus_A": round(medB - medA, 4),
            "B_over_A": round(medB / medA, 3) if medA else None,
            "effect_exceeds_the_nulls_OWN_spread": (
                (abs(medA - medN) > (max(null_meds) - min(null_meds))) if null_meds else None),
            "nulls_own_spread": round(max(null_meds) - min(null_meds), 4) if null_meds else None,
        }

    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    w = sys.stdout.write
    w("\nGENERATED PUBLICATION VOCABULARY -- A vs its own DERANGED null, and B to training\n")
    w(f"  {'arm':10s} {'units':>7s} {'A_own':>8s} {'A_null':>8s} {'A-null':>8s} {'B_train':>8s} "
      f"{'B-A':>8s}  verdict\n")
    for lab, v in out["arms"].items():
        if v["verdict"] == "INELIG":
            w(f"  {lab:10s} {'--':>7s} {'INELIG':>8s} {'--':>8s} {'--':>8s} {'--':>8s} {'--':>8s}  "
              f"{v['why'][:48]}\n")
            continue
        w(f"  {lab:10s} {v['n_units']:7d} {v['A_to_own_publication']['median']:8.4f} "
          f"{v['A_shuffled_null']['median_of_medians']:8.4f} {v['A_minus_null']:+8.4f} "
          f"{v['B_to_nearest_training_text']['median']:8.4f} {v['B_minus_A']:+8.4f}  {v['verdict']}\n")
    w(f"\n  LIMIT: {out['THE_LIMIT'][:150]}...\n  wrote {a.out}\n")


if __name__ == "__main__":
    main()
