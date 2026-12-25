#!/usr/bin/env python3
"""Steps 4-5: analysis A (publication-level paired) and analysis B (identical-pair).

A. PUBLICATION-LEVEL PAIRED. The unit of resampling is the PAPER, not the pair. Both engines
   read the same publication, so the per-paper difference (claude - gpt) is a paired quantity
   and its bootstrap resamples whole papers with replacement -- which is what "clustered by
   paper" means and is the only resampling that respects the fact that pairs inside one paper
   are not independent observations.

B. IDENTICAL-PAIR. Directed pair identity = (paper_id, canonical parent SMILES, canonical
   product SMILES), resolved for BOTH engines by the same answer-key replay and canonicalised
   by RDKit. String equality is NOT used: alias SMILES for the same molecule were found on this
   project before, and a string match understates agreement.

   Four questions are answered SEPARATELY because they are different questions:
     B1 pair selection          -- do the engines pick the same pairs out of the paper?
     B2 parent selection        -- given the same product, do they pick the same parent?
     B3 quantitative agreement  -- on a shared pair, do the measured values agree?
     B4 reasoning availability  -- per component: both / GPT-only / Claude-only / neither.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from common import OUT, shared300_roster  # noqa: E402

COMPONENTS = {
    "objective": lambda r: bool(r["objective_text"]),
    "hypothesis": lambda r: bool(r["hypothesis_text"]),
    "strategy": lambda r: bool(r["strategy_text"]),
    "mechanism": lambda r: bool(r["mechanism_quote"]),
    "quantitative": lambda r: r["n_quant_outcomes"] > 0,
    "pocket_residue": lambda r: r["has_residue"],
    "pocket_interaction": lambda r: r["has_interaction"],
    "pocket_spatial": lambda r: r["has_spatial"],
    "author_stated": lambda r: r["author_stated"],
}

A_METRICS = ("pairs", "pairs_structural", "pairs_quantitative", "episodes",
             "unique_objectives", "unique_hypotheses", "pair_hypothesis_associations",
             "unique_strategies", "pairs_with_mechanism", "pairs_quant_obj_hyp",
             "pairs_quant_obj_hyp_strategy", "pairs_with_residue")


# ---------------------------------------------------------------------------
# A. paired bootstrap, clustered by paper
# ---------------------------------------------------------------------------

def paired_bootstrap(g_pp, c_pp, metric, papers, n=10000, seed=20261224, weights=None):
    docs = list(papers)
    diffs = [c_pp[d][metric] - g_pp[d][metric] for d in docs]
    w = [weights[d] for d in docs] if weights else [1.0] * len(docs)

    def wmean(idx):
        sw = sum(w[i] for i in idx)
        return sum(diffs[i] * w[i] for i in idx) / sw if sw else 0.0

    point = wmean(range(len(docs)))
    rng = random.Random(seed)
    k = len(docs)
    boots = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]   # resample PAPERS, with replacement
        boots.append(wmean(idx))
    boots.sort()
    lo = boots[int(0.025 * n)]
    hi = boots[int(0.975 * n) - 1]
    gm = sum(g_pp[d][metric] * wi for d, wi in zip(docs, w)) / sum(w)
    cm = sum(c_pp[d][metric] * wi for d, wi in zip(docs, w)) / sum(w)
    n_c_gt = sum(1 for d in docs if c_pp[d][metric] > g_pp[d][metric])
    n_g_gt = sum(1 for d in docs if g_pp[d][metric] > c_pp[d][metric])
    return {
        "gpt_mean_per_paper": round(gm, 4),
        "claude_mean_per_paper": round(cm, 4),
        "mean_difference_claude_minus_gpt": round(point, 4),
        "ci95_clustered_by_paper": [round(lo, 4), round(hi, 4)],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "papers_claude_higher": n_c_gt, "papers_gpt_higher": n_g_gt,
        "papers_tied": len(docs) - n_c_gt - n_g_gt,
        "n_papers": len(docs), "n_bootstrap": n,
    }


# ---------------------------------------------------------------------------
# B. identical-pair
# ---------------------------------------------------------------------------

def index_identity(rows):
    """identity -> list of rows. Identity is the DIRECTED canonical structural pair."""
    idx = defaultdict(list)
    for r in rows:
        if r["identity_replay"]:
            idx[r["identity_replay"]].append(r)
    return idx


def best(rows, pred):
    """A paper may carry the same structural pair in more than one episode. A component counts
    as present if ANY of that engine's rows for the identity carries it -- the alternative
    (first row wins) would score an engine absent for information it did record."""
    return any(pred(r) for r in rows)


def values_agree(a_rows, b_rows, rtol=0.05):
    """Do the two engines record the same measurement for the same pair?

    Matched on (endpoint casefolded, units casefolded) first; if no endpoint matches, the
    comparison is reported as endpoint_mismatch rather than as a disagreement, because
    different endpoints are not a contradiction.
    """
    A = {}
    for r in a_rows:
        for o in r["outcomes"]:
            if o["vb"] is None or o["va"] is None:
                continue
            k = (str(o["endpoint"] or "").strip().casefold(),
                 str(o["units"] or "").strip().casefold())
            A.setdefault(k, (o["vb"], o["va"]))
    B = {}
    for r in b_rows:
        for o in r["outcomes"]:
            if o["vb"] is None or o["va"] is None:
                continue
            k = (str(o["endpoint"] or "").strip().casefold(),
                 str(o["units"] or "").strip().casefold())
            B.setdefault(k, (o["vb"], o["va"]))
    if not A or not B:
        return "no_quantitative_outcome_one_side"
    shared = set(A) & set(B)
    if not shared:
        # same pair, both quantitative, but no endpoint+unit string in common
        return "endpoint_or_unit_label_mismatch"
    agree = 0
    for k in shared:
        (ab, aa), (bb, ba) = A[k], B[k]
        ok = (math.isclose(ab, bb, rel_tol=rtol, abs_tol=1e-9)
              and math.isclose(aa, ba, rel_tol=rtol, abs_tol=1e-9))
        agree += int(ok)
    if agree == len(shared):
        return "all_shared_endpoints_agree"
    if agree:
        return "partial_agreement"
    return "shared_endpoint_values_disagree"


def main():
    roster = shared300_roster()
    papers = set(roster)
    g_rows = extract.gpt_pairs(papers)
    c_rows = extract.claude_pairs(papers)

    g_pp = json.load(open(os.path.join(OUT, "shared300_per_paper_gpt.json")))
    c_pp = json.load(open(os.path.join(OUT, "shared300_per_paper_claude.json")))
    common = sorted(set(g_pp) & set(c_pp))
    weights = {d: roster[d]["weight"] for d in common}

    # ---- A ----
    A = {"unweighted_shared300": {}, "weighted_population_estimate": {},
         "by_stratum": {}}
    for m in A_METRICS:
        A["unweighted_shared300"][m] = paired_bootstrap(g_pp, c_pp, m, common)
        A["weighted_population_estimate"][m] = paired_bootstrap(
            g_pp, c_pp, m, common, weights=weights)
    for stratum in ("gpt_double_read", "remaining_production"):
        sub = [d for d in common if roster[d]["stratum"] == stratum]
        A["by_stratum"][stratum] = {
            m: paired_bootstrap(g_pp, c_pp, m, sub) for m in A_METRICS}

    # ---- B ----
    gi, ci = index_identity(g_rows), index_identity(c_rows)
    gkeys, ckeys = set(gi), set(ci)
    both = gkeys & ckeys

    # B1 pair selection, per paper then pooled
    per_paper_j = []
    for d in common:
        gs = {k for k in gkeys if k[0] == d}
        cs = {k for k in ckeys if k[0] == d}
        if not gs and not cs:
            continue
        per_paper_j.append(len(gs & cs) / len(gs | cs) if (gs | cs) else 0.0)
    B1 = {
        "definition": "directed (paper, canonical parent, canonical product)",
        "gpt_resolved_identities": len(gkeys),
        "claude_resolved_identities": len(ckeys),
        "both": len(both), "gpt_only": len(gkeys - ckeys), "claude_only": len(ckeys - gkeys),
        "jaccard_pooled": round(len(both) / len(gkeys | ckeys), 4) if (gkeys | ckeys) else None,
        "jaccard_mean_per_paper": round(sum(per_paper_j) / len(per_paper_j), 4) if per_paper_j else None,
        "n_papers_with_any_resolved_pair": len(per_paper_j),
        "note": ("Pairs whose labels do not resolve to a structure are EXCLUDED from B by "
                 "construction (no identity to match on): "
                 f"gpt {sum(1 for r in g_rows if not r['resolved_replay'])}, "
                 f"claude {sum(1 for r in c_rows if not r['resolved_replay'])}. "
                 "They are counted in the metric table, not here."),
    }

    # B2 parent selection: same (paper, product), compare chosen parents
    def by_product(idx):
        m = defaultdict(set)
        for (doc, par, prod) in idx:
            m[(doc, prod)].add(par)
        return m
    gp, cp = by_product(gi), by_product(ci)
    shared_products = set(gp) & set(cp)
    same_parent = sum(1 for k in shared_products if gp[k] == cp[k])
    overlap_parent = sum(1 for k in shared_products if gp[k] & cp[k])
    B2 = {
        "shared_products": len(shared_products),
        "identical_parent_set": same_parent,
        "at_least_one_parent_in_common": overlap_parent,
        "disjoint_parent_sets": len(shared_products) - overlap_parent,
        "rate_identical_parent_set": round(same_parent / len(shared_products), 4) if shared_products else None,
        "rate_any_parent_in_common": round(overlap_parent / len(shared_products), 4) if shared_products else None,
        "note": ("A product may legitimately carry more than one parent (a paper can compare it "
                 "against two analogues), so the set comparison is reported alongside the "
                 "any-overlap rate rather than collapsed into one number."),
    }

    # B3 quantitative agreement on shared pairs
    vb = Counter(values_agree(gi[k], ci[k]) for k in both)
    comparable = sum(v for k, v in vb.items() if k in (
        "all_shared_endpoints_agree", "partial_agreement", "shared_endpoint_values_disagree"))
    B3 = {
        "shared_pairs_evaluated": len(both),
        "verdicts": dict(vb.most_common()),
        "comparable_pairs": comparable,
        "agreement_rate_among_comparable": round(
            vb["all_shared_endpoints_agree"] / comparable, 4) if comparable else None,
        "tolerance": "relative 5% on both value_before and value_after",
    }

    # B3b: is the endpoint mismatch a VOCABULARY difference or a MEASUREMENT difference?
    # B3 can only compare pairs whose (endpoint, units) strings coincide. If the engines
    # measured the same thing but named it differently, their numeric value tuples will still
    # coincide; if they measured different things, they will not. Comparing value tuples with
    # the endpoint label IGNORED separates the two, and is reported separately because it is a
    # weaker test (two endpoints can coincidentally share a value).
    def value_tuples(rows):
        out = set()
        for r in rows:
            for o in r["outcomes"]:
                if o["vb"] is not None and o["va"] is not None:
                    out.add((round(o["vb"], 6), round(o["va"], 6)))
        return out

    b3b = Counter()
    unit_only = Counter()
    for k in both:
        # NB: do NOT name these A/B -- `A` is analysis A's result dict in this scope, and an
        # earlier revision silently replaced the whole of analysis A with a set of value tuples.
        gvals, cvals = value_tuples(gi[k]), value_tuples(ci[k])
        if not gvals or not cvals:
            b3b["no_quantitative_outcome_one_side"] += 1
        elif gvals & cvals:
            b3b["identical_value_tuple_present_on_both"] += 1
        else:
            b3b["no_value_tuple_in_common"] += 1
        # units-only match, endpoint text ignored
        ua = {str(o["units"] or "").strip().casefold() for r in gi[k] for o in r["outcomes"]}
        ub = {str(o["units"] or "").strip().casefold() for r in ci[k] for o in r["outcomes"]}
        unit_only["units_in_common" if (ua & ub - {""}) else "no_unit_in_common"] += 1
    B3["B3b_endpoint_label_ignored"] = {
        "question": ("On shared pairs, do the engines record the same NUMBERS even when they "
                     "name the endpoint differently?"),
        "verdicts": dict(b3b.most_common()),
        "share_with_a_common_value_tuple": round(
            b3b["identical_value_tuple_present_on_both"]
            / max(1, b3b["identical_value_tuple_present_on_both"] + b3b["no_value_tuple_in_common"]), 4),
        "units_string_overlap": dict(unit_only.most_common()),
        "caveat": ("A shared value tuple is weaker evidence than a shared (endpoint, units) "
                   "match: two distinct endpoints can carry the same number. Reported as a "
                   "bound on how much of the B3 mismatch is vocabulary, not as an agreement rate."),
    }

    # B4 reasoning availability, four cells per component
    B4 = {}
    for name, pred in COMPONENTS.items():
        c4 = Counter()
        for k in both:
            gb, cb = best(gi[k], pred), best(ci[k], pred)
            c4["both" if (gb and cb) else "gpt_only" if gb else "claude_only" if cb else "neither"] += 1
        n = sum(c4.values())
        pos_g, pos_c = c4["both"] + c4["gpt_only"], c4["both"] + c4["claude_only"]
        disagree = c4["gpt_only"] + c4["claude_only"]
        B4[name] = {
            "n_shared_pairs": n,
            "both": c4["both"], "gpt_only": c4["gpt_only"],
            "claude_only": c4["claude_only"], "neither": c4["neither"],
            "gpt_rate": round(pos_g / n, 4) if n else None,
            "claude_rate": round(pos_c / n, 4) if n else None,
            "raw_agreement": round((c4["both"] + c4["neither"]) / n, 4) if n else None,
            "jaccard_of_positive_sets": round(
                c4["both"] / (c4["both"] + disagree), 4) if (c4["both"] + disagree) else None,
            "agreement_carried_by_neither_cell": round(
                c4["neither"] / (c4["both"] + c4["neither"]), 4) if (c4["both"] + c4["neither"]) else None,
        }

    out = {
        "date": "2026-12-24",
        "workstream": "W3 shared-300 controlled comparison, steps 4-5",
        "population": {"papers_compared": len(common),
                       "gpt_pairs": len(g_rows), "claude_pairs": len(c_rows)},
        "analysis_A_publication_level_paired": A,
        "analysis_B_identical_pair": {"B1_pair_selection": B1, "B2_parent_selection": B2,
                                      "B3_quantitative_agreement": B3,
                                      "B4_reasoning_availability": B4},
        "command": ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
                    "run_analyses_ab.py"),
    }
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_analyses_ab.json")

    def sanitize(o, path="$"):
        """Sets and tuple keys are not JSON-serialisable. Convert, and SAY WHERE, so a silent
        shape surprise in a nested count never becomes a silently-missing section."""
        if isinstance(o, dict):
            return {str(k): sanitize(v, f"{path}.{k}") for k, v in o.items()}
        if isinstance(o, (set, frozenset)):
            print(f"  [sanitize] set at {path} -> sorted list", file=sys.stderr)
            return sorted(str(x) for x in o)
        if isinstance(o, (list, tuple)):
            return [sanitize(v, f"{path}[{i}]") for i, v in enumerate(o)]
        return o

    with open(p, "w") as fh:
        json.dump(sanitize(out), fh, indent=1)
    print("=== A (unweighted, shared 300) ===")
    for m in A_METRICS:
        a = A["unweighted_shared300"][m]
        print(f"  {m:32s} gpt={a['gpt_mean_per_paper']:8.3f} cla={a['claude_mean_per_paper']:8.3f} "
              f"diff={a['mean_difference_claude_minus_gpt']:+8.3f} "
              f"CI[{a['ci95_clustered_by_paper'][0]:+.3f},{a['ci95_clustered_by_paper'][1]:+.3f}] "
              f"{'*' if a['excludes_zero'] else ' '}")
    print("\n=== B1 ===", json.dumps(B1, indent=1))
    print("=== B2 ===", json.dumps(B2, indent=1))
    print("=== B3 ===", json.dumps(B3, indent=1))
    print("=== B4 ===")
    for k, v in B4.items():
        print(f"  {k:20s} both={v['both']:5d} gpt_only={v['gpt_only']:5d} "
              f"claude_only={v['claude_only']:5d} neither={v['neither']:5d} "
              f"J={v['jaccard_of_positive_sets']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
