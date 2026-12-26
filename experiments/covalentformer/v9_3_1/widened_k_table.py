#!/usr/bin/env python
"""Widened-K paired comparison, scaffold retention and diversity, with populations stated.

Every paired row carries ``n_paired`` and the ``excluded_*`` counts, because a p-value without
them is a test whose population has not been stated. That is not an annotation on this table; it
is the format. Queries where either arm produced NO molecule are excluded from the paired test
and counted, rather than scored 0.0 and read as maximal dissimilarity -- charging silence as
maximal dissimilarity inflates the effect size of whichever arm did produce something, and the
inflation scales with how often the other arm was silent (measured: M1 vs M0-HSY under the
contract policy fell from +0.1462 at n=46 to +0.0784 at n=35).

Two further columns the MaxTan median cannot supply:

* **scaffold retention** -- share of accepted molecules whose Bemis-Murcko scaffold equals the
  parent's. An arm that edits only decorations retains ~1.0; an arm that returns the parent also
  retains 1.0, so this column is read WITH the parent-copy rate, never alone.
* **internal diversity** -- mean pairwise Tanimoto DISTANCE within U_K. An arm that collapses to
  a few molecules scores low however many attempts it spent.

Policy is named in every row. `eval_strict` is deliberately absent: see DEMOTED_PARSER below.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import statistics
import sys

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from sarsmith_eval.baselines.lm.parsing import parse_generation          # noqa: E402
from sarsmith_eval.scoring.maxtan import max_tan_at_k, paired_measured   # noqa: E402
from sarsmith_eval.scoring.metrics import AttemptStream, unique_non_parent  # noqa: E402

# `eval_strict` reads a TEXT marker of the LM-baseline format and never looks at the <product>
# tag, so it returns ~0 for ANY tag-contract arm whatever that arm does. M1 emits a correctly
# closed <product> on 2300 of 2300 attempts and still scores 0 under it. A metric that a
# 100%-compliant arm fails is not a strict metric, it is the wrong instrument, and its zero
# carries no information about the arm. Retained as a diagnostic for LM baselines only.
DEMOTED_PARSER = "eval_strict"

KS = (1, 5, 10, 25, 50)


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def scaffold(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def fp(s):
    m = Chem.MolFromSmiles(s)
    return Chem.RDKFingerprint(m) if m else None


def extract(attempt, policy):
    """Contract = the inference parser's own verdict. Permissive = sole-candidate recovery."""
    if policy == "contract":
        if attempt.get("status") != "ok":
            return ""
        return canon(attempt.get("product_canonical") or attempt.get("product_raw") or "") or ""
    p = parse_generation(str(attempt.get("raw_text") or ""), allow_tier3=True)
    return canon(p.smiles or "") or ""


def internal_diversity(mols):
    """Mean pairwise Tanimoto DISTANCE. Undefined below two molecules -- None, not 0.0."""
    fps = [f for f in (fp(m) for m in mols) if f is not None]
    if len(fps) < 2:
        return None
    sims = [DataStructs.TanimotoSimilarity(a, b) for a, b in itertools.combinations(fps, 2)]
    return 1.0 - (sum(sims) / len(sims))


def load_rows(paths):
    rows = []
    for pat in paths:
        hits = sorted(glob.glob(pat))
        if not hits:
            raise SystemExit("REFUSED: pattern matched no file: %s" % pat)
        for h in hits:
            rows.extend(json.load(open(h))["rows"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--arm", action="append", required=True,
                    metavar="LABEL=GLOB", help="repeatable; LABEL=path-or-glob")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    inputs = {r["join_keys"]["query_id"]: r["inputs"]["parent_smiles"] for r in panel}
    so = json.load(open(a.scoring_only))
    refs = {q: sorted({s for s in v["direct"]}) for q, v in so.items()}

    arms = {}
    for spec in a.arm:
        label, _, pat = spec.partition("=")
        arms[label] = load_rows([pat])

    # ---- the common completed set, stated rather than assumed ------------------------------
    sets = {k: {r["query_id"] for r in v} for k, v in arms.items()}
    common = sorted(set.intersection(*sets.values()))
    print("=== query coverage (a comparison's scope is part of its result) ===")
    for k, s in sets.items():
        print("   %-22s %d queries" % (k, len(s)))
    print("   COMMON to all arms     %d" % len(common))
    print()

    out = {"common_queries": common, "n_common": len(common),
           "demoted_parser": DEMOTED_PARSER, "ks": list(KS), "arms": {}, "paired": []}

    results = {}
    for policy in ("contract", "permissive"):
        for label, rows in arms.items():
            per_k = {}
            for K in KS:
                rs = []
                for r in rows:
                    if r["query_id"] not in common:
                        continue
                    st = AttemptStream(query_id=r["query_id"],
                                       parent_smiles=inputs[r["query_id"]],
                                       attempts=[extract(x, policy) for x in r["attempts"]])
                    rs.append(max_tan_at_k(st, refs[r["query_id"]], K))
                per_k[K] = rs
            results[(label, policy)] = per_k

    # ---- per-arm descriptive columns at K=50 ----------------------------------------------
    print("=== per-arm, K=50, common set (%d queries) ===" % len(common))
    print()
    print("%-22s %-11s %7s %8s %9s %10s %9s" % (
        "arm", "policy", "n_mols", "par.copy", "scaf.ret", "int.divers", "U_K med"))
    print("-" * 84)
    for policy in ("contract", "permissive"):
        for label, rows in arms.items():
            mols, copies, retained, uks, divs = [], 0, 0, [], []
            for r in rows:
                if r["query_id"] not in common:
                    continue
                par = canon(inputs[r["query_id"]])
                ps = scaffold(par) if par else None
                st = AttemptStream(query_id=r["query_id"], parent_smiles=inputs[r["query_id"]],
                                   attempts=[extract(x, policy) for x in r["attempts"]])
                u_k, _, n_par, _ = unique_non_parent(st, 50)
                uks.append(len(u_k))
                copies += n_par
                for g in u_k:
                    mols.append(g)
                    if ps is not None and scaffold(g) == ps:
                        retained += 1
                d = internal_diversity(u_k)
                if d is not None:
                    divs.append(d)
            n = len(mols)
            ret = ("%.3f" % (retained / n)) if n else "n/a"
            dv = ("%.3f" % statistics.mean(divs)) if divs else "n/a"
            print("%-22s %-11s %7d %8d %9s %10s %9d" % (
                label, policy, n, copies, ret, dv,
                statistics.median(uks) if uks else 0))
            out["arms"]["%s|%s" % (label, policy)] = {
                "n_molecules": n, "parent_copies": copies,
                "scaffold_retention": (retained / n) if n else None,
                "internal_diversity": statistics.mean(divs) if divs else None,
                "u_k_median": statistics.median(uks) if uks else 0,
                "note_retention": ("read WITH parent_copies: returning the parent also "
                                   "retains the scaffold"),
            }
    print()

    # ---- widened-K paired, populations in every row ---------------------------------------
    labels = list(arms)
    pairs = [(labels[0], b) for b in labels[1:]]
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    print("=== widened-K paired, population in EVERY row ===")
    print()
    print("%-11s %-26s %3s %7s %7s %11s %9s %9s" % (
        "policy", "contrast", "K", "n_pair", "excl_a", "excl_b_none", "med diff", "p"))
    print("-" * 92)
    for policy in ("contract", "permissive"):
        for x, y in pairs:
            for K in KS:
                pm = paired_measured(results[(x, policy)][K], results[(y, policy)][K])
                row = {"policy": policy, "contrast": "%s vs %s" % (x, y), "k": K,
                       "n_paired": pm["n_paired"],
                       "excluded_a_produced_nothing": pm["excluded_a_produced_nothing"],
                       "excluded_b_produced_nothing": pm["excluded_b_produced_nothing"],
                       "excluded_na": pm["excluded_na"]}
                if pm["n_paired"] == 0:
                    row.update(median_diff=None, p=None, verdict="NO POPULATION")
                    print("%-11s %-26s %3d %7d %7d %11d %9s %9s" % (
                        policy, "%s vs %s" % (x, y), K, 0,
                        pm["excluded_a_produced_nothing"],
                        pm["excluded_b_produced_nothing"], "--", "NO POPULATION"))
                else:
                    d = [u - v for u, v in zip(pm["a_values"], pm["b_values"])]
                    p = (wilcoxon(pm["a_values"], pm["b_values"]).pvalue
                         if wilcoxon and any(v != 0 for v in d) else None)
                    row.update(median_diff=statistics.median(d), p=p,
                               wins=sum(1 for v in d if v > 0),
                               losses=sum(1 for v in d if v < 0),
                               ties=sum(1 for v in d if v == 0))
                    # Significance is NOT marked here: a bare p<0.05 asterisk over a widened-K
                    # grid marks chance hits. Marking happens after the grid, against a
                    # family-wise threshold computed from the tests actually performed.
                    print("%-11s %-26s %3d %7d %7d %11d %+9.4f %9s" % (
                        policy, "%s vs %s" % (x, y), K, pm["n_paired"],
                        pm["excluded_a_produced_nothing"],
                        pm["excluded_b_produced_nothing"], statistics.median(d),
                        ("%.4f" % p) if p is not None else "n/a"))
                out["paired"].append(row)
            print()

    # ---- multiple comparisons: the grid IS a family -----------------------------------
    tested = [r for r in out["paired"] if r.get("p") is not None]
    n_tests = len(tested)
    alpha_all = 0.05 / n_tests if n_tests else None
    alpha_fam = 0.05 / len(KS)
    print("=== multiple comparisons (a widened-K grid is a FAMILY of tests) ===")
    print("   rows printed                 %d" % len(out["paired"]))
    print("   rows with NO population      %d" % sum(1 for r in out["paired"]
                                                     if r["n_paired"] == 0))
    print("   tests actually performed     %d" % n_tests)
    print("   Bonferroni, all tests        alpha = %.4f" % alpha_all)
    print("   Bonferroni, one 5-K family   alpha = %.4f" % alpha_fam)
    print("   expected nominal hits at .05 %.2f   <- compare to the count below" %
          (0.05 * n_tests))
    print()
    nominal = [r for r in tested if r["p"] < 0.05]
    print("   nominally significant at .05: %d" % len(nominal))
    for r in nominal:
        verdict = ("SURVIVES Bonferroni" if r["p"] < alpha_all
                   else "FAILS Bonferroni -- do not mark")
        r["survives_bonferroni_all_tests"] = bool(r["p"] < alpha_all)
        print("      %-11s %-30s K=%-3d p=%.4f n=%-3d %s" % (
            r["policy"], r["contrast"], r["k"], r["p"], r["n_paired"], verdict))
    for r in tested:
        r.setdefault("survives_bonferroni_all_tests", bool(r["p"] < alpha_all))
    out["multiple_comparisons"] = {
        "n_tests_performed": n_tests, "alpha_bonferroni_all": alpha_all,
        "alpha_bonferroni_one_k_family": alpha_fam,
        "expected_nominal_hits_at_0.05": 0.05 * n_tests,
        "n_nominally_significant": len(nominal),
        "note": ("A bare p<0.05 asterisk over this grid marks chance hits: with %d tests the "
                 "expectation is %.2f nominal hits. Significance is marked only against the "
                 "family-wise threshold." % (n_tests, 0.05 * n_tests)),
    }
    print()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
