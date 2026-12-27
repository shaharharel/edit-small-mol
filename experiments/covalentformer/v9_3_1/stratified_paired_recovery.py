#!/usr/bin/env python3
"""Stratified recovery with EXPLICIT multi-reference handling and paper-clustered intervals.

STRATA ARE DECLARED BEFORE ANY RESULT IS READ, and printed in the header. Stratum boundaries are
a free parameter of exactly the kind the undeclared-fingerprint episode showed can reverse a
conclusion rather than move a decimal, so they are fixed here in source and echoed at runtime.

MULTI-REFERENCE HANDLING -- 185 of 381 E2Dev queries carry more than one direct reference (max
54), so this is half the panel and not an edge case. A closest-reference rule would silently
convert a MIXED query into whichever kind its nearest reference happens to be. Instead:

    strata are defined on REFERENCES
    a query is SCORED in stratum S iff the arm recovered >= 1 reference that lies in S
    the DENOMINATOR of S is the queries holding >= 1 reference in S

That is well defined for every query whatever its composition, never collapses a query to one
reference, and cannot credit a recovery in stratum S to a reference outside it. Query COMPOSITION
(all-in / mixed) is reported beside every stratum, because query-level composition and
reference-level recovery are different quantities and both are needed.

EQUAL QUERY WEIGHTING by construction: each query contributes one indicator per stratum, so a
publication carrying 54 references cannot outweigh 54 publications carrying one.

Resample unit for every interval is the PUBLICATION: E2Dev's 381 queries sit on 124 papers at up
to 19 each, so a query-level bootstrap would treat 19 queries from one paper as independent.
"""
import argparse
import collections
import json
import random

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"

#: Declared before any result is read. Each maps a (parent, reference) pair to a stratum label.
STRATA_DECLARED = """
  scaffold        retained        reference shares the parent's Murcko scaffold
                  changed         it does not
  mmp             mmp_like        Tanimoto >= 0.6 AND |d_heavy| <= 8
                  not_mmp_like    otherwise
  growth          grow            d_heavy > 0        (signed, not absolute)
                  isosteric       d_heavy == 0
                  shrink          d_heavy < 0
  heavy_change    dHeavy_0        |d_heavy| == 0
                  dHeavy_1-2      1-2
                  dHeavy_3-5      3-5
                  dHeavy_6+       >= 6
  similarity      sim<0.4 / sim_0.4-0.6 / sim_0.6-0.8 / sim>=0.8
"""


def mol(s):
    return Chem.MolFromSmiles(str(s)) if s else None


def canon(s):
    m = mol(s)
    return Chem.MolToSmiles(m) if m else None


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)


def scaf(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def strata_of(pm, rm):
    """Every stratum label this (parent, reference) pair belongs to. None if unmeasurable."""
    if pm is None or rm is None:
        return None
    t = DataStructs.TanimotoSimilarity(fp(pm), fp(rm))
    dh = rm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms()
    out = []
    out.append("retained" if scaf(rm) == scaf(pm) else "changed")
    out.append("mmp_like" if (t >= 0.6 and abs(dh) <= 8) else "not_mmp_like")
    out.append("grow" if dh > 0 else ("isosteric" if dh == 0 else "shrink"))
    a = abs(dh)
    out.append("dHeavy_0" if a == 0 else "dHeavy_1-2" if a <= 2 else "dHeavy_3-5" if a <= 5 else "dHeavy_6+")
    out.append("sim<0.4" if t < 0.4 else "sim_0.4-0.6" if t < 0.6 else "sim_0.6-0.8" if t < 0.8 else "sim>=0.8")
    return out


ORDER = ["retained", "changed", "mmp_like", "not_mmp_like", "grow", "isosteric", "shrink",
         "dHeavy_0", "dHeavy_1-2", "dHeavy_3-5", "dHeavy_6+",
         "sim<0.4", "sim_0.4-0.6", "sim_0.6-0.8", "sim>=0.8"]


def load(path):
    """Load one arm's stream, keyed by query, attempts in order.

    REFUSES a multi-arm file given without a method selector. `e1dev_rules/predictions.jsonl`
    holds frequent_edit AND random_edit concatenated -- 4,600 rows over 46 queries -- so a loader
    keyed only on query_id appends both and `[:K]` slices ACROSS the arm boundary, producing a
    stream that is NEITHER arm under one arm's name. That defect shipped once and survived two
    commits BECAUSE its headline matched the reviewer's figure at K=50 by coincidence. Pass
    `path#method_id` to select.
    """
    sel = None
    if "#" in path:
        path, sel = path.rsplit("#", 1)
    out = collections.defaultdict(list)
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        methods = {r.get("method_id") for r in rows if r.get("method_id") is not None}
        if sel is None and len(methods) > 1:
            raise SystemExit(
                "REFUSED: %s holds %d method_ids %s and no selector was given; a query-keyed "
                "append would blend them into a stream that is neither arm. Pass path#method_id."
                % (path, len(methods), sorted(methods)))
        if sel is not None:
            if sel not in methods:
                raise SystemExit("REFUSED: method_id %r absent from %s; present: %s"
                                 % (sel, path, sorted(methods)))
            rows = [r for r in rows if r.get("method_id") == sel]
        for r in rows:
            out[r["query_id"]].append(r.get("product_smiles_raw") or r.get("product_canonical"))
    else:
        for r in json.load(open(path))["rows"]:
            for a in r.get("attempts", []):
                out[r["query_id"]].append(a.get("product_canonical") or a.get("product_raw"))
    return out


def clustered_ci(paper_of, qs, diff, seeds=10000, seed=20261227):
    """Paired difference, bootstrap resampling PUBLICATIONS."""
    bypap = collections.defaultdict(list)
    for q in qs:
        bypap[paper_of.get(q, q)].append(diff[q])
    paps = sorted(bypap)
    if not paps:
        return None
    point = sum(sum(bypap[p]) for p in paps) / sum(len(bypap[p]) for p in paps)
    rng = random.Random(seed)
    boots = []
    for _ in range(seeds):
        pick = [bypap[paps[rng.randrange(len(paps))]] for _ in paps]
        tot = sum(len(v) for v in pick)
        if tot:
            boots.append(sum(sum(v) for v in pick) / tot)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return {"point": point, "lo": lo, "hi": hi, "n_papers": len(paps), "n_queries": len(qs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--ks", default="1,5,10")
    ap.add_argument("--pairs", action="append", default=[], help="A:B paired contrasts at K=10")
    ap.add_argument("--out")
    a = ap.parse_args()

    ks = [int(x) for x in a.ks.split(",")]
    panel = json.load(open(a.panel))
    paper_of = {q: v.get("paper_id") for q, v in panel.items()}

    print("=" * 100)
    print("STRATIFIED PAIRED RECOVERY -- %s" % a.panel_name)
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAFFOLD_POLICY)
    print("   STRATA, DECLARED IN SOURCE BEFORE ANY RESULT WAS READ:")
    print(STRATA_DECLARED.rstrip())
    print("   Strata are on REFERENCES. A query is SCORED in S iff the arm recovered >= 1")
    print("   reference lying in S; the DENOMINATOR of S is queries holding >= 1 reference in S.")
    print("   Equal query weighting; resample unit for intervals is the PUBLICATION.")
    print("=" * 100)

    # reference-level strata membership, per query
    qstrata = {}            # query -> stratum -> set of canonical refs in it
    unmeasurable = 0
    for q, v in panel.items():
        pm = mol(v["parent_smiles"])
        d = collections.defaultdict(set)
        for r in v["direct"]:
            rm = mol(r)
            labs = strata_of(pm, rm)
            if labs is None:
                unmeasurable += 1
                continue
            c = Chem.MolToSmiles(rm)
            for L in labs:
                d[L].add(c)
        qstrata[q] = d

    print()
    print("   references unmeasurable (unparseable parent or reference): %d" % unmeasurable)
    nmulti = sum(1 for v in panel.values() if len(v["direct"]) > 1)
    print("   MULTI-REFERENCE queries: %d of %d (%.1f%%), max %d references"
          % (nmulti, len(panel), 100 * nmulti / len(panel),
             max(len(v["direct"]) for v in panel.values())))

    # composition per stratum: how many member queries are all-in vs mixed
    print()
    print("   QUERY COMPOSITION per stratum (member queries = denominator):")
    print("      %-14s %8s %10s %8s" % ("stratum", "members", "all-in", "mixed"))
    comp = {}
    for L in ORDER:
        mem = [q for q in panel if qstrata[q].get(L)]
        allin = sum(1 for q in mem
                    if len(qstrata[q][L]) == len({c for c in (canon(r) for r in panel[q]["direct"]) if c}))
        print("      %-14s %8d %10d %8d" % (L, len(mem), allin, len(mem) - allin))
        comp[L] = {"members": len(mem), "all_in": allin, "mixed": len(mem) - allin}

    # ---- recovery per arm per stratum
    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        arms[lab] = load(path)

    doc = {"panel": a.panel_name, "policies": {"fingerprint": FP_POLICY, "scaffold": SCAFFOLD_POLICY},
           "strata_declared": STRATA_DECLARED, "composition": comp,
           "multi_reference_queries": nmulti, "unmeasurable_references": unmeasurable,
           "recovery": {}, "paired": {}}

    hits = {}   # (arm, K) -> stratum -> {query: 0/1}
    for lab, st in arms.items():
        for K in ks:
            h = {L: {} for L in ORDER}
            for q, v in panel.items():
                if q not in st:
                    continue
                got = {c for c in (canon(s) for s in st[q][:K]) if c}
                got.discard(canon(v["parent_smiles"]))
                for L in ORDER:
                    mem = qstrata[q].get(L)
                    if mem:
                        h[L][q] = 1 if (got & mem) else 0
            hits[(lab, K)] = h

    for K in ks:
        print()
        print("   RECOVERY at K=%d -- hits / queries holding >=1 reference in the stratum" % K)
        print("      %-14s %s" % ("stratum", " ".join("%-14s" % l for l in arms)))
        for L in ORDER:
            row = []
            for lab in arms:
                h = hits[(lab, K)][L]
                if not h:
                    row.append("%-14s" % "--")
                else:
                    row.append("%-14s" % ("%d/%d %.1f%%" % (sum(h.values()), len(h),
                                                            100 * sum(h.values()) / len(h))))
            print("      %-14s %s" % (L, " ".join(row)))
            doc["recovery"].setdefault("K%d" % K, {})[L] = {
                lab: {"hits": sum(hits[(lab, K)][L].values()), "n": len(hits[(lab, K)][L])}
                for lab in arms if hits[(lab, K)][L]}

    # ---- paired, paper-clustered, at K=10
    if a.pairs:
        K = 10
        print()
        print("   PAIRED DIFFERENCES at K=%d, bootstrap over PUBLICATIONS (10,000 resamples)" % K)
        print("   Exploratory: no multiplicity correction across strata x contrasts.")
        print("      %-22s %-14s %-26s %-10s" % ("contrast", "stratum", "diff [95% CI]", "W/L  n_pap"))
        for spec in a.pairs:
            A, B = spec.split(":", 1)
            if (A, K) not in hits or (B, K) not in hits:
                continue
            for L in ORDER:
                ha, hb = hits[(A, K)][L], hits[(B, K)][L]
                qs = sorted(set(ha) & set(hb))
                if len(qs) < 5:
                    continue
                diff = {q: ha[q] - hb[q] for q in qs}
                ci = clustered_ci(paper_of, qs, diff)
                if not ci:
                    continue
                w = sum(1 for q in qs if diff[q] > 0)
                l = sum(1 for q in qs if diff[q] < 0)
                mark = "" if (ci["lo"] <= 0 <= ci["hi"]) else "  EXCLUDES 0"
                print("      %-22s %-14s %-26s %-10s%s"
                      % ("%s - %s" % (A, B), L,
                         "%+.4f [%+.4f, %+.4f]" % (ci["point"], ci["lo"], ci["hi"]),
                         "%d/%d %d" % (w, l, ci["n_papers"]), mark))
                doc["paired"].setdefault("%s-%s" % (A, B), {})[L] = dict(ci, wins=w, losses=l)

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
