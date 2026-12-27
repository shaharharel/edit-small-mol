#!/usr/bin/env python3
"""Are generated edits associated with the CORRECT parent+objective, or only with the right
AGGREGATE distribution?

Matching the literature's marginal edit distribution is NOT evidence of conditional competence.
An arm that samples from the right distribution while ignoring which query it is answering looks
IDENTICAL to a competent one on every marginal. This control separates them.

CONSTRUCTION: a DERANGEMENT, not a resample -- no query may keep its own parent by chance, which
a shuffle would allow and which would dilute the null toward the real condition. Same
construction as the plan-intervention null.

    real       descriptors(parent[q],        molecules[q])
    deranged   descriptors(parent[sigma(q)], molecules[q])   sigma(q) != q for all q

STATISTIC: per-query distance from the LITERATURE's own edit character for THAT query, so the
comparison asks "does this arm's edit suit THIS parent" and not "is this arm's output typical".
Equal query weighting throughout: each query contributes ONE value, so a heavily-referenced
publication cannot carry the claim.

POLICY: Morgan r=2, 2048 bits, chirality ON (similarity only); Bemis-Murcko via MolToSmiles,
stereo PRESERVED. Declared here and printed in the header.
"""
import argparse
import collections
import json
import random
import statistics

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

FP_POLICY = "Morgan r=2, 2048 bits, chirality ON"
SCAF_POLICY = "Bemis-Murcko via MolToSmiles, stereo PRESERVED"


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


def derangement(keys, rng):
    """sigma(k) != k for every k. Retries until valid; for n>=2 this terminates quickly."""
    if len(keys) < 2:
        raise SystemExit("REFUSED: a derangement needs >= 2 queries")
    while True:
        shuf = keys[:]
        rng.shuffle(shuf)
        if all(a != b for a, b in zip(keys, shuf)):
            return dict(zip(keys, shuf))


def char(pm, mols):
    """Edit character of a set of products relative to ONE parent. Equal weight per query."""
    if pm is None or not mols:
        return None
    pf = fp(pm)
    ps = scaf(pm)
    ph = pm.GetNumHeavyAtoms()
    pw = Descriptors.MolWt(pm)
    t, dh, dw, sr = [], [], [], []
    for m in mols:
        t.append(DataStructs.TanimotoSimilarity(pf, fp(m)))
        dh.append(m.GetNumHeavyAtoms() - ph)
        dw.append(Descriptors.MolWt(m) - pw)
        sr.append(scaf(m) == ps)
    med = lambda v: statistics.median(v)
    return {"tanimoto": med(t), "d_heavy": med(dh), "d_mw": med(dw),
            "scaffold_retained": sum(sr) / len(sr)}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20, help="independent derangements")
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    pcan = {q: canon(v["parent_smiles"]) for q, v in panel.items()}

    # literature edit character PER QUERY -- the thing an arm should match for THAT parent
    lit = {}
    for q, v in panel.items():
        ms = [m for m in (mol(r) for r in v["direct"]) if m]
        c = char(pmol[q], ms)
        if c:
            lit[q] = c

    print("=" * 100)
    print("SHUFFLED-QUERY CONTROL -- %s, K=%d, %d independent derangements" % (a.panel_name, a.k, a.seeds))
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAF_POLICY)
    print("   STATISTIC: per-query |arm - literature| on each axis, EQUAL QUERY WEIGHTING.")
    print("   A derangement guarantees no query keeps its own parent.")
    print("   If REAL is not better than DERANGED, the marginal match is a distribution")
    print("   property and NOT evidence of conditioning on parent+objective.")
    print("=" * 100)

    doc = {"panel": a.panel_name, "k": a.k, "seeds": a.seeds,
           "policies": {"fingerprint": FP_POLICY, "scaffold": SCAF_POLICY}, "arms": {}}

    for spec in a.arm:
        lab, path = spec.split("=", 1)
        st = load(path)
        # valid NON-PARENT molecules only, per query
        mols = {}
        for q in panel:
            if q not in st:
                continue
            ms = []
            for s in st[q][:a.k]:
                c = canon(s)
                if c and c != pcan[q]:
                    m = mol(c)
                    if m:
                        ms.append(m)
            if ms:
                mols[q] = ms
        qs = sorted(set(mols) & set(lit))
        if len(qs) < 2:
            print("   %-16s REFUSED: %d scoreable queries" % (lab, len(qs)))
            continue

        real = {q: char(pmol[q], mols[q]) for q in qs}
        axes = ("tanimoto", "d_heavy", "d_mw", "scaffold_retained")
        real_d = {k: statistics.median([abs(real[q][k] - lit[q][k]) for q in qs]) for k in axes}

        # deranged: each query's molecules scored against ANOTHER query's parent, and compared
        # to THAT query's literature character -- so the pairing is broken on both sides
        ders = {k: [] for k in axes}
        for s in range(a.seeds):
            rng = random.Random(20261227 + s)
            sig = derangement(qs, rng)
            vals = {k: [] for k in axes}
            for q in qs:
                p = sig[q]
                c = char(pmol[p], mols[q])        # q's molecules, p's parent
                if not c:
                    continue
                for k in axes:
                    vals[k].append(abs(c[k] - lit[p][k]))   # compared to p's literature
            for k in axes:
                if vals[k]:
                    ders[k].append(statistics.median(vals[k]))

        print()
        print("   %s  (n=%d queries, equal weight)" % (lab, len(qs)))
        print("      %-20s %-10s %-22s %-10s" % ("axis", "REAL", "DERANGED (mean of %d)" % a.seeds, "ratio"))
        armdoc = {"n_queries": len(qs), "axes": {}}
        for k in axes:
            if not ders[k]:
                continue
            dm = statistics.mean(ders[k])
            dsd = statistics.pstdev(ders[k]) if len(ders[k]) > 1 else 0.0
            ratio = dm / real_d[k] if real_d[k] else float("inf")
            # how many derangements beat the real pairing -> a permutation p-value
            better = sum(1 for v in ders[k] if v <= real_d[k])
            pval = (better + 1) / (len(ders[k]) + 1)
            print("      %-20s %-10.4f %-22s %-10s"
                  % (k, real_d[k], "%.4f +/- %.4f" % (dm, dsd),
                     "%.2fx  perm p=%.3f" % (ratio, pval)))
            armdoc["axes"][k] = {"real": real_d[k], "deranged_mean": dm, "deranged_sd": dsd,
                                 "ratio": ratio, "perm_p": pval,
                                 "derangements_beating_real": better, "n_derangements": len(ders[k])}
        doc["arms"][lab] = armdoc

    print()
    print("   READING: ratio > 1 means the REAL pairing is CLOSER to the literature than a")
    print("   deranged one, i.e. the arm's edits are associated with their own query. A ratio")
    print("   near 1.0 means they are not, however well the marginals match.")
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
