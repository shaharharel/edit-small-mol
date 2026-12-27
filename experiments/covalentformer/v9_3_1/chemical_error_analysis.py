#!/usr/bin/env python3
"""Chemical character of generated products, against the LITERATURE reference distribution.

The question: is SARsmith's higher diversity PRODUCTIVE EXPLORATION or EXCESSIVE DEVIATION?
M1 has the highest internal diversity and zero duplication while recovering 4.3x less than
mol2mol, so the arm explores more and lands less. Those are two readings of one fact and this
measurement separates them -- by asking whether each arm's edits look like the edits medicinal
chemists actually published for the SAME parents.

The reference distribution is the answer key's own parent->reference transformations, so it is
the target an arm should resemble, not a null to beat. An arm whose edits are FARTHER from the
parent than the literature's is deviating; one whose edits sit in the literature's range and
still misses is exploring the right space unproductively. Those need different remedies.

POLICY, in the header of every table because an undeclared policy has reversed a conclusion:
    fingerprint  Morgan r=2, 2048 bits, chirality ON      (similarity ONLY)
    scaffold     Bemis-Murcko via MolToSmiles, stereo PRESERVED
No new LLM annotation: every number comes from molecules already generated.

VALID NON-PARENT products only, with the failed-attempt count reported beside them -- an arm
that fails more is not thereby a more conservative chemist.
"""
import argparse
import collections
import json
import statistics

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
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


def scaffold(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def stereo_centres(m):
    return len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))


def descr(pm, cm):
    """Parent->child transformation descriptors. None where undefined, never 0."""
    if pm is None or cm is None:
        return None
    return {
        "tanimoto": DataStructs.TanimotoSimilarity(fp(pm), fp(cm)),
        "d_heavy": cm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms(),
        "d_mw": Descriptors.MolWt(cm) - Descriptors.MolWt(pm),
        "d_rings": rdMolDescriptors.CalcNumRings(cm) - rdMolDescriptors.CalcNumRings(pm),
        "scaffold_retained": scaffold(cm) == scaffold(pm),
        "d_stereo": stereo_centres(cm) - stereo_centres(pm),
        # MMP-compatible: a single-region edit small enough to be a matched pair
        "mmp_like": (DataStructs.TanimotoSimilarity(fp(pm), fp(cm)) >= 0.6
                     and abs(cm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms()) <= 8),
    }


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


def summarise(vals, key):
    v = [d[key] for d in vals if d and d.get(key) is not None]
    if not v:
        return "--"
    if isinstance(v[0], bool):
        return "%.3f" % (sum(v) / len(v))
    v = sorted(v)
    return "%.2f" % v[len(v) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    pcan = {q: canon(v["parent_smiles"]) for q, v in panel.items()}

    # ---- the literature reference distribution, on the SAME parents
    lit = []
    for q, v in panel.items():
        for r in v["direct"]:
            d = descr(pmol[q], mol(r))
            if d:
                lit.append(d)

    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        st = load(path)
        qs = [q for q in panel if q in st]
        vals = []
        failed = 0
        parent_copies = 0
        for q in qs:
            for s in st[q][:a.k]:
                c = canon(s)
                if not c:
                    failed += 1
                    continue
                if c == pcan[q]:
                    parent_copies += 1
                    continue          # valid NON-PARENT products only
                d = descr(pmol[q], mol(c))
                if d:
                    vals.append(d)
        arms[lab] = {"vals": vals, "failed": failed, "parent_copies": parent_copies,
                     "n_queries": len(qs), "attempts": len(qs) * a.k}

    print("=" * 104)
    print("CHEMICAL ERROR ANALYSIS -- %s, K=%d" % (a.panel_name, a.k))
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAF_POLICY)
    print("   VALID NON-PARENT products only; failed attempts and parent copies reported beside.")
    print("   The LITERATURE row is the TARGET distribution, not a null to beat.")
    print("=" * 104)
    hdr = "%-16s %7s %7s %7s %7s %7s %7s %7s %7s %8s" % (
        "arm", "n_mols", "Tanim", "dHeavy", "dMW", "dRings", "scafRet", "dStereo", "MMPlike", "failed")
    print(hdr)
    print("-" * 104)
    print("%-16s %7d %7s %7s %7s %7s %7s %7s %7s %8s"
          % ("LITERATURE", len(lit), summarise(lit, "tanimoto"), summarise(lit, "d_heavy"),
             summarise(lit, "d_mw"), summarise(lit, "d_rings"), summarise(lit, "scaffold_retained"),
             summarise(lit, "d_stereo"), summarise(lit, "mmp_like"), "--"))
    print("-" * 104)
    doc = {"panel": a.panel_name, "k": a.k,
           "policies": {"fingerprint": FP_POLICY, "scaffold": SCAF_POLICY},
           "literature": {"n": len(lit)}, "arms": {}}
    for lab, A in arms.items():
        v = A["vals"]
        print("%-16s %7d %7s %7s %7s %7s %7s %7s %7s %8d"
              % (lab, len(v), summarise(v, "tanimoto"), summarise(v, "d_heavy"),
                 summarise(v, "d_mw"), summarise(v, "d_rings"), summarise(v, "scaffold_retained"),
                 summarise(v, "d_stereo"), summarise(v, "mmp_like"), A["failed"]))
        doc["arms"][lab] = {k: A[k] for k in ("failed", "parent_copies", "n_queries", "attempts")}
        doc["arms"][lab]["n_valid_nonparent"] = len(v)
        for key in ("tanimoto", "d_heavy", "d_mw", "d_rings", "scaffold_retained",
                    "d_stereo", "mmp_like"):
            doc["arms"][lab][key] = summarise(v, key)
    print("-" * 104)
    # ---- the decisive comparison: distance FROM the literature distribution
    print()
    print("   DEVIATION FROM THE LITERATURE, median |arm - literature| on each axis:")
    litmed = {k: statistics.median([d[k] for d in lit if d.get(k) is not None])
              for k in ("tanimoto", "d_heavy", "d_mw", "d_rings")}
    print("      literature medians: Tanimoto %.3f  dHeavy %+.1f  dMW %+.1f  dRings %+.1f"
          % (litmed["tanimoto"], litmed["d_heavy"], litmed["d_mw"], litmed["d_rings"]))
    print("      %-16s %-12s %-12s %-12s" % ("arm", "|dTanimoto|", "|d dHeavy|", "|d dMW|"))
    for lab, A in arms.items():
        v = A["vals"]
        if not v:
            continue
        m = {k: statistics.median([d[k] for d in v if d.get(k) is not None])
             for k in ("tanimoto", "d_heavy", "d_mw")}
        print("      %-16s %-12.3f %-12.1f %-12.1f"
              % (lab, abs(m["tanimoto"] - litmed["tanimoto"]),
                 abs(m["d_heavy"] - litmed["d_heavy"]), abs(m["d_mw"] - litmed["d_mw"])))
        doc["arms"][lab]["deviation_from_literature"] = {
            "tanimoto": abs(m["tanimoto"] - litmed["tanimoto"]),
            "d_heavy": abs(m["d_heavy"] - litmed["d_heavy"]),
            "d_mw": abs(m["d_mw"] - litmed["d_mw"])}
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
