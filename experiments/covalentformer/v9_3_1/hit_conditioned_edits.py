#!/usr/bin/env python3
"""What does a RECOVERED edit look like, against the same arm's MISSES?

Finding 59 compared each arm's whole proposal distribution to the literature's. Its own stated
limit was that medians over ALL proposals describe what an arm PROPOSES, not why a proposal
SUCCEEDS, and that nothing there established the size gap as a CAUSE of the recovery gap. This
closes that gap with the measurement named there.

Two questions, deliberately kept apart:

  WITHIN an arm   do the molecules that matched a reference differ in character from the ones
                  that did not? If M1's hits are isosteric while its misses are not, the
                  stratified pattern (F61/F65) has a mechanism inside the arm's own output.
  ACROSS arms     is the literature's character closer to the hits than to the misses? If a hit
                  looks like a published edit and a miss does not, the resemblance measured in
                  F59 is doing work; if hits and misses look alike, it is not.

A hit is defined per MOLECULE, not per query: a generated molecule that canonically equals one of
that query's references. Parent copies are excluded from both groups -- a returned input is
neither a hit nor an informative miss.

HIT COUNTS ARE SMALL BY CONSTRUCTION (M1 recovers 15 of 381 on E2Dev), so every group's n is
printed beside its medians and no arm with fewer than the stated floor is summarised.

POLICY: Morgan r=2, 2048 bits, chirality ON; Bemis-Murcko via MolToSmiles, stereo PRESERVED.
"""
import argparse
import collections
import json
import statistics

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON"
SCAF_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"
MIN_N = 8          #: declared before any result: no median is printed below this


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


def descr(pm, cm):
    t = DataStructs.TanimotoSimilarity(fp(pm), fp(cm))
    dh = cm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms()
    return {"tanimoto": t, "d_heavy": dh,
            "d_mw": Descriptors.MolWt(cm) - Descriptors.MolWt(pm),
            "scaffold_retained": scaf(cm) == scaf(pm),
            "mmp_like": (t >= 0.6 and abs(dh) <= 8)}


def load(path):
    sel = None
    if "#" in path:
        path, sel = path.rsplit("#", 1)
    out = collections.defaultdict(list)
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        methods = {r.get("method_id") for r in rows if r.get("method_id") is not None}
        if sel is None and len(methods) > 1:
            raise SystemExit("REFUSED: %s holds %d method_ids %s; pass path#method_id"
                             % (path, len(methods), sorted(methods)))
        if sel is not None:
            if sel not in methods:
                raise SystemExit("REFUSED: method_id %r absent; present %s" % (sel, sorted(methods)))
            rows = [r for r in rows if r.get("method_id") == sel]
        for r in rows:
            out[r["query_id"]].append(r.get("product_smiles_raw") or r.get("product_canonical"))
    else:
        for r in json.load(open(path))["rows"]:
            for a in r.get("attempts", []):
                out[r["query_id"]].append(a.get("product_canonical") or a.get("product_raw"))
    return out


def summ(v, k):
    vals = [d[k] for d in v if d.get(k) is not None]
    if not vals:
        return "--"
    if isinstance(vals[0], bool):
        return "%.3f" % (sum(vals) / len(vals))
    return "%.2f" % statistics.median(sorted(vals))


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
    refs = {q: {c for c in (canon(r) for r in v["direct"]) if c} for q, v in panel.items()}

    lit = []
    for q, v in panel.items():
        for r in v["direct"]:
            rm = mol(r)
            if rm is not None and pmol[q] is not None:
                lit.append(descr(pmol[q], rm))

    axes = ("tanimoto", "d_heavy", "d_mw", "scaffold_retained", "mmp_like")
    print("=" * 100)
    print("HIT-CONDITIONED EDIT CHARACTER -- %s, K=%d" % (a.panel_name, a.k))
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAF_POLICY)
    print("   A HIT is one generated MOLECULE equal to one of that query's references.")
    print("   Parent copies excluded from BOTH groups. No median printed below n=%d." % MIN_N)
    print("=" * 100)
    print("   %-26s %6s %7s %7s %7s %7s %7s"
          % ("group", "n", "Tanim", "dHeavy", "dMW", "scafRet", "MMPlike"))
    print("   " + "-" * 76)
    print("   %-26s %6d %7s %7s %7s %7s %7s"
          % ("LITERATURE (target)", len(lit), summ(lit, "tanimoto"), summ(lit, "d_heavy"),
             summ(lit, "d_mw"), summ(lit, "scaffold_retained"), summ(lit, "mmp_like")))
    print("   " + "-" * 76)

    doc = {"panel": a.panel_name, "k": a.k, "min_n": MIN_N,
           "policies": {"fingerprint": FP_POLICY, "scaffold": SCAF_POLICY},
           "literature": {"n": len(lit)}, "arms": {}}
    for k in axes:
        doc["literature"][k] = summ(lit, k)

    for spec in a.arm:
        lab, path = spec.split("=", 1)
        st = load(path)
        hits, miss = [], []
        for q, v in panel.items():
            if q not in st or pmol[q] is None:
                continue
            for s in st[q][:a.k]:
                c = canon(s)
                if not c or c == pcan[q]:
                    continue
                cm = mol(c)
                if cm is None:
                    continue
                (hits if c in refs[q] else miss).append(descr(pmol[q], cm))
        for grp, v in (("HIT", hits), ("MISS", miss)):
            if len(v) < MIN_N:
                print("   %-26s %6d  (below n=%d -- medians WITHHELD, not zero)"
                      % ("%s %s" % (lab, grp), len(v), MIN_N))
                continue
            print("   %-26s %6d %7s %7s %7s %7s %7s"
                  % ("%s %s" % (lab, grp), len(v), summ(v, "tanimoto"), summ(v, "d_heavy"),
                     summ(v, "d_mw"), summ(v, "scaffold_retained"), summ(v, "mmp_like")))
        doc["arms"][lab] = {"n_hit": len(hits), "n_miss": len(miss)}
        for grp, v in (("hit", hits), ("miss", miss)):
            if len(v) >= MIN_N:
                doc["arms"][lab][grp] = {k: summ(v, k) for k in axes}
        print("   " + "-" * 76)

    print()
    print("   READING: a HIT row differing from its own MISS row means the character of a")
    print("   successful edit is distinguishable INSIDE that arm's output. Identical rows mean")
    print("   the arm proposes one kind of edit and succeeds by luck of the draw.")
    print("   These are DESCRIPTIVE medians over molecules, not a causal claim: the hit group")
    print("   is selected by having matched, so any difference is a property of what the")
    print("   PANEL rewards as much as of what the arm does.")
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
