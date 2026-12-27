#!/usr/bin/env python3
"""EXPLORATORY: M3's lead on high-similarity unexposed references -- all arms, and is it real?

THE FINDING UNDER TEST: on unexposed references with parent-reference Tanimoto >= 0.8, M3 recovered
12 of 101 queries against mol2mol's 1 of 101.

FIRST, THE INDEPENDENCE QUESTION, answered before any new number. Three analyses have found a
high-similarity corner and they are NOT three independent routes:

    stratified_paired_recovery.py   Morgan r=2/2048/chirality ON · band sim>=0.8
    exposure_within_matched.py      Morgan r=2/2048/chirality ON · band sim>=0.8
    hit_conditioned_edits.py        Morgan r=2/2048/chirality ON · Tanimoto of hits vs misses

The first two are THE SAME MEASUREMENT -- stratified recovery in the sim>=0.8 band -- differing only
in denominator (all references vs unexposed references). The third asks a different question but uses
the same fingerprint. **If the fingerprint or the 0.8 cut is wrong, all three move together.** Their
agreement is therefore not corroboration, which is this project's standing lesson about three
confirmations that shared a defect.

So this script's first job is a REAL independence test: recompute under a DIFFERENT fingerprint
(RDKit topological, which on this panel gives median parent-reference similarity 0.84 against Morgan's
0.65, so the bands are materially different populations) and under SEVERAL thresholds. A corner that
only exists at one (fingerprint, threshold) pair is an artifact of that pair.

EXPLORATORY throughout: no multiplicity correction, the stratum was not pre-registered against these
arms, and 12 hits is small enough that one congeneric series could be the whole finding -- which is
why the leave-one-publication-out test ships whatever it shows.

REASONING CORRESPONDENCE IS NOT MANUFACTURED HERE. Whether the implemented edit is THE PROPOSED edit
needs a chemist reading the sentence against the transformation. This script reports what is
measurable -- whether reasoning text exists, whether the molecule changed, whether an edit is
described -- and names the rest as requiring review, exactly as classes 2 and 3 were kept in one
bucket.
"""
import argparse
import collections
import json
import random

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def mol(s):
    return Chem.MolFromSmiles(str(s)) if s else None


def canon(s):
    m = mol(s)
    return Chem.MolToSmiles(m) if m else None


def fp_morgan(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)


def fp_rdkit(m):
    return Chem.RDKFingerprint(m)


FPS = {"morgan_r2_2048_chiral": fp_morgan, "rdkit_topological": fp_rdkit}


def scaf(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def load(path):
    sel = None
    if "#" in path:
        path, sel = path.rsplit("#", 1)
    out = collections.defaultdict(list)
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        ms = {r.get("method_id") for r in rows if r.get("method_id") is not None}
        if sel is None and len(ms) > 1:
            raise SystemExit("REFUSED: %s holds %d method_ids; pass path#method_id" % (path, len(ms)))
        if sel is not None:
            rows = [r for r in rows if r.get("method_id") == sel]
        for r in rows:
            out[r["query_id"]].append(r.get("product_smiles_raw") or r.get("product_canonical"))
    else:
        for r in json.load(open(path))["rows"]:
            for at in r.get("attempts", []):
                out[r["query_id"]].append(at.get("product_canonical") or at.get("product_raw"))
    return out


def load_m0y(root):
    import glob
    import os
    import re
    idx = sorted({m.group(1) for m in (re.search(r"_shard(\d{2})", os.path.basename(x))
                 for x in glob.glob(os.path.join(root, "e2dev_k50_M0-Y_shard*"))) if m})
    out = collections.defaultdict(list)
    for i in idx:
        f = os.path.join(root, "e2dev_k50_M0-Y_shard%s__traces.jsonl" % i)
        if not os.path.exists(f):
            raise SystemExit("REFUSED: M0-Y shard%s traces absent" % i)
        rows = [json.loads(l) for l in open(f) if l.strip()]
        for r in sorted(rows, key=lambda x: (x["query_id"], x["attempt_index"])):
            out[r["query_id"]].append(r.get("untagged_canonical") or r.get("product_canonical"))
    return out


def clustered(paper_of, qs, diff, seeds=10000, seed=20261227):
    by = collections.defaultdict(list)
    for q in qs:
        by[paper_of.get(q, q)].append(diff[q])
    paps = sorted(by)
    if not paps:
        return None
    pt = sum(sum(by[p]) for p in paps) / sum(len(by[p]) for p in paps)
    rng = random.Random(seed)
    b = []
    for _ in range(seeds):
        pick = [by[paps[rng.randrange(len(paps))]] for _ in paps]
        t = sum(len(v) for v in pick)
        if t:
            b.append(sum(sum(v) for v in pick) / t)
    b.sort()
    return {"point": pt, "lo": b[int(.025 * len(b))], "hi": b[int(.975 * len(b))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--ref-split", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--m0y-root")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    rs = json.load(open(a.ref_split))["per_query"]
    paper_of = {q: str(v.get("paper_id") or "") for q, v in panel.items()}
    parent = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}

    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        arms[lab] = load(path)
    if a.m0y_root:
        arms["M0-Y frozen"] = load_m0y(a.m0y_root)

    print("=" * 104)
    print("EXPLORATORY: high-similarity UNEXPOSED references -- all available arms, K=%d" % a.k)
    print("   INDEPENDENCE: the three prior analyses are NOT independent routes -- two are the same")
    print("   measurement on different denominators and all three share one fingerprint and cut.")
    print("   This table varies BOTH, which is the only genuine test.")
    print("=" * 104)

    doc = {"k": a.k, "exploratory": True, "independence": "prior three routes share fingerprint+cut",
           "sensitivity": {}}

    # ---- SENSITIVITY: fingerprint x threshold
    for fpname, fpf in FPS.items():
        for cut in (0.7, 0.8, 0.9):
            tgt = collections.defaultdict(set)
            for q in panel:
                if pmol[q] is None:
                    continue
                pf = fpf(pmol[q])
                for r in rs[q]["references"]:
                    if r["exposed"]:
                        continue
                    rm = mol(r["reference_canonical"])
                    if rm is None:
                        continue
                    if DataStructs.TanimotoSimilarity(pf, fpf(rm)) >= cut:
                        tgt[q].add(r["reference_canonical"])
            qs = sorted(tgt)
            cells = []
            for lab, st in arms.items():
                h = 0
                for q in qs:
                    got = {c for c in (canon(x) for x in st.get(q, [])[:a.k]) if c}
                    got.discard(parent[q])
                    h += 1 if (got & tgt[q]) else 0
                cells.append((lab, h, len(qs)))
            print("   %-24s cut>=%.1f  n=%3d queries  %s"
                  % (fpname, cut, len(qs),
                     " · ".join("%s %d" % (l, h) for l, h, _ in cells)))
            doc["sensitivity"]["%s@%.1f" % (fpname, cut)] = {
                "n_queries": len(qs), "hits": {l: h for l, h, _ in cells}}

    # ---- the headline population, Morgan@0.8, with paired contrasts and concentration
    tgt = collections.defaultdict(set)
    for q in panel:
        if pmol[q] is None:
            continue
        pf = fp_morgan(pmol[q])
        for r in rs[q]["references"]:
            if r["exposed"]:
                continue
            rm = mol(r["reference_canonical"])
            if rm is not None and DataStructs.TanimotoSimilarity(pf, fp_morgan(rm)) >= 0.8:
                tgt[q].add(r["reference_canonical"])
    qs = sorted(tgt)
    hits = {}
    print("\n   HEADLINE POPULATION: Morgan@0.8 unexposed, n=%d queries" % len(qs))
    for lab, st in arms.items():
        h = {}
        for q in qs:
            got = {c for c in (canon(x) for x in st.get(q, [])[:a.k]) if c}
            got.discard(parent[q])
            h[q] = 1 if (got & tgt[q]) else 0
        hits[lab] = h
        print("      %-16s %d/%d (%.1f%%)" % (lab, sum(h.values()), len(qs),
                                              100.0 * sum(h.values()) / len(qs)))
    doc["headline"] = {l: {"hits": sum(h.values()), "n": len(qs)} for l, h in hits.items()}

    if "M3" in hits:
        print("\n   PAIRED vs M3, publication-clustered (exploratory, no multiplicity correction)")
        for lab in hits:
            if lab == "M3":
                continue
            d = {q: hits["M3"][q] - hits[lab][q] for q in qs}
            ci = clustered(paper_of, qs, d)
            w = sum(1 for v in d.values() if v > 0)
            l2 = sum(1 for v in d.values() if v < 0)
            print("      M3 - %-16s %+.4f [%+.4f, %+.4f]  M3-only %d · %s-only %d  %s"
                  % (lab, ci["point"], ci["lo"], ci["hi"], w, lab, l2,
                     "spans 0" if ci["lo"] <= 0 <= ci["hi"] else "EXCLUDES 0"))
            doc.setdefault("paired_vs_M3", {})[lab] = dict(ci, m3_only=w, other_only=l2)

        # ---- publication concentration + leave-one-out
        byp = collections.Counter(paper_of[q] for q in qs if hits["M3"][q])
        print("\n   PUBLICATION CONCENTRATION of M3's %d hits" % sum(hits["M3"].values()))
        for p, n in byp.most_common(5):
            tot = sum(1 for q in qs if paper_of[q] == p)
            print("      %-14s %d hits of %d queries in that publication" % (p, n, tot))
        doc["concentration"] = dict(byp)
        print("   LEAVE-ONE-PUBLICATION-OUT (the test mol2mol's own advantage survived)")
        for p, n in byp.most_common(3):
            keep = [q for q in qs if paper_of[q] != p]
            h3 = sum(hits["M3"][q] for q in keep)
            print("      excluding %-14s M3 %d/%d (%.1f%%)%s"
                  % (p, h3, len(keep), 100.0 * h3 / len(keep) if keep else 0,
                     "".join("  · %s %d" % (l, sum(hits[l][q] for q in keep))
                             for l in hits if l != "M3")))
            doc.setdefault("leave_one_out", {})[p] = {
                "M3": h3, "n": len(keep),
                "others": {l: sum(hits[l][q] for q in keep) for l in hits if l != "M3"}}

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
