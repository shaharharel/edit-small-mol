#!/usr/bin/env python3
"""Recovery split by whether the RECOVERED REFERENCE is in the baseline's published corpus.

Tests the prediction pre-registered in Finding 73, BEFORE the M3 panel existed: that exposure
stratification barely moves the M3-vs-M1 comparison, because exposure is a mol2mol phenomenon
rather than a property of the panel's difficulty.

Stratum rule, matching infer-owner's and my own reference-level convention:
    a query is SCORED in stratum S  iff the arm recovered >=1 reference lying in S
    the DENOMINATOR of S            is the queries holding >=1 reference in S
    a MIXED query is in BOTH strata, assigned to neither exclusively
    -> unexposed denominator 360, exposed 44, NOT 337 and 44

STRUCTURAL CAUTION, registered before the numbers: exposed references are MMP-like BY CONSTRUCTION
(literature scaffold retention 0.756 vs 0.301 = 2.51x; MMP-like 0.902 vs 0.499 = 1.81x). An arm that
explores hard is structurally least likely to recover a conservative exposed reference, so looking
better on the unexposed column is PREDICTED BY THE CONSTRUCTION and is not chemical merit.

CRITERION, fixed jointly so neither party can slide it: a point-rate difference on the unexposed
column is NOT a result. A result is the paired publication-clustered interval excluding zero, with
the arm's edit character on its unexposed hits in the SAME output. Both ship either way.

Claim level: PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership. The unexposed column is
a LOWER BOUND on contamination removal, not a clean room.
"""
import argparse
import collections
import json
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def load(path):
    sel = None
    if "#" in path:
        path, sel = path.rsplit("#", 1)
    out = collections.defaultdict(list)
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        methods = {r.get("method_id") for r in rows if r.get("method_id") is not None}
        if sel is None and len(methods) > 1:
            raise SystemExit("REFUSED: %s holds %d method_ids; pass path#method_id" % (path, len(methods)))
        if sel is not None:
            rows = [r for r in rows if r.get("method_id") == sel]
        for r in rows:
            out[r["query_id"]].append(r.get("product_smiles_raw") or r.get("product_canonical"))
    else:
        for r in json.load(open(path))["rows"]:
            for at in r.get("attempts", []):
                out[r["query_id"]].append(at.get("product_canonical") or at.get("product_raw"))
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
    return {"point": pt, "lo": b[int(0.025 * len(b))], "hi": b[int(0.975 * len(b))],
            "n_papers": len(paps), "n_queries": len(qs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--ref-split", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--pair", action="append", default=[], help="A:B paired contrast")
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    rs = json.load(open(a.ref_split))["per_query"]
    paper_of = {q: v.get("paper_id") for q, v in panel.items()}

    # reference sets per stratum, canonicalised
    refs = {"unexposed": {}, "exposed": {}, "all": {}}
    for q in panel:
        ex, un = set(), set()
        for r in rs[q]["references"]:
            (ex if r["exposed"] else un).add(r["reference_canonical"])
        refs["exposed"][q], refs["unexposed"][q] = ex, un
        refs["all"][q] = ex | un
    den = {s: sorted(q for q in panel if refs[s][q]) for s in ("unexposed", "exposed", "all")}

    print("=" * 100)
    print("EXPOSURE-STRATIFIED RECOVERY  ·  K=%d  ·  claim level: PUBLISHED-CORPUS OVERLAP" % a.k)
    print("   denominators: unexposed %d · exposed %d · panel %d  (mixed queries in BOTH)"
          % (len(den["unexposed"]), len(den["exposed"]), len(den["all"])))
    print("   CAUTION: exposed refs are MMP-like BY CONSTRUCTION (2.51x retention, 1.81x MMP-like),")
    print("            so an exploratory arm looking better on UNEXPOSED is predicted structurally.")
    print("=" * 100)
    print("   %-16s %14s %14s %14s" % ("arm", "ALL", "UNEXPOSED", "EXPOSED"))

    hit = {}
    doc = {"k": a.k, "denominators": {s: len(den[s]) for s in den}, "arms": {}, "pairs": {}}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        st = load(path)
        h = {}
        cells = []
        for s in ("all", "unexposed", "exposed"):
            hs = {}
            for q in den[s]:
                got = {c for c in (canon(x) for x in st.get(q, [])[:a.k]) if c}
                got.discard(canon(panel[q]["parent_smiles"]))
                hs[q] = 1 if (got & refs[s][q]) else 0
            h[s] = hs
            cells.append("%d/%d (%.1f%%)" % (sum(hs.values()), len(hs),
                                             100.0 * sum(hs.values()) / len(hs)))
        hit[lab] = h
        print("   %-16s %14s %14s %14s" % (lab, cells[0], cells[1], cells[2]))
        doc["arms"][lab] = {s: {"hits": sum(h[s].values()), "n": len(h[s])} for s in h}

    for pr in a.pair:
        A, B = pr.split(":", 1)
        print()
        print("   PAIRED %s - %s, publication-clustered, 10,000 resamples" % (A, B))
        doc["pairs"][pr] = {}
        for s in ("all", "unexposed", "exposed"):
            qs = [q for q in den[s] if q in hit[A][s] and q in hit[B][s]]
            d = {q: hit[A][s][q] - hit[B][s][q] for q in qs}
            ci = clustered(paper_of, qs, d)
            w = sum(1 for v in d.values() if v > 0)
            l = sum(1 for v in d.values() if v < 0)
            print("      %-10s %+.4f [%+.4f, %+.4f]  W/L/T %d/%d/%d  n=%d  %s"
                  % (s, ci["point"], ci["lo"], ci["hi"], w, l, len(qs) - w - l, len(qs),
                     "spans 0" if ci["lo"] <= 0 <= ci["hi"] else "EXCLUDES 0"))
            doc["pairs"][pr][s] = dict(ci, wins=w, losses=l)

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
