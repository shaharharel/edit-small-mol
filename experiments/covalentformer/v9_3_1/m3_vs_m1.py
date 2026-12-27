#!/usr/bin/env python3
"""M3 versus M1 on one panel: the pieces the stratified and full-table scripts do not cover.

Those two already give per-stratum recovery, paired paper-clustered intervals, novel scaffold and
the whole-panel metric row. This adds the three things the user asked for that neither produces:

  1. DISTINCT RECOVERED REFERENCE PRODUCTS -- how many different published molecules each arm
     recovered, not how many queries it scored on. A query with 54 references scored once is one
     query and may be one product; two queries scored may be two products or the same one twice.
  2. UNIQUE WINS EACH WAY -- the queries one arm recovers and the other does not, listed, because
     a net difference of two can be 2-0 or 14-12 and those are different findings.
  3. PARENT-RELATIVE TRANSFORMATION DIFFICULTY of each arm's wins, so a win set can be compared
     with the other arm's rather than only counted.

REFUSES a partial panel unless --allow-partial is passed WITH the row count it expects, because
the strided 256-query M3 subset is not a sample of the panel: recovery on the completed shards
runs 2.34x-4.10x BELOW the remaining queries, so an absolute rate from it is not an estimate of
the panel's. Matched intersections stay valid; absolute rates do not.

POLICY: Morgan r=2, 2048 bits, chirality ON; Bemis-Murcko via MolToSmiles, stereo PRESERVED.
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

FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON"
SCAF_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"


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
            for a in r.get("attempts", []):
                out[r["query_id"]].append(a.get("product_canonical") or a.get("product_raw"))
    return out


def clustered_ci(paper_of, qs, diff, seeds=10000, seed=20261227):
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
    return {"point": point, "lo": boots[int(0.025 * len(boots))],
            "hi": boots[int(0.975 * len(boots))], "n_papers": len(paps), "n_queries": len(qs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--a", required=True, help="LABEL=path")
    ap.add_argument("--b", required=True, help="LABEL=path")
    ap.add_argument("--ks", default="1,5,10")
    ap.add_argument("--allow-partial", type=int, default=0,
                    help="expected row count of a deliberately partial run; absolute rates "
                         "from a strided subset are NOT panel estimates")
    ap.add_argument("--out")
    a = ap.parse_args()

    ks = [int(x) for x in a.ks.split(",")]
    panel = json.load(open(a.panel))
    paper_of = {q: v.get("paper_id") for q, v in panel.items()}
    pcan = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    refs = {q: {c for c in (canon(r) for r in v["direct"]) if c} for q, v in panel.items()}

    (la, pa), (lb, pb) = (a.a.split("=", 1), a.b.split("=", 1))
    A, B = load(pa), load(pb)

    common = sorted(set(A) & set(B) & set(panel))
    if len(common) < len(panel):
        if not a.allow_partial:
            raise SystemExit(
                "REFUSED: only %d of %d panel queries are present in BOTH arms. The strided M3 "
                "subset recovers 2.34x-4.10x BELOW the unrun queries, so an absolute rate from it "
                "is not an estimate of the panel's. Pass --allow-partial %d to proceed on the "
                "MATCHED INTERSECTION ONLY, which stays valid."
                % (len(common), len(panel), len(common)))
        if a.allow_partial != len(common):
            raise SystemExit("REFUSED: --allow-partial %d does not match the %d queries actually "
                             "common to both arms." % (a.allow_partial, len(common)))

    print("=" * 96)
    print("%s vs %s -- %s" % (la, lb, a.panel_name))
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAF_POLICY)
    print("   matched intersection: %d of %d panel queries%s"
          % (len(common), len(panel), "  (PARTIAL -- absolute rates are NOT panel estimates)"
             if len(common) < len(panel) else ""))
    print("=" * 96)

    doc = {"panel": a.panel_name, "arms": [la, lb], "n_common": len(common),
           "n_panel": len(panel), "partial": len(common) < len(panel),
           "policies": {"fingerprint": FP_POLICY, "scaffold": SCAF_POLICY}, "k": {}}

    for K in ks:
        hit, prod = {}, {}
        for lab, st in ((la, A), (lb, B)):
            h, p = {}, set()
            for q in common:
                got = {c for c in (canon(s) for s in st[q][:K]) if c}
                got.discard(pcan[q])
                m = got & refs[q]
                h[q] = 1 if m else 0
                p |= m
            hit[lab], prod[lab] = h, p

        wa = [q for q in common if hit[la][q] and not hit[lb][q]]
        wb = [q for q in common if hit[lb][q] and not hit[la][q]]
        both = [q for q in common if hit[la][q] and hit[lb][q]]
        diff = {q: hit[la][q] - hit[lb][q] for q in common}
        ci = clustered_ci(paper_of, common, diff)

        print()
        print("   K=%d" % K)
        print("      queries recovered        %-14s %d/%d" % (la, sum(hit[la].values()), len(common)))
        print("                               %-14s %d/%d" % (lb, sum(hit[lb].values()), len(common)))
        print("      DISTINCT reference products recovered   %s %d   |   %s %d"
              % (la, len(prod[la]), lb, len(prod[lb])))
        print("      products found by BOTH %d · only %s %d · only %s %d"
              % (len(prod[la] & prod[lb]), la, len(prod[la] - prod[lb]), lb, len(prod[lb] - prod[la])))
        print("      UNIQUE query wins        %s %d · %s %d · both %d"
              % (la, len(wa), lb, len(wb), len(both)))
        if ci:
            print("      paired diff (paper-clustered)  %+.4f [%+.4f, %+.4f]  W/L/T %d/%d/%d  papers %d%s"
                  % (ci["point"], ci["lo"], ci["hi"], len(wa), len(wb),
                     len(common) - len(wa) - len(wb), ci["n_papers"],
                     "" if ci["lo"] <= 0 <= ci["hi"] else "   EXCLUDES 0"))

        # transformation difficulty of each arm's unique wins
        for lab, ws in ((la, wa), (lb, wb)):
            vals = []
            for q in ws:
                got = {c for c in (canon(s) for s in (A if lab == la else B)[q][:K]) if c}
                for m in (got & refs[q]):
                    rm = mol(m)
                    if rm is not None and pmol[q] is not None:
                        vals.append({"t": DataStructs.TanimotoSimilarity(fp(pmol[q]), fp(rm)),
                                     "dh": rm.GetNumHeavyAtoms() - pmol[q].GetNumHeavyAtoms(),
                                     "sr": scaf(rm) == scaf(pmol[q])})
            if len(vals) >= 3:
                print("      %s unique wins (n=%d mols): Tanimoto med %.3f · dHeavy med %+d · scafRet %.2f"
                      % (lab, len(vals), statistics.median([v["t"] for v in vals]),
                         statistics.median([v["dh"] for v in vals]),
                         sum(v["sr"] for v in vals) / len(vals)))
            elif ws:
                print("      %s unique wins: %d queries -- below n=3, medians WITHHELD" % (lab, len(ws)))

        doc["k"]["K%d" % K] = {
            "recovered": {la: sum(hit[la].values()), lb: sum(hit[lb].values())},
            "distinct_products": {la: len(prod[la]), lb: len(prod[lb]),
                                  "both": len(prod[la] & prod[lb])},
            "unique_wins": {la: wa, lb: wb}, "both": len(both),
            "paired": ci}

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
