#!/usr/bin/env python3
"""Matched-budget M1+M3 mixture, and a description of each arm's EXCLUSIVE recoveries.

The mixture's selection rule was FROZEN AND COMMITTED BEFORE ANY SCORING, in
`MIXTURE_SELECTION_RULE.v1.frozen.md` (commit 1488874). This script implements that file and must
not deviate from it:

    mixture(q) = interleave(M1.attempts[0:5], M3.attempts[0:5]), M1 first
    budget 10, matched to each arm's own K=10

Plan diversity is preserved BY CONSTRUCTION, not by selection: M3's slots are round-robin across
plans in a fixed order, measured as plan_index 0,1,2,3,4,0,1,2,3,4, so prefix(5) carries exactly one
product from each of the five plans -- the complete plan set, each once.

WHAT A MIXTURE CANNOT ESTABLISH, stated in the source rather than added afterwards: a mixture is not
an architecture. Beating both arms would show their recoveries are complementary ON THIS PANEL, not
that a combined model would behave this way. The null is that a mixture of two arms each recovering
~4-5% recovers ~4-5%, and nothing here tests whether reasoning caused any gap.

The EXCLUSIVES section is DESCRIPTIVE ONLY. Both sets are small, and the hit-conditioned analysis
already warns that any difference is a property of what this panel rewards as much as of what the arm
does. The exclusive sets are selected BY HAVING MATCHED, so every statistic over them is conditioned
on success and is not evidence about generation in general.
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
MIN_N = 5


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


def attempts(path):
    out = {}
    for r in json.load(open(path))["rows"]:
        out[r["query_id"]] = r.get("attempts", [])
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
    ap.add_argument("--m1", required=True)
    ap.add_argument("--m3", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    rs = json.load(open(a.ref_split))["per_query"]
    paper_of = {q: str(v.get("paper_id") or "") for q, v in panel.items()}
    parent = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    refs = {q: {x for x in (canon(r) for r in v["direct"]) if x} for q, v in panel.items()}
    unexp = {q: {r["reference_canonical"] for r in rs[q]["references"] if not r["exposed"]}
             for q in panel}
    exp = {q: {r["reference_canonical"] for r in rs[q]["references"] if r["exposed"]} for q in panel}

    A1, A3 = attempts(a.m1), attempts(a.m3)

    # ---- plan-diversity guarantee, ASSERTED not assumed
    bad = []
    for q, at in A3.items():
        pl = [x.get("plan_index") for x in at[:5]]
        if len(set(pl)) != 5:
            bad.append((q, pl))
    print("=" * 100)
    print("MATCHED-BUDGET MIXTURE  ·  rule frozen in MIXTURE_SELECTION_RULE.v1.frozen.md (1488874)")
    print("   plan-diversity check: prefix(5) covers 5 distinct plans on %d of %d queries%s"
          % (len(A3) - len(bad), len(A3),
             "" if not bad else "  <- %d FAIL, rule violated" % len(bad)))
    if bad:
        raise SystemExit("REFUSED: prefix(5) does not preserve the plan set on %d queries; the "
                         "frozen rule's stated guarantee does not hold on this data." % len(bad))

    mix = {}
    for q in panel:
        a1, a3 = A1.get(q, [])[:5], A3.get(q, [])[:5]
        inter = []
        for i in range(5):
            if i < len(a1):
                inter.append(a1[i].get("product_canonical") or a1[i].get("product_raw"))
            if i < len(a3):
                inter.append(a3[i].get("product_canonical") or a3[i].get("product_raw"))
        mix[q] = inter
    print("   mixture built: %d queries, attempts per query %s"
          % (len(mix), dict(sorted(collections.Counter(len(v) for v in mix.values()).items()))))

    streams = {
        "M1": {q: [x.get("product_canonical") or x.get("product_raw") for x in A1.get(q, [])] for q in panel},
        "M3": {q: [x.get("product_canonical") or x.get("product_raw") for x in A3.get(q, [])] for q in panel},
        "MIX(M1+M3 5+5)": mix,
    }
    strata = {"full": (refs, sorted(panel)),
              "ref_level": (unexp, sorted(q for q in panel if unexp[q])),
              "strict": (unexp, sorted(q for q in panel if not exp[q]))}

    print("=" * 100)
    hits = {}
    doc = {"rule": "MIXTURE_SELECTION_RULE.v1.frozen.md", "k": 10, "arms": {}}
    for K in (1, 5, 10):
        print("\n   K=%d" % K)
        print("      %-18s %16s %16s %16s" % ("arm", "full(381)", "ref_level(360)", "strict(337)"))
        for lab, st in streams.items():
            cells = []
            for sname, (R, qs) in strata.items():
                h = {}
                for q in qs:
                    got = {c for c in (canon(x) for x in st.get(q, [])[:K]) if c}
                    got.discard(parent[q])
                    h[q] = 1 if (got & R[q]) else 0
                hits[(lab, sname, K)] = h
                cells.append("%d/%d (%.1f%%)" % (sum(h.values()), len(h),
                                                 100.0 * sum(h.values()) / len(h)))
            print("      %-18s %16s %16s %16s" % (lab, cells[0], cells[1], cells[2]))
            doc["arms"].setdefault(lab, {})["K%d" % K] = {
                s: {"hits": sum(hits[(lab, s, K)].values()), "n": len(hits[(lab, s, K)])}
                for s in strata}

    print("\n   PAIRED mixture vs each parent arm, publication-clustered (BOTH directions ship)")
    for par in ("M1", "M3"):
        for K in (1, 5, 10):
            for sname in ("full", "ref_level"):
                hm, hp = hits[("MIX(M1+M3 5+5)", sname, K)], hits[(par, sname, K)]
                qs = [q for q in hm if q in hp]
                d = {q: hm[q] - hp[q] for q in qs}
                ci = clustered(paper_of, qs, d)
                w = sum(1 for v in d.values() if v > 0)
                l = sum(1 for v in d.values() if v < 0)
                print("      MIX - %-3s K=%-3d %-10s %+.4f [%+.4f, %+.4f]  mix-only %d · %s-only %d  %s"
                      % (par, K, sname, ci["point"], ci["lo"], ci["hi"], w, par, l,
                         "spans 0" if ci["lo"] <= 0 <= ci["hi"] else "EXCLUDES 0"))
                doc.setdefault("paired", {})["MIX-%s_K%d_%s" % (par, K, sname)] = dict(
                    ci, mix_only=w, parent_only=l)

    # ---- EXCLUSIVES, descriptive only
    h3, h1 = hits[("M3", "full", 10)], hits[("M1", "full", 10)]
    ex3 = [q for q in panel if h3[q] and not h1[q]]
    ex1 = [q for q in panel if h1[q] and not h3[q]]
    both = [q for q in panel if h3[q] and h1[q]]
    print("\n" + "=" * 100)
    print("EXCLUSIVE RECOVERIES at K=10 -- DESCRIPTIVE ONLY, selected BY HAVING MATCHED")
    print("   M3-exclusive %d · M1-exclusive %d · both %d" % (len(ex3), len(ex1), len(both)))
    doc["exclusives"] = {"m3_only": ex3, "m1_only": ex1, "both": both}

    def describe(name, qs, st):
        vals, nref, nun = [], [], []
        for q in qs:
            got = {c for c in (canon(x) for x in st[q][:10]) if c}
            got.discard(parent[q])
            for m in (got & refs[q]):
                rm = mol(m)
                if rm is None or pmol[q] is None:
                    continue
                vals.append({"t": DataStructs.TanimotoSimilarity(fp(pmol[q]), fp(rm)),
                             "dh": rm.GetNumHeavyAtoms() - pmol[q].GetNumHeavyAtoms(),
                             "dmw": Descriptors.MolWt(rm) - Descriptors.MolWt(pmol[q]),
                             "sr": 1 if scaf(rm) == scaf(pmol[q]) else 0})
            nref.append(len(refs[q]))
            nun.append(1 if unexp[q] and not exp[q] else 0)
        if len(vals) < MIN_N:
            print("   %-16s n=%d molecules -- below MIN_N %d, medians WITHHELD (counts exact)"
                  % (name, len(vals), MIN_N))
            return {"n": len(vals), "withheld": True}
        d = {"n": len(vals), "t": statistics.median(v["t"] for v in vals),
             "dh": statistics.median(v["dh"] for v in vals),
             "dmw": statistics.median(v["dmw"] for v in vals),
             "sr": sum(v["sr"] for v in vals) / len(vals),
             "median_refs_per_query": statistics.median(nref) if nref else None,
             "share_fully_unexposed": sum(nun) / len(nun) if nun else None}
        print("   %-16s n=%2d mols · Tanim %.3f · dHeavy %+.1f · dMW %+7.2f · scafRet %.2f · "
              "med refs/query %d · fully-unexposed %.0f%%"
              % (name, d["n"], d["t"], d["dh"], d["dmw"], d["sr"],
                 d["median_refs_per_query"], 100 * d["share_fully_unexposed"]))
        return d

    doc["exclusive_character"] = {
        "M3_only": describe("M3-exclusive", ex3, streams["M3"]),
        "M1_only": describe("M1-exclusive", ex1, streams["M1"]),
        "both_M3side": describe("both (M3 side)", both, streams["M3"]),
    }
    print("   Both sets are small and conditioned on success; no ranking is claimed from them.")

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
