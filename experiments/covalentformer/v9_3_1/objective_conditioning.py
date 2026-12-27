#!/usr/bin/env python3
"""Does an arm's EDIT CHARACTER vary with the stated OBJECTIVE?

The shuffled-query control (Finding 60) established only PARENT-anchoring: it is passed hardest by
`rules_frequent`, which takes no objective parameter at all. The question it left open is whether
an arm conditions on the GOAL. A full objective-derangement needs re-generation on a GPU; this
test asks the same question from the generations already on disk, on CPU.

LOGIC. If an arm reads the objective, the edits it proposes should DIFFER between objective
categories -- a potency goal and a metabolic-stability goal should not draw the same edit
distribution. If its edit distribution is identical across categories, it is not using the goal.

THE CONFOUND, AND THE NULL THAT REMOVES IT. Different categories hold different PARENTS, so even a
goal-blind arm shows some across-category spread purely from which molecules sit where.
`rules_frequent` supplies that null BY CONSTRUCTION: it has no objective parameter, so 100% of its
spread is parent composition. An arm is evidence of goal-conditioning only insofar as its spread
EXCEEDS the goal-blind arm's on the same queries.

Categories are keyword-defined and DECLARED IN SOURCE below before any result was read, because a
category boundary is the same kind of free parameter as a stratum boundary. A query may match
several categories and is counted in each, never collapsed to one.

POLICY: Morgan r=2, 2048 bits, chirality ON; Bemis-Murcko via MolToSmiles, stereo PRESERVED.
"""
import argparse
import collections
import json
import re
import statistics

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"

#: DECLARED BEFORE ANY RESULT. Keyword -> category, matched case-insensitively on the objective.
CATEGORIES = {
    "potency":     r"potenc|affinit|inhibitor|ic50|ki\b|binding|more active|inhibitory",
    "selectivity": r"selectiv|off-target|subtype|isoform|specificity",
    "adme_pk":     r"half-life|clearance|microsom|metabolic|stability|bioavail|exposure|"
                   r"pharmacokinet|\bpk\b|hepatic|cyp",
    "safety_tox":  r"herg|toxic|liabilit|reactive|mutagen|genotox|cardiotox|safety",
    "physchem":    r"solubil|lipophil|logp|logd|permeab|polar surface",
    "synthesis":   r"synthes|synthetic|simplif|scalab|route",
}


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


def char(pm, mols):
    """Edit character of one query's products. One value per query -> equal query weighting."""
    if pm is None or not mols:
        return None
    pf, ps = fp(pm), scaf(pm)
    ph, pw = pm.GetNumHeavyAtoms(), Descriptors.MolWt(pm)
    t = [DataStructs.TanimotoSimilarity(pf, fp(m)) for m in mols]
    dh = [m.GetNumHeavyAtoms() - ph for m in mols]
    dw = [Descriptors.MolWt(m) - pw for m in mols]
    sr = [scaf(m) == ps for m in mols]
    return {"tanimoto": statistics.median(t), "d_heavy": statistics.median(dh),
            "d_mw": statistics.median(dw), "scaffold_retained": sum(sr) / len(sr)}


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
    ap.add_argument("--null-arm", required=True, help="the GOAL-BLIND arm supplying the null")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    pcan = {q: canon(v["parent_smiles"]) for q, v in panel.items()}

    cat_of = collections.defaultdict(list)
    for q, v in panel.items():
        o = (v.get("objective") or "").lower()
        for c, pat in CATEGORIES.items():
            if re.search(pat, o):
                cat_of[c].append(q)

    print("=" * 96)
    print("OBJECTIVE-CONDITIONING TEST -- %s, K=%d" % (a.panel_name, a.k))
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAFFOLD_POLICY)
    print("   CATEGORIES declared in source before any result was read; a query may match")
    print("   several and is counted in each, never collapsed to one.")
    print("   NULL ARM: %s -- it takes NO objective parameter, so 100%% of its across-category" % a.null_arm)
    print("   spread is PARENT COMPOSITION. An arm shows goal-conditioning only insofar as its")
    print("   spread EXCEEDS the null arm's on the same queries.")
    print("=" * 96)
    print()
    print("   category membership (of %d queries):" % len(panel))
    for c in CATEGORIES:
        print("      %-14s %4d" % (c, len(cat_of[c])))
    uncat = [q for q in panel if not any(q in cat_of[c] for c in CATEGORIES)]
    print("      %-14s %4d  (matched no category -- reported, not dropped silently)"
          % ("UNCATEGORISED", len(uncat)))

    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        arms[lab] = load(path)
    if a.null_arm not in arms:
        raise SystemExit("REFUSED: null arm %r is not among the arms" % a.null_arm)

    percat = {}
    for lab, st in arms.items():
        ch = {}
        for q, v in panel.items():
            if q not in st:
                continue
            ms = []
            for s in st[q][:a.k]:
                c = canon(s)
                if c and c != pcan[q]:
                    m = mol(c)
                    if m:
                        ms.append(m)
            c0 = char(pmol[q], ms)
            if c0:
                ch[q] = c0
        percat[lab] = ch

    axes = ("tanimoto", "d_heavy", "d_mw", "scaffold_retained")
    doc = {"panel": a.panel_name, "k": a.k, "null_arm": a.null_arm,
           "categories": {c: len(cat_of[c]) for c in CATEGORIES},
           "uncategorised": len(uncat),
           "policies": {"fingerprint": FP_POLICY, "scaffold": SCAFFOLD_POLICY}, "arms": {}}

    # matched query population: queries every arm scored, so spreads are comparable
    common = set.intersection(*[set(percat[l]) for l in arms])
    print()
    print("   MATCHED population scored by every arm: %d queries" % len(common))

    print()
    print("   ACROSS-CATEGORY SPREAD (max - min of per-category medians), matched queries")
    print("      %-16s %-12s %-12s %-12s %-12s" % ("arm", "tanimoto", "d_heavy", "d_mw", "scafRet"))
    spreads = {}
    for lab in arms:
        ch = percat[lab]
        row, sp = [], {}
        for k in axes:
            meds = []
            for c in CATEGORIES:
                vals = [ch[q][k] for q in cat_of[c] if q in ch and q in common]
                if len(vals) >= 5:
                    meds.append(statistics.median(vals))
            if len(meds) >= 2:
                s = max(meds) - min(meds)
                sp[k] = s
                row.append("%-12.4f" % s)
            else:
                row.append("%-12s" % "--")
        spreads[lab] = sp
        print("      %-16s %s" % (lab, " ".join(row)))
        doc["arms"][lab] = {"spread": sp}

    print()
    print("   SPREAD RELATIVE TO THE GOAL-BLIND NULL (arm / %s)" % a.null_arm)
    print("      %-16s %-12s %-12s %-12s %-12s" % ("arm", "tanimoto", "d_heavy", "d_mw", "scafRet"))
    nul = spreads[a.null_arm]
    for lab in arms:
        if lab == a.null_arm:
            continue
        row = []
        for k in axes:
            if k in spreads[lab] and nul.get(k):
                row.append("%-12.2f" % (spreads[lab][k] / nul[k]))
            else:
                row.append("%-12s" % "--")
        print("      %-16s %s" % (lab, " ".join(row)))
        doc["arms"][lab]["ratio_to_null"] = {
            k: (spreads[lab][k] / nul[k]) for k in axes if k in spreads[lab] and nul.get(k)}

    print()
    print("   READING: a ratio near or below 1.0 means the arm's edits vary across objective")
    print("   categories NO MORE than a method that cannot read the objective -- i.e. no")
    print("   detectable goal-conditioning. A ratio well above 1.0 is the positive signal.")
    print("   This bounds conditioning from ABOVE only: an arm could read the goal and still")
    print("   propose similar edits, so a low ratio is consistent with weak conditioning OR")
    print("   with conditioning that does not change these four descriptors.")
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
