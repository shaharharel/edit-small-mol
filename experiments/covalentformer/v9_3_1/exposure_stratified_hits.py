#!/usr/bin/env python3
"""Does mol2mol's literature-matching HIT profile survive removing exposed references?

Finding 66 measured that mol2mol's successful edits reproduce the literature's size change
(+30.03 vs +33.03 Da) while M1's and M3's sit at exactly 0.00. Finding 69 pre-registered that this
"changes MEANING not magnitude" if those hits are retrieved training pairs. This is the test.

  IF retrieval drives the match -> mol2mol's EXPOSED hits match the literature more closely than
     its UNEXPOSED hits, and the unexposed ones look more like the trained arms' near-zero profile.
  IF the match is a genuine property of its edit distribution -> the two look the SAME and F66
     survives, REFUTING the F69 pre-registration.

STRUCTURAL LIMIT, stated rather than worked around. The exposure split carries per-query
`n_exposed` / `n_unexposed` COUNTS, not which individual reference is exposed. So a hit is
attributable only on a PURE query:

    stratum 'unexposed' (337 queries, n_exposed == 0)  -> any hit here is an UNEXPOSED recovery
    stratum 'exposed'   ( 21 queries, n_unexposed == 0) -> any hit here is an EXPOSED recovery
    stratum 'mixed'     ( 23 queries)                   -> NOT ATTRIBUTABLE at reference level

Mixed hits are reported as unattributable and are NOT folded into either column. Assigning them
would be inventing a measurement, and assigning them to whichever column improves the story would
be tuning the stratification after seeing the result.

MIN_N applies to EACH CELL separately; below it medians are WITHHELD, never printed from a handful.
Claim level is PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership, and the unexposed
column is a LOWER BOUND on contamination removal, not a clean room.

POLICY: Morgan r=2 / 2048 bits / chirality ON; Bemis-Murcko via MolToSmiles, stereo PRESERVED.
"""
import argparse
import collections
import json
import statistics

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
MIN_N = 8
FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON"


def mol(s):
    return Chem.MolFromSmiles(str(s)) if s else None


def canon(s):
    m = mol(s)
    return Chem.MolToSmiles(m) if m else None


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)


def scafsmi(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def char(pm, cm):
    return {"t": DataStructs.TanimotoSimilarity(fp(pm), fp(cm)),
            "dh": cm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms(),
            "dmw": Descriptors.MolWt(cm) - Descriptors.MolWt(pm),
            "sr": 1 if scafsmi(cm) == scafsmi(pm) else 0,
            "mmp": 1 if (DataStructs.TanimotoSimilarity(fp(pm), fp(cm)) >= 0.6
                         and abs(cm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms()) <= 8) else 0}


def summarise(vals):
    """Always report the COUNT; withhold only the MEDIANS below MIN_N.

    Returning a bare None for a small cell conflates "withheld because n < 8" with "no hits in
    this cell", and a consumer reading the field gets None in both cases -- the absent-versus-zero
    failure inside the artifact rather than in a reader. MIN_N exists because a median over a
    handful is unreliable, NOT because the count is: n=2 is a perfectly good count and a useless
    median. So the count always ships and `withheld` says why the statistics do not.
    """
    if len(vals) < MIN_N:
        return {"n": len(vals), "withheld": "n < MIN_N %d; count is exact, medians withheld" % MIN_N}
    return {"n": len(vals), "withheld": None,
            "t": statistics.median(v["t"] for v in vals),
            "dh": statistics.median(v["dh"] for v in vals),
            "dmw": statistics.median(v["dmw"] for v in vals),
            "sr": sum(v["sr"] for v in vals) / len(vals),
            "mmp": sum(v["mmp"] for v in vals) / len(vals)}


def row(lab, s):
    if s is None:
        return "   %-34s      -  no molecules in this cell at all" % lab
    if s.get("withheld"):
        return ("   %-34s %5d  medians WITHHELD (n < %d) -- the COUNT is exact"
                % (lab, s["n"], MIN_N))
    return ("   %-34s %5d  %6.3f  %+6.1f  %+8.2f   %5.3f   %5.3f"
            % (lab, s["n"], s["t"], s["dh"], s["dmw"], s["sr"], s["mmp"]))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--ref-split", help="reference-level exposure labels; when given, every hit is "
                    "attributed by its OWN recovered reference rather than by its query's stratum, "
                    "which removes the mixed-query unattributable column entirely")
    ap.add_argument("--arm", action="append", required=True, help="LABEL=path[#method_id]")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    split = json.load(open(a.split))["queries"]
    missing = [q for q in panel if q not in split]
    if missing:
        raise SystemExit("REFUSED: %d panel queries absent from the exposure split" % len(missing))

    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    pcan = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    refs = {q: {c for c in (canon(r) for r in v["direct"]) if c} for q, v in panel.items()}

    print("=" * 104)
    print("EXPOSURE-STRATIFIED HIT PROFILE -- does the literature match survive removing exposed refs?")
    print("   fingerprint: %s · claim level: PUBLISHED-CORPUS OVERLAP, not checkpoint membership" % FP_POLICY)
    print("   the UNEXPOSED column is a LOWER BOUND on contamination removal, not a clean room")
    if a.ref_split:
        print("   K=%d · attribution is PER-REFERENCE: every hit is classed by the exposure of the "
              "reference it recovered" % a.k)
    else:
        print("   K=%d · attribution is PER-QUERY: mixed-stratum hits are NOT ATTRIBUTABLE and are "
              "reported apart" % a.k)
    print("=" * 104)
    print("   %-34s %5s  %6s  %6s  %8s   %5s   %5s"
          % ("group", "n", "Tanim", "dHeavy", "dMW", "scfRet", "MMPlk"))

    # the literature target, split the same way
    lit = {"unexposed": [], "exposed": [], "mixed": []}
    for q, v in panel.items():
        if pmol[q] is None:
            continue
        for r in refs[q]:
            rm = mol(r)
            if rm is not None:
                lit[split[q]["stratum"]].append(char(pmol[q], rm))
    allit = lit["unexposed"] + lit["exposed"] + lit["mixed"]
    print(row("LITERATURE all refs", summarise(allit)))
    print(row("LITERATURE on unexposed queries", summarise(lit["unexposed"])))
    print(row("LITERATURE on exposed queries", summarise(lit["exposed"])))
    print()

    doc = {"k": a.k, "policy": FP_POLICY,
           "claim_level": "published_corpus_overlap",
           "literature": {"all": summarise(allit),
                          "unexposed_queries": summarise(lit["unexposed"]),
                          "exposed_queries": summarise(lit["exposed"])},
           "arms": {}}

    # Per-reference exposure, when supplied. `reference_canonical` is the join key the labels
    # declare; the raw panel SMILES is NOT it. On this panel the two coincide on all 1,379
    # references -- CHECKED rather than assumed, which is what licenses joining on either.
    refexp = None
    if a.ref_split:
        rs = json.load(open(a.ref_split))
        refexp = {}
        for q, v in rs["per_query"].items():
            for r in v["references"]:
                refexp[(q, r["reference_canonical"])] = bool(r["exposed"])
        tal = collections.Counter(
            r["category"] for v in rs["per_query"].values() for r in v["references"])
        print("   reference-level labels: %d refs, tally %s"
              % (len(refexp), dict(sorted(tal.items()))))
        if dict(tal) != rs["reference_tally"]:
            raise SystemExit("REFUSED: recomputed reference tally disagrees with the file's own")
        print("   -> every hit is attributed by its OWN reference; no unattributable column\n")

    for spec in a.arm:
        lab, path = spec.split("=", 1)
        st = load(path)
        groups = {"unexposed": [], "exposed": [], "mixed": []}
        nq = {"unexposed": 0, "exposed": 0, "mixed": 0}
        unresolved = 0
        for q in panel:
            if q not in st or pmol[q] is None:
                continue
            got = {c for c in (canon(x) for x in st[q][:a.k]) if c}
            got.discard(pcan[q])
            m = got & refs[q]
            if not m:
                continue
            nq[split[q]["stratum"]] += 1
            for x in m:
                xm = mol(x)
                if xm is None:
                    continue
                if refexp is not None:
                    e = refexp.get((q, x))
                    if e is None:
                        unresolved += 1
                        continue
                    groups["exposed" if e else "unexposed"].append(char(pmol[q], xm))
                else:
                    groups[split[q]["stratum"]].append(char(pmol[q], xm))
        tot = sum(len(v) for v in groups.values())
        mode = "per-REFERENCE" if refexp is not None else "per-QUERY stratum"
        print("   %s -- %d hit molecules over %d queries, attributed %s"
              % (lab, tot, sum(nq.values()), mode))
        if unresolved:
            print("      %d recovered molecules did NOT resolve to a labelled reference -- "
                  "reported, not dropped silently" % unresolved)
        print(row("  %s UNEXPOSED hits" % lab, summarise(groups["unexposed"])))
        print(row("  %s EXPOSED hits" % lab, summarise(groups["exposed"])))
        if refexp is None:
            print(row("  %s MIXED (unattributable)" % lab, summarise(groups["mixed"])))
        print()
        doc["arms"][lab] = {"n_hit_molecules": tot, "queries_by_stratum": nq,
                            "attribution": mode, "unresolved": unresolved,
                            "unexposed": summarise(groups["unexposed"]),
                            "exposed": summarise(groups["exposed"]),
                            "mixed_unattributable": (None if refexp is not None
                                                     else summarise(groups["mixed"]))}

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
