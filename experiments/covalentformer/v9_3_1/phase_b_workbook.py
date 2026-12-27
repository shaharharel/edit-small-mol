#!/usr/bin/env python3
"""Phase B workbook, Sections A and B, on the FROZEN 100-query panel.

Panel: E2Dev_REASONING_100_v1, query_ids_sha256 ddbe10b2dc13b7cc -- PINNED and VERIFIED by
recomputation (newline-joining the sorted ids reproduces the pin). NOT rebuilt: it was frozen at
K-agnostic QUERY level and committed before two arms had any results, so the selection is provably
independent of them, and reselecting would destroy that property.

Section A (literature recovery) and the shared Section-B metrics come from already-computed
artifacts -- this script RECOMPUTES NEITHER. It computes only the two metrics defined in
METRIC_DEFINITIONS_B.v1.frozen.md, which were written down BEFORE they were computed:

    improvement over parent   maxTan(product, refs) - maxTan(parent, refs). A STRUCTURAL PROXY: this
                              panel carries NO potency outcome, so it cannot mean improved activity.
                              Parent is the zero point by construction.
    transformation diversity  distinct (sign(d_heavy), d_rings, scaffold_changed) signatures per
                              query. A LOWER BOUND on edit variety, deliberately coarse, and
                              deliberately not a chemical taxonomy.

Sections C and D are reasoning-owner's and E is train-owner's: they render PENDING, never absent.
Arms with no E2Dev stream render with the REASON rather than as a zero. Test-Full and Test-Clean are
sealed and appear nowhere.
"""
import argparse
import collections
import json
import statistics

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
KS = (1, 5, 10, 20)
PANEL_PIN = "ddbe10b2dc13b7cc"

# Arms the workbook asks for that have NO E2Dev stream here. Rendered with the reason, never as 0.
NO_STREAM = {
    "M2": "no E2Dev stream on this machine; the only M2 panel file is E1Dev (46 queries, K=50, "
          "ZERO overlap with the E2Dev panel) despite being named PANEL_M2_complete.json",
    "M4": "does not exist yet",
    "M5": "does not exist yet",
    "MolOptAgent-7B": "no E2Dev stream on this machine",
    "Qwen3-8B": "no E2Dev stream on this machine",
    "M0-HSY_frozen_reasoning": "PARTIAL: 8 of 12 shards (reconciled 8-for-8 against the source); "
                               "not scored here, and no zero characterised until the panel completes",
}
SECTION_CD_PENDING = ("plausibility", "coherence", "strategy_impl", "intervention")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--frozen-panel", required=True)
    ap.add_argument("--section-a", required=True)
    ap.add_argument("--section-b-base", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    fz = json.load(open(a.frozen_panel))
    import hashlib
    qids = sorted(fz["query_ids"])
    h = hashlib.sha256("\n".join(qids).encode()).hexdigest()[:16]
    if h != PANEL_PIN:
        raise SystemExit("REFUSED: frozen panel hash %s != pinned %s. The panel must not be "
                         "rebuilt or reselected." % (h, PANEL_PIN))
    print("=" * 120)
    print("PHASE B WORKBOOK -- Sections A and B  ·  panel E2Dev_REASONING_100_v1")
    print("   query_ids_sha256 %s  VERIFIED by recomputation (not read off the label)" % h)
    print("   %d queries · %d publications · max %s per paper · %d exposure x objective cells, all "
          "non-empty" % (len(qids), fz.get("n_distinct_papers_selected"),
                         fz.get("max_queries_from_one_paper"), len(fz.get("cells") or {})))
    print("   Frozen at K-agnostic QUERY level, committed BEFORE two arms had results: the")
    print("   selection is provably independent of them and is NOT rebuilt here.")
    print("=" * 120)

    panel = {q: v for q, v in json.load(open(a.panel)).items() if q in set(qids)}
    parent = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    refs = {q: [x for x in (canon(r) for r in v["direct"]) if x] for q, v in panel.items()}
    rfp = {q: [fp(mol(r)) for r in refs[q] if mol(r)] for q in panel}
    pbest = {}
    for q in panel:
        pbest[q] = max((DataStructs.TanimotoSimilarity(fp(pmol[q]), r) for r in rfp[q]),
                       default=None) if pmol[q] is not None else None

    A = json.load(open(a.section_a))
    B = json.load(open(a.section_b_base))
    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        arms[lab] = load(path)

    # ---- the two NEW metrics, per the frozen definitions
    newm = {}
    for lab, st in arms.items():
        budget = min((len(v) for v in st.values()), default=0)
        newm[lab] = {"budget": budget}
        for K in KS:
            if K > budget:
                newm[lab]["K%d" % K] = {"status": "UNAVAIL",
                                        "reason": "budget is K=%d; K=%d was never generated"
                                                  % (budget, K)}
                continue
            impr, sigs_per_q, nprod = [], [], []
            for q in panel:
                if pmol[q] is None or pbest[q] is None:
                    continue
                prods = []
                for x in st.get(q, [])[:K]:
                    c = canon(x)
                    if c and c != parent[q]:
                        prods.append(c)
                if not prods:
                    continue
                sg = set()
                for c in prods:
                    m = mol(c)
                    if m is None:
                        continue
                    best = max((DataStructs.TanimotoSimilarity(fp(m), r) for r in rfp[q]),
                               default=None)
                    if best is not None:
                        impr.append(best - pbest[q])
                    dh = m.GetNumHeavyAtoms() - pmol[q].GetNumHeavyAtoms()
                    dr = (Chem.rdMolDescriptors.CalcNumRings(m)
                          - Chem.rdMolDescriptors.CalcNumRings(pmol[q]))
                    sg.add(((dh > 0) - (dh < 0), dr, scaf(m) != scaf(pmol[q])))
                if sg:
                    sigs_per_q.append(len(sg))
                    nprod.append(len(prods))
            newm[lab]["K%d" % K] = {
                "status": "OK",
                "n_products_scored": len(impr),
                "impr_rate": round(sum(1 for x in impr if x > 0) / len(impr), 4) if impr else None,
                "impr_med": round(statistics.median(impr), 4) if impr else None,
                "trans_div": statistics.median(sigs_per_q) if sigs_per_q else None,
                "trans_div_norm": round(statistics.median(
                    [s / n for s, n in zip(sigs_per_q, nprod)]), 4) if sigs_per_q else None}

    # ---- render
    doc = {"panel_id": "E2Dev_REASONING_100_v1", "query_ids_sha256": h, "n_queries": len(qids),
           "definitions": "METRIC_DEFINITIONS_B.v1.frozen.md", "sections": {}}
    for K in KS:
        print("\n" + "#" * 120)
        print("K=%d" % K)
        print("#" * 120)
        print("SECTION A -- literature recovery (n=100)")
        print("   %-24s %9s %9s %10s %9s %9s" % ("arm", "S series", "P paper", "E episode",
                                                 "recall", "D exact"))
        for lab in list(arms) + sorted(NO_STREAM):
            if lab in NO_STREAM:
                print("   %-24s %s" % (lab, "PENDING/ABSENT -- " + NO_STREAM[lab][:78]))
                continue
            ak = (A.get("arms", {}).get(lab, {}).get("k", {}) or {}).get(str(K))
            bk = (B.get("arms", {}).get(lab, {}).get("k", {}) or {}).get(str(K), {})
            if not ak or not isinstance(ak, dict) or "D" not in ak:
                print("   %-24s %9s %9s %10s %9s %9s"
                      % (lab, "UNOBTAIN", "UNAVAIL", "UNAVAIL", "UNAVAIL", "UNAVAIL"))
                continue
            rec = bk.get("reference_recall")
            print("   %-24s %9s %9s %10s %9s %9s"
                  % (lab, "UNOBTAIN", "%d/%d" % (ak["P"], ak["n"]),
                     "%d/%d" % (ak["E"], ak["n"]),
                     ("%.4f" % rec) if rec is not None else "UNAVAIL",
                     "%d/%d" % (ak["D"], ak["n"])))
            doc["sections"].setdefault("A", {}).setdefault(lab, {})["K%d" % K] = {
                "S": "UNOBTAINABLE", "P": [ak["P"], ak["n"]], "E": [ak["E"], ak["n"]],
                "D": [ak["D"], ak["n"]], "reference_recall": rec}

        print("\nSECTION B -- generation (n=100)")
        print("   %-24s %7s %5s %7s %7s %8s %7s %15s %7s %8s %6s"
              % ("arm", "valid", "U_K", "divers", "parcpy", "scafALL", "NOVEL",
                 "maxTan vs NULL", "impr_r", "impr_med", "tdiv"))
        for lab in list(arms) + sorted(NO_STREAM):
            if lab in NO_STREAM:
                print("   %-24s %s" % (lab, "PENDING/ABSENT -- " + NO_STREAM[lab][:78]))
                continue
            bk = (B.get("arms", {}).get(lab, {}).get("k", {}) or {}).get(str(K))
            nk = newm[lab].get("K%d" % K, {})
            if not bk or not isinstance(bk, dict) or "scaffold_hits" not in bk \
                    or nk.get("status") != "OK":
                print("   %-24s %s" % (lab, "UNAVAIL -- " + nk.get("reason", "K above budget")))
                continue
            v = B["arms"][lab]["validity"]["rate"]
            print("   %-24s %7.4f %5s %7s %7.4f %8s %7s %15s %7s %8s %6s"
                  % (lab, v, bk["unique_non_parent_median"],
                     ("%.4f" % bk["internal_diversity_median"])
                     if bk.get("internal_diversity_median") is not None else "--",
                     bk["parent_copy_rate"],
                     "%d/%d" % (bk["scaffold_hits"], bk["n"]),
                     "%d/%d" % (bk["novel_scaffold_hits"], bk["novel_n"]),
                     "%.4f vs %.4f" % (bk["parent_rel_maxtan_median"], bk["parent_null_median"]),
                     nk["impr_rate"], nk["impr_med"], nk["trans_div"]))
            doc["sections"].setdefault("B", {}).setdefault(lab, {})["K%d" % K] = dict(bk, **nk)
        print("   SECTIONS C/D (reasoning-owner): %s -- PENDING, not absent"
              % ", ".join(SECTION_CD_PENDING))
        print("   SECTION E (train-owner): PENDING, not absent")

    print("\n" + "-" * 120)
    print("   S series is UNOBTAINABLE on both panels: no series field exists. Never 0, never blank.")
    print("   K=20 is a free PREFIX of the K=50 streams and UNAVAIL for the K=10 arms -- never 0 and")
    print("   never repeated from K=10. maxTan NEVER ranks arms: the NULL is in the same cell.")
    print("   impr_* is a STRUCTURAL PROXY -- this panel has NO potency outcome. See the frozen")
    print("   definitions. tdiv is a LOWER BOUND on edit variety, deliberately not a taxonomy.")
    print("   Test-Full and Test-Clean are SEALED and appear nowhere in this workbook.")
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
