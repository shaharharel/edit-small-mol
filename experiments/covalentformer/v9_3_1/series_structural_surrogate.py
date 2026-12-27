#!/usr/bin/env python3
"""EXPLORATORY: a structure-defined SURROGATE for series recovery. NOT verified series membership.

Verified series recovery (level S) is UNOBTAINABLE and stays so: no series field exists in any
panel-side table. Upstream carries `pair_basis == 'stated_series'` on 883 rows over 63 papers, but
that is a BASIS FLAG, not a series IDENTITY -- it records that a pair was formed on the basis of an
author-stated series without recording WHICH series, and with up to 77 such pairs in one publication
nothing separates series A from series B.

This metric therefore does NOT attempt to recover that. It measures a different, structurally defined
quantity and is labelled as such in every cell:

    S_struct(query) = references in the SAME PUBLICATION that share a Bemis-Murcko scaffold with at
                      least one of that query's own direct references.

So it widens D toward P along a structural axis instead of a bibliographic one. It is a SURROGATE and
it can disagree with an author-stated series in BOTH directions:
  - over-group: two chemically distinct series built on one scaffold merge into one
  - under-group: an author-stated series whose members change scaffold splits apart
Neither error is estimable without the identity the panel lacks, so no agreement figure is offered.

Controls printed beside every result, because a surrogate that silently degenerates is worse than no
surrogate:
  - D subset S_struct subset P containment is ASSERTED, not assumed
  - the group-size distribution is printed: if S_struct approaches P, the metric has collapsed into
    same-paper recovery and says nothing new, and that is reported rather than hidden
  - the publication-id join is reported with its matched count; zero REFUSES

Fingerprint/scaffold policy travels with the numbers: scaffolds are Bemis-Murcko via MolToSmiles with
stereochemistry PRESERVED; a ring-free parent yields the EMPTY STRING, kept distinct from None
(unparseable), which is counted separately and never merged.
"""
import argparse, collections, json, os

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
KS = (1, 5, 10, 20)


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def scaf(smi):
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None:
        return None                       # unparseable: distinct from ring-free
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def load_arm(path):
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
    ap.add_argument("--paper-sets", required=True,
                    help="JSON: paper_id -> [reference smiles] (the same corpus P is built from)")
    ap.add_argument("--restrict")
    ap.add_argument("--population-name", default="full_panel")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    if a.restrict:
        ids = [l.strip() for l in open(a.restrict) if l.strip()]
        miss = [q for q in ids if q not in panel]
        if miss:
            raise SystemExit("REFUSED: %d of %d restrict ids absent from the panel (first %s)"
                             % (len(miss), len(ids), miss[0]))
        panel = {q: panel[q] for q in ids}

    papers = json.load(open(a.paper_sets))
    # POSITIVE CONTROL on the publication join: an unmatched join returns empty series for every
    # query, which is indistinguishable from a panel whose series add nothing.
    pids = {v.get("paper_id") for v in panel.values()}
    matched = len(pids & set(papers))
    print("=" * 112)
    print("EXPLORATORY structure-defined SERIES SURROGATE -- NOT verified series membership")
    print("   population %s · %d queries" % (a.population_name, len(panel)))
    print("   publication join: %d of %d panel publications matched in the reference corpus"
          % (matched, len(pids)))
    if matched == 0:
        raise SystemExit("REFUSED: the publication join matched NOTHING. Every S_struct would be "
                         "empty, which is indistinguishable from a surrogate that adds nothing.")
    print("   scaffold policy: Bemis-Murcko via MolToSmiles, stereo PRESERVED; ring-free -> EMPTY "
          "STRING (kept distinct from None)")
    print("=" * 112)

    D, Sx, P = {}, {}, {}
    ring_free = unparseable = 0
    for q, v in panel.items():
        d = {x for x in (canon(r) for r in v["direct"]) if x}
        pid = v.get("paper_id")
        pool = {x for x in (canon(r) for r in papers.get(pid, [])) if x}
        dsc = set()
        for r in d:
            s = scaf(r)
            if s is None:
                unparseable += 1
            else:
                if s == "":
                    ring_free += 1
                dsc.add(s)
        sx = {r for r in pool if scaf(r) in dsc} | d
        D[q], Sx[q], P[q] = d, sx, pool | d
        assert d <= sx <= P[q], "containment D subset S_struct subset P violated on %s" % q

    gs = sorted(len(Sx[q]) for q in panel)
    gd = sorted(len(D[q]) for q in panel)
    gp = sorted(len(P[q]) for q in panel)
    med = lambda L: L[len(L) // 2] if L else None
    print("   group sizes (median / max):  D %s/%s   S_struct %s/%s   P %s/%s"
          % (med(gd), max(gd or [0]), med(gs), max(gs or [0]), med(gp), max(gp or [0])))
    collapsed = sum(1 for q in panel if Sx[q] == P[q])
    print("   queries where S_struct == P (the surrogate has COLLAPSED into same-paper): %d of %d"
          % (collapsed, len(panel)))
    print("   references whose scaffold is ring-free (EMPTY string, a real answer): %d · "
          "unparseable (None, counted not merged): %d" % (ring_free, unparseable))
    print()

    doc = {"metric": "structure_defined_series_SURROGATE",
           "NOT": "verified series membership; level S remains UNOBTAINABLE (no series field exists)",
           "population": a.population_name, "n_queries": len(panel),
           "publication_join_matched": matched, "publication_join_total": len(pids),
           "group_size_median": {"D": med(gd), "S_struct": med(gs), "P": med(gp)},
           "queries_where_surrogate_collapsed_into_P": collapsed, "arms": {}}

    print("   %-22s %6s %12s %12s %12s   (counts over %d queries)"
          % ("arm", "K", "D exact", "S_struct", "P paper", len(panel)))
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        st = load_arm(path)
        budget = min((len(v) for v in st.values()), default=0)
        doc["arms"][lab] = {"budget": budget, "k": {}}
        for K in KS:
            if K > budget:
                print("   %-22s %6s %s" % (lab, "K=%d" % K,
                                           "UNAVAILABLE: budget is K=%d; K=%d never generated"
                                           % (budget, K)))
                doc["arms"][lab]["k"]["K%d" % K] = {"status": "UNAVAIL", "budget": budget}
                continue
            d = s = p = 0
            for q in panel:
                prods = {c for c in (canon(x) for x in st.get(q, [])[:K]) if c}
                d += 1 if prods & D[q] else 0
                s += 1 if prods & Sx[q] else 0
                p += 1 if prods & P[q] else 0
            assert d <= s <= p, "recovery must respect D <= S_struct <= P"
            print("   %-22s %6s %12s %12s %12s"
                  % (lab, "K=%d" % K, "%d/%d" % (d, len(panel)),
                     "%d/%d" % (s, len(panel)), "%d/%d" % (p, len(panel))))
            doc["arms"][lab]["k"]["K%d" % K] = {"status": "OK", "D": d, "S_struct": s, "P": p,
                                                "n": len(panel)}
    print()
    print("   READ AS: a structural widening of D, not as series recovery. The surrogate cannot be")
    print("   checked against an author-stated series, because the identity that would check it is")
    print("   exactly what the panel lacks -- so NO agreement figure is offered in either direction.")
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
