#!/usr/bin/env python3
"""Does exposure still predict recovery WITHIN matched transformation bands?

This is the stratified version of a confound this project measured rather than assumed: exposed
references are MMP-like BY CONSTRUCTION -- literature scaffold retention 0.756 against 0.301 (2.51x)
and MMP-like share 0.902 against 0.499 (1.81x). Being an exact directed pair in an MMP corpus
REQUIRES being MMP-like, so any arm favouring small conservative edits looks exposed whether or not it
trained on the pairs.

The question that confound raises: is mol2mol's 12.6x exposed-vs-unexposed recovery gap just the
MMP-likeness of the exposed stratum? If so, matching on transformation character should remove it.

    band            the transformation from parent to THAT reference
    mmp_like        Tanimoto >= 0.6 AND |d heavy atoms| <= 8
    sim             Tanimoto band, Morgan r=2/2048/chirality ON
    scaffold        Bemis-Murcko (stereo preserved) retained or changed
    multiplicity    how many direct references the query holds

Within each band, recovery is computed SEPARATELY on exposed and unexposed references, with the
denominator being the queries holding >= 1 reference in that (band, exposure) cell. A query can
appear in both exposure columns of the same band.

CLAIM LEVEL: published-corpus overlap. **Checkpoint membership is UNKNOWN** -- the prior ships no
pair list, so membership is not available at any confidence and is never reported.

Cells below MIN_N queries report the COUNT and withhold the RATE -- the count is exact and the rate
is not, and blanking the whole cell would make a withheld band indistinguishable from an empty one.
"""
import argparse
import collections
import json

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
MIN_N = 10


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
    ap.add_argument("--ref-split", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    rs = json.load(open(a.ref_split))["per_query"]
    parent = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}

    # classify every labelled reference by its transformation character
    bands = collections.defaultdict(lambda: collections.defaultdict(set))   # band -> exp -> {(q,ref)}
    nref = {q: len(rs[q]["references"]) for q in panel}
    for q in panel:
        if pmol[q] is None:
            continue
        pf = fp(pmol[q])
        ps = scaf(pmol[q])
        for r in rs[q]["references"]:
            rc = r["reference_canonical"]
            rm = mol(rc)
            if rm is None:
                continue
            t = DataStructs.TanimotoSimilarity(pf, fp(rm))
            dh = rm.GetNumHeavyAtoms() - pmol[q].GetNumHeavyAtoms()
            e = "exposed" if r["exposed"] else "unexposed"
            key = (q, rc)
            bands["ALL"][e].add(key)
            bands["mmp_like" if (t >= 0.6 and abs(dh) <= 8) else "not_mmp_like"][e].add(key)
            bands["sim>=0.8" if t >= 0.8 else ("sim_0.6-0.8" if t >= 0.6 else "sim<0.6")][e].add(key)
            bands["scaf_retained" if scaf(rm) == ps else "scaf_changed"][e].add(key)
            bands["refs_1" if nref[q] == 1 else ("refs_2-3" if nref[q] <= 3 else "refs_4+")][e].add(key)

    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        arms[lab] = load(path)

    print("=" * 108)
    print("EXPOSURE WITHIN MATCHED TRANSFORMATION BANDS  ·  K=%d  ·  membership: UNKNOWN" % a.k)
    print("   Exposed refs are MMP-like BY CONSTRUCTION (2.51x retention, 1.81x MMP-like).")
    print("   If the exposure gap is only that confound, matching on band should REMOVE it.")
    print("=" * 108)
    hdr = "   %-16s %7s %7s" % ("band", "refs_un", "refs_ex")
    for lab in arms:
        hdr += " | %-21s" % lab
    print(hdr)
    print("   %-16s %7s %7s" % ("", "", "") + "".join(
        " | %-10s %-10s" % ("unexp", "exposed") for _ in arms))

    doc = {"k": a.k, "membership": "UNKNOWN", "claim_level": "published_corpus_overlap", "bands": {}}
    order = ["ALL", "mmp_like", "not_mmp_like", "sim>=0.8", "sim_0.6-0.8", "sim<0.6",
             "scaf_retained", "scaf_changed", "refs_1", "refs_2-3", "refs_4+"]
    for b in order:
        if b not in bands:
            continue
        line = "   %-16s %7d %7d" % (b, len(bands[b]["unexposed"]), len(bands[b]["exposed"]))
        doc["bands"][b] = {"n_refs": {e: len(bands[b][e]) for e in ("unexposed", "exposed")},
                           "arms": {}}
        for lab, st in arms.items():
            cells = []
            for e in ("unexposed", "exposed"):
                qs = sorted({q for q, _ in bands[b][e]})
                tgt = collections.defaultdict(set)
                for q, r in bands[b][e]:
                    tgt[q].add(r)
                h = 0
                for q in qs:
                    got = {c for c in (canon(x) for x in st.get(q, [])[:a.k]) if c}
                    got.discard(parent[q])
                    h += 1 if (got & tgt[q]) else 0
                doc["bands"][b]["arms"].setdefault(lab, {})[e] = {"hits": h, "n": len(qs)}
                if len(qs) < MIN_N:
                    cells.append("%d/%d THIN" % (h, len(qs)))
                else:
                    cells.append("%d/%d %.0f%%" % (h, len(qs), 100.0 * h / len(qs)))
            line += " | %-10s %-10s" % (cells[0], cells[1])
        print(line)

    print()
    print("   Cells marked THIN report the COUNT and withhold the RATE (n < %d queries); the count is"
          % MIN_N)
    print("   exact and the rate is not. A withheld band must not read as an empty one.")

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
