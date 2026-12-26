#!/usr/bin/env python
"""Recovery stratified five ways, with every stratum's denominator visible.

The question: is an arm's advantage CONCENTRATED in one stratum (the panel rewards a particular
edit size) or SPREAD across all of them (the arm is simply better here)? Those are different
findings and a pooled Hit@K cannot tell them apart.

Strata, all computed over QUERIES from the reference side:

1. **scaffold retention** -- does the reference share the parent's Bemis-Murcko scaffold
2. **parent-reference similarity** -- Tanimoto(reference, parent), binned
3. **transformation size** -- |heavy atoms(reference) - heavy atoms(parent)|, binned
4. **reasoning availability** -- does the panel record carry a non-empty hypothesis AND strategy
5. **reference multiplicity** -- how many distinct direct references the query has

A query with several references is summarised by its CLOSEST reference for strata 1-3, because
recovery at that query succeeds by matching ANY reference and the easiest one sets the difficulty.
That choice is stated here rather than buried: summarising by the mean would describe a difficulty
no reference actually presents.

**THIN STRATA DO NOT GET A RATE.** Below MIN_QUERIES a stratum prints its count and
`too_thin_to_compare`. With 46 queries a five-way split leaves cells that cannot support a
comparison, and a 1-of-3 printed as 33% invites exactly the reading the denominator forbids.

**SCHEMA IS ENUMERATED PER ARM BEFORE ANYTHING IS CLASSIFIED** (CLAUDE.md, fifth instance): each
stratum reads a different field, and a field absent in one arm yields a clean zero in a stratum
rather than an error. Arms are checked for the fields they need and refused if they lack them.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from sarsmith_eval.baselines.lm.parsing import parse_generation            # noqa: E402
from sarsmith_eval.scoring.metrics import AttemptStream, unique_non_parent  # noqa: E402

MIN_QUERIES = 6          # below this a stratum reports a count, never a rate
K = 50


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def scaffold(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def heavy(s):
    m = Chem.MolFromSmiles(s)
    return m.GetNumHeavyAtoms() if m else None


#: FINGERPRINT POLICY, stated because an unstated one produced a wrong number.
#: Morgan radius 2 / 2048 bits / chirality ON -- the same generator `scoring/metrics._fp` uses,
#: so this table's similarities are on the same scale as Hit, MaxTan and U_K.
#:
#: An earlier version of this file used `Chem.RDKFingerprint` (topological) and reported a
#: per-query-closest median of 0.909, which could not be reconciled with the reviewer's 0.7169.
#: The figures differ by FINGERPRINT, not by aggregation or chirality:
#:
#:     policy                         all 295 refs   per-query closest
#:     RDKFingerprint (topological)         0.8412              0.9093
#:     Morgan r2/2048 chirality ON          0.6538              0.7169
#:     Morgan r2/2048 chirality OFF         0.6610              0.7256
#:
#: Every similarity figure is a (fingerprint, aggregation, chirality) TRIPLE and is meaningless
#: without all three. Scaffolds below use MolToSmiles, which PRESERVES stereochemistry -- a
#: different policy from a chirality-blind fingerprint, and the mismatch between those two is
#: exactly the 102-vs-97 scaffold discrepancy. Both are now stated.
FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON (matches scoring/metrics._fp)"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"
_MORGAN_GEN = AllChem.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


def tan(a, b):
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return None
    return DataStructs.TanimotoSimilarity(_MORGAN_GEN.GetFingerprint(ma),
                                          _MORGAN_GEN.GetFingerprint(mb))


def sim_bin(t):
    if t is None:
        return "unknown"
    if t < 0.4:
        return "sim<0.4"
    if t < 0.6:
        return "sim_0.4-0.6"
    if t < 0.8:
        return "sim_0.6-0.8"
    return "sim>=0.8"


def size_bin(d):
    if d is None:
        return "unknown"
    if d == 0:
        return "dHeavy_0"
    if d <= 2:
        return "dHeavy_1-2"
    if d <= 5:
        return "dHeavy_3-5"
    return "dHeavy_6+"


def mult_bin(n):
    if n <= 1:
        return "refs_1"
    if n <= 3:
        return "refs_2-3"
    if n <= 8:
        return "refs_4-8"
    return "refs_9+"


def load_panel(path):
    return {r["query_id"]: list(r["attempts"]) for r in json.load(open(path))["rows"]}


def _parse_uid(uid):
    p = str(uid).split("|")
    if len(p) < 2:
        return None
    try:
        return p[-2], int(p[-1])
    except ValueError:
        return None


def load_two_file(d):
    preds, raws = {}, {}
    for line in open(os.path.join(d, "predictions.jsonl")):
        if line.strip():
            r = json.loads(line)
            preds[(r["query_id"], int(r["attempt_index"]))] = r
    rl = os.path.join(d, "raw_log.jsonl")
    if os.path.isfile(rl):
        for line in open(rl):
            if line.strip():
                r = json.loads(line)
                k = _parse_uid(r.get("attempt_uid", ""))
                if k:
                    raws[k] = r
    out = {}
    for (q, i), p in sorted(preds.items()):
        out.setdefault(q, []).append(
            {"status": p.get("status"),
             "product_raw": p.get("product_smiles_raw") or p.get("product_smiles"),
             "product_canonical": p.get("product_smiles_canonical"),
             "raw_text": (raws.get((q, i)) or {}).get("raw_text", "")})
    return out


def load_arm(spec):
    label, _, path = spec.partition("=")
    if os.path.isdir(path):
        return label, load_two_file(path)
    hits = sorted(glob.glob(path))
    if not hits:
        raise SystemExit("REFUSED: no artifact at %s" % path)
    m = {}
    for h in hits:
        m.update(load_panel(h))
    return label, m


def extract(a, policy):
    if policy == "contract":
        if a.get("status") != "ok":
            return ""
        return canon(a.get("product_canonical") or a.get("product_raw") or "") or ""
    t = str(a.get("raw_text") or "")
    if t:
        return canon(parse_generation(t, allow_tier3=True).smiles or "") or ""
    return canon(a.get("product_raw") or a.get("product_canonical") or "") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--dev-panel", default="data/covf_v93_panels/matched_core_dev_v1.jsonl")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--policy", default="permissive", choices=("contract", "permissive"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    inputs = {r["join_keys"]["query_id"]: r["inputs"]["parent_smiles"] for r in panel}
    so = json.load(open(a.scoring_only))
    direct = {q: sorted({s for s in v["direct"]}) for q, v in so.items()}

    # ---- reasoning availability, from the authoritative dev panel -------------------------
    reasoning_ok = {}
    if os.path.isfile(a.dev_panel):
        recs = [json.loads(l) for l in open(a.dev_panel) if l.strip()]
        by_uid = {r["pair_uid"]: r for r in recs}
        for q, v in so.items():
            uids = [u for u in (v.get("pair_uids") or []) if u in by_uid]
            reasoning_ok[q] = bool(uids) and all(
                (by_uid[u].get("hypothesis") or "").strip() and
                (by_uid[u].get("strategy") or "").strip() for u in uids)
    else:
        print("   reasoning stratum UNAVAILABLE: %s absent" % a.dev_panel)

    # ---- arms, schema enumerated BEFORE classification ------------------------------------
    arms = {}
    print("=== arm schema enumeration (CLAUDE.md: before classifying anything) ===")
    for spec in a.arm:
        label, data = load_arm(spec)
        keys = set()
        for v in list(data.values())[:3]:
            for at in v[:5]:
                keys |= set(at)
        need = {"status", "product_raw"}
        missing = need - keys
        print("   %-12s queries=%-4d attempt keys: %s%s" % (
            label, len(data), sorted(keys),
            "   MISSING %s" % sorted(missing) if missing else ""))
        if missing:
            raise SystemExit("REFUSED: %s lacks %s; a stratum would read a clean zero"
                             % (label, sorted(missing)))
        arms[label] = data
    common = sorted(set.intersection(*[set(v) for v in arms.values()]))
    print("   COMMON queries %d" % len(common))
    print()

    # ---- per-query reference geometry (also: the MMP question, from the DATA side) --------
    geom = {}
    for q in common:
        par = canon(inputs[q])
        best = None
        for r in direct.get(q, []):
            rc = canon(r)
            if rc is None or par is None:
                continue
            t = tan(rc, par)
            if t is None:
                continue
            cand = (t, rc)
            if best is None or cand > best:
                best = cand
        if best is None or par is None:
            geom[q] = None
            continue
        t, rc = best
        geom[q] = {
            "closest_reference": rc, "tanimoto": t,
            "d_heavy": abs((heavy(rc) or 0) - (heavy(par) or 0)),
            "same_scaffold": scaffold(rc) == scaffold(par),
            "n_refs": len(direct.get(q, [])),
            "reasoning": reasoning_ok.get(q),
        }

    g = [v for v in geom.values() if v]
    ts = sorted(v["tanimoto"] for v in g)
    ds = sorted(v["d_heavy"] for v in g)
    print("=== reference geometry over %d queries (closest reference per query) ===" % len(g))
    print("   fingerprint: %s" % FP_POLICY)
    print("   scaffold   : %s" % SCAFFOLD_POLICY)
    print("   Tanimoto(ref,parent): min %.3f p25 %.3f MED %.3f p75 %.3f max %.3f"
          % (ts[0], ts[len(ts) // 4], ts[len(ts) // 2], ts[3 * len(ts) // 4], ts[-1]))
    print("   |d heavy atoms|     : min %d p25 %d MED %d p75 %d max %d"
          % (ds[0], ds[len(ds) // 4], ds[len(ds) // 2], ds[3 * len(ds) // 4], ds[-1]))
    print("   share sharing the parent scaffold: %d of %d (%.1f%%)"
          % (sum(1 for v in g if v["same_scaffold"]), len(g),
             100.0 * sum(1 for v in g if v["same_scaffold"]) / len(g)))
    # what an explicit single-point MMP rule would admit, stated with its definition
    mmp_like = [v for v in g if v["tanimoto"] >= 0.6 and v["d_heavy"] <= 5 and v["same_scaffold"]]
    print("   MMP-LIKE (Tanimoto>=0.6 AND |dHeavy|<=5 AND same scaffold): %d of %d (%.1f%%)"
          % (len(mmp_like), len(g), 100.0 * len(mmp_like) / len(g)))
    print("   -> this is a REFERENCE-SIDE measurement; it does not read the builder's code.")
    print()

    out = {"n_common": len(common), "policy": a.policy, "min_queries_for_a_rate": MIN_QUERIES,
           "reference_geometry": {
               "n_queries": len(g),
               "tanimoto_quartiles": {"min": ts[0], "p25": ts[len(ts) // 4],
                                      "median": ts[len(ts) // 2],
                                      "p75": ts[3 * len(ts) // 4], "max": ts[-1]},
               "d_heavy_quartiles": {"min": ds[0], "p25": ds[len(ds) // 4],
                                     "median": ds[len(ds) // 2],
                                     "p75": ds[3 * len(ds) // 4], "max": ds[-1]},
               "share_same_scaffold": 100.0 * sum(1 for v in g if v["same_scaffold"]) / len(g),
               "mmp_like_definition": "tanimoto>=0.6 AND |d_heavy|<=5 AND same Murcko scaffold",
               "fingerprint_policy": FP_POLICY, "scaffold_policy": SCAFFOLD_POLICY,
               "mmp_like_count": len(mmp_like), "mmp_like_pct": 100.0 * len(mmp_like) / len(g)},
           "strata": {}}

    # ---- recovery per arm ------------------------------------------------------------
    recovered = {}
    for label, data in arms.items():
        for q in common:
            st = AttemptStream(query_id=q, parent_smiles=inputs[q],
                               attempts=[extract(x, a.policy) for x in data[q]])
            u, _, _, _ = unique_non_parent(st, K)
            R = {canon(x) for x in direct.get(q, [])} - {None}
            recovered[(label, q)] = bool(R & set(u))

    STRATA = [
        ("scaffold_retention", lambda v: "same_scaffold" if v["same_scaffold"] else "diff_scaffold"),
        ("parent_similarity", lambda v: sim_bin(v["tanimoto"])),
        ("transformation_size", lambda v: size_bin(v["d_heavy"])),
        ("reasoning_available", lambda v: ("unavailable" if v["reasoning"] is None
                                           else ("reasoning" if v["reasoning"] else "no_reasoning"))),
        ("reference_multiplicity", lambda v: mult_bin(v["n_refs"])),
    ]
    labels = list(arms)
    for name, fn in STRATA:
        groups = {}
        for q in common:
            v = geom.get(q)
            if not v:
                continue
            groups.setdefault(fn(v), []).append(q)
        print("=== %s (policy=%s, Hit@%d) ===" % (name, a.policy, K))
        print("   %-16s %5s   %s" % ("stratum", "n_q", "  ".join("%-11s" % l for l in labels)))
        print("   " + "-" * (24 + 13 * len(labels)))
        out["strata"][name] = {}
        for key in sorted(groups):
            qs = groups[key]
            cells = []
            rec = {}
            for l in labels:
                h = sum(1 for q in qs if recovered[(l, q)])
                rec[l] = {"hits": h, "n_queries": len(qs)}
                if len(qs) < MIN_QUERIES:
                    cells.append("%-11s" % ("%d/%d thin" % (h, len(qs))))
                    rec[l]["rate"] = None
                    rec[l]["too_thin_to_compare"] = True
                else:
                    cells.append("%-11s" % ("%d/%d %.0f%%" % (h, len(qs), 100.0 * h / len(qs))))
                    rec[l]["rate"] = h / len(qs)
                    rec[l]["too_thin_to_compare"] = False
            flag = "   <- TOO THIN FOR A RATE" if len(qs) < MIN_QUERIES else ""
            print("   %-16s %5d   %s%s" % (key, len(qs), "  ".join(cells), flag))
            out["strata"][name][key] = rec
        print()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
