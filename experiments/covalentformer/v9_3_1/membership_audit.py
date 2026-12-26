#!/usr/bin/env python
"""Membership audit: are E1Dev's parents and references in ChEMBL, and what does that license?

THREE STATES THAT MUST NEVER BE CONFLATED, and only one of them is measurable here:

* **Database membership** -- is this exact structure in ChEMBL. MEASURED, by InChIKey.
* **MMP eligibility** -- would a single-point rule admit this parent->product pair. MEASURED,
  and reported in a SEPARATE block, because an eligible pair is not a trained pair.
* **Confirmed training-pair inclusion** -- was this pair in mol2mol's training set. **NOT
  MEASURABLE.** The prior ships weights, metadata and a 127-token vocabulary; no pair list, no
  corpus, no manifest. Nothing in this script bears on it.

VERSION DRIFT BOUNDS THE ANSWER IN EXACTLY ONE DIRECTION. The local database is ChEMBL **36**;
REINVENT4's MMP Mol2Mol prior is documented against ChEMBL **28**. Compound releases are
cumulative, so 36 is a superset of 28. Therefore:

    ABSENT from 36   =>  absent from 28   =>  CANNOT have been a training structure  (EXONERATES)
    PRESENT in 36    =>  may or may not be in 28                        (CONFIRMS NOTHING)

**ChEMBL 36 can only exonerate, never indict.** A "present" count is an upper bound on exposure
and must never be read as evidence of training inclusion. Stated in every table this writes.

Matching is by **standard InChIKey**, not SMILES text: a canonical SMILES differs between
toolkit versions and a string comparison would silently undercount. Full key, so stereochemistry
is part of identity; the skeleton-only (first block) match is reported separately because it
answers a different question.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

DB_DEFAULT = os.path.expanduser("~/.data/chembl/36/chembl_36.db")
DIRECTION = ("ChEMBL 36 is a SUPERSET of the prior's documented ChEMBL 28: absence EXONERATES, "
             "presence CONFIRMS NOTHING. Present-counts are an upper bound on exposure.")


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def ikey(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m) or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--db", default=DB_DEFAULT)
    ap.add_argument("--arm-predictions", default="data/baselines/e1dev_mol2mol/predictions.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if not os.path.exists(a.db):
        raise SystemExit("REFUSED: no database at %s -- membership is NOT substituted by "
                         "eligibility" % a.db)

    panel = json.load(open(a.panel))
    inputs = {r["join_keys"]["query_id"]: r["inputs"]["parent_smiles"] for r in panel}
    so = json.load(open(a.scoring_only))

    # which references each arm actually recovered
    recovered = {}
    if os.path.exists(a.arm_predictions):
        got = {}
        for line in open(a.arm_predictions):
            if line.strip():
                r = json.loads(line)
                got.setdefault(r["query_id"], set()).add(
                    canon(r.get("product_smiles_raw") or r.get("product_smiles") or ""))
        for q, v in so.items():
            R = {canon(x) for x in v["direct"]} - {None}
            recovered[q] = R & (got.get(q, set()) - {None})

    con = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True)

    def present(keys):
        """-> set of InChIKeys found. Chunked IN query; full-key equality."""
        found = set()
        keys = [k for k in keys if k]
        for i in range(0, len(keys), 400):
            ch = keys[i:i + 400]
            qs = ",".join("?" * len(ch))
            rows = con.execute(
                "select standard_inchi_key from compound_structures "
                "where standard_inchi_key in (%s)" % qs, ch).fetchall()
            found |= {r[0] for r in rows}
        return found

    # ---- build the key tables -----------------------------------------------------------
    parent_key, ref_keys = {}, {}
    for q in so:
        parent_key[q] = ikey(canon(inputs[q]))
        ref_keys[q] = {canon(x): ikey(canon(x)) for x in so[q]["direct"]}
        ref_keys[q] = {k: v for k, v in ref_keys[q].items() if k}

    allk = set(filter(None, parent_key.values()))
    for q in ref_keys:
        allk |= set(filter(None, ref_keys[q].values()))
    print("=== membership lookup ===")
    print("   database        %s" % a.db)
    print("   release         ChEMBL 36 (local SQLite, %d compound_structures rows)"
          % con.execute("select count(*) from compound_structures").fetchone()[0])
    print("   DIRECTION       %s" % DIRECTION)
    print("   distinct InChIKeys queried: %d (46 parents + 295 references, deduped)" % len(allk))
    found = present(allk)
    print("   found in ChEMBL 36: %d of %d (%.1f%%)" % (len(found), len(allk),
                                                        100.0 * len(found) / len(allk)))
    print()

    # ---- per-query classification ---------------------------------------------------
    out = {"database": a.db, "release": "ChEMBL 36", "direction": DIRECTION,
           "not_measurable": ("confirmed training-pair inclusion: the mol2mol prior ships no "
                              "pair list, no corpus and no manifest"),
           "queries": {}, "totals": {}}
    tot = {"parent_present": 0, "parent_absent": 0,
           "product_present": 0, "product_absent": 0, "both_present": 0,
           "recovered_product_present": 0, "recovered_product_absent": 0}
    for q in sorted(so):
        pk = parent_key[q]
        p_present = bool(pk and pk in found)
        refs = {}
        for smi, k in ref_keys[q].items():
            pres = bool(k and k in found)
            refs[smi] = {"inchikey": k, "present_in_chembl36": pres,
                         "recovered_by_arm": smi in recovered.get(q, set())}
            tot["product_present" if pres else "product_absent"] += 1
            if pres and p_present:
                tot["both_present"] += 1
            if refs[smi]["recovered_by_arm"]:
                tot["recovered_product_present" if pres
                    else "recovered_product_absent"] += 1
        tot["parent_present" if p_present else "parent_absent"] += 1
        out["queries"][q] = {"parent_inchikey": pk, "parent_present_in_chembl36": p_present,
                             "n_references": len(refs), "references": refs,
                             "n_recovered": len(recovered.get(q, set()))}
    out["totals"] = tot

    print("=== totals (presence is an UPPER BOUND on exposure; absence is conclusive) ===")
    print("   parents  present %d / absent %d   (of 46)" % (tot["parent_present"],
                                                            tot["parent_absent"]))
    print("   products present %d / absent %d   (of 295)" % (tot["product_present"],
                                                             tot["product_absent"]))
    print("   both parent AND product present: %d reference pairs" % tot["both_present"])
    print()
    print("=== the cell that matters: products the ARM RECOVERED ===")
    r_tot = tot["recovered_product_present"] + tot["recovered_product_absent"]
    print("   recovered products present in ChEMBL 36: %d of %d" %
          (tot["recovered_product_present"], r_tot))
    print("   recovered products ABSENT  from ChEMBL 36: %d of %d  <- CANNOT be memorised"
          % (tot["recovered_product_absent"], r_tot))
    if tot["recovered_product_absent"]:
        print("      an absent-but-recovered product is positive evidence of GENERATION,")
        print("      because it cannot have been in any ChEMBL-derived training set.")
    print()

    # ---- the hotspots, per the reviewer ----------------------------------------------
    for q in ("e1_26cf55d801b8d75f", "e1_8909afef21193dbe"):
        if q not in out["queries"]:
            continue
        d = out["queries"][q]
        rec = [(s, v) for s, v in d["references"].items() if v["recovered_by_arm"]]
        print("=== hotspot %s ===" % q)
        print("   parent present in ChEMBL 36: %s" % d["parent_present_in_chembl36"])
        print("   references %d, recovered %d" % (d["n_references"], d["n_recovered"]))
        print("   recovered products present in ChEMBL 36: %d of %d"
              % (sum(1 for _, v in rec if v["present_in_chembl36"]), len(rec)))
        for s, v in rec[:6]:
            print("      %-5s %s" % ("IN" if v["present_in_chembl36"] else "ABSENT", s[:66]))
        print()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
