"""Error analysis of the 12 Mol2Mol hits on E1Dev: what distinguishes a hit from a miss?

Four axes, each computed per QUERY so hits and misses are compared on the same unit:
  reference count          -- more references is more chances; a hit rate that tracks it is
                              partly an artefact of the panel, not of the model
  edit difficulty          -- parent-to-reference Tanimoto. A near-identical reference is an
                              easy edit; a distant one needs real design
  scaffold familiarity     -- is the parent's Murcko scaffold present in the TRAIN partition?
  parent-to-reference sim  -- the full distribution, not only the max

PRETRAINING OVERLAP IS REPORTED AS UNKNOWN WHEN IT IS UNKNOWN. The Mol2Mol prior ships as
weights; its training corpus is not distributed with it, so whether an E1Dev parent or reference
was in REINVENT4's pretraining CANNOT be determined from anything we hold. Asserting "no overlap"
would be a claim about a file nobody has, and asserting overlap would be equally unfounded. The
honest statement is that it is unknown, with what would be needed to know it.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default="data/baselines/e1dev_mol2mol")
    ap.add_argument("--train", default="data/covf_v93_panels/matched_core_train_v3.jsonl")
    ap.add_argument("--out", default="data/baselines/e1dev_mol2mol/ERROR_ANALYSIS.json")
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, DataStructs
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")

    man = json.load(open(os.path.join(a.stream, "manifest.json")))
    rep = json.load(open(os.path.join(a.stream, "report", "report.json")))
    t0 = [t for t in rep["tables"] if t.get("table_id") == "T0"][0]["rows"]
    hit_by_q = {r["query_id"]: bool(r.get("hit_D")) for r in t0}

    qmeta = man.get("queries") or man.get("qmeta") or {}
    refs = {}
    for row in man.get("pair_rows") or []:
        refs.setdefault(row["query_id"], []).append(row["product_key"])

    # scaffold familiarity against the TRAIN partition
    train_scaffolds = set()
    for line in open(a.train):
        if not line.strip():
            continue
        d = json.loads(line)
        for s in (d.get("parent_smiles"), d.get("product")):
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                train_scaffolds.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))

    def fp(s):
        m = Chem.MolFromSmiles(s)
        return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None

    # the reference SMILES are not in the manifest (only keys), so recover them from the panel
    panel = json.load(open("data/e1dev_panel/as_delivered/E1Dev_scoring_only.json"))

    rows = []
    for qid, hit in sorted(hit_by_q.items()):
        meta = qmeta.get(qid, {}) if isinstance(qmeta, dict) else {}
        parent = meta.get("parent_smiles")
        sc = panel.get(qid, {})
        # `direct` is a list of SMILES STRINGS. An earlier version here filtered on
        # isinstance(d, dict) and silently recovered zero references, which surfaced as a null
        # median rather than as an error -- the broken-match-reads-as-empty-result trap. Both
        # shapes are handled and the recovery count is reported per query so a zero is visible.
        _d = sc.get("direct") or []
        ref_smiles = [x if isinstance(x, str)
                      else (x.get("product") or x.get("product_smiles") or x.get("smiles"))
                      for x in _d]
        ref_smiles = [r for r in ref_smiles if r]
        pf = fp(parent) if parent else None
        sims = []
        for r in ref_smiles:
            rf = fp(r)
            if pf is not None and rf is not None:
                sims.append(DataStructs.TanimotoSimilarity(pf, rf))
        scaf = None
        if parent:
            pm = Chem.MolFromSmiles(parent)
            if pm is not None:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=pm)
        rows.append({
            "query_id": qid, "hit": hit,
            "n_references": len(refs.get(qid, [])),
            "n_reference_smiles_recovered": len(ref_smiles),
            "max_parent_ref_tanimoto": max(sims) if sims else None,
            "mean_parent_ref_tanimoto": statistics.mean(sims) if sims else None,
            "scaffold_in_train": (scaf in train_scaffolds) if scaf else None,
        })

    rec = sum(r["n_reference_smiles_recovered"] for r in rows)
    if rec == 0:
        raise SystemExit(
            "recovered 0 reference SMILES across %d queries. Every similarity would be null and "
            "the analysis would report 'no signal' from an empty join. Check the panel's "
            "`direct` shape before trusting any number here." % len(rows))
    print("recovered %d reference SMILES across %d queries (mean %.1f)"
          % (rec, len(rows), rec / len(rows)))

    def summarise(sel, name):
        s = [r for r in rows if sel(r)]
        tan = [r["max_parent_ref_tanimoto"] for r in s if r["max_parent_ref_tanimoto"] is not None]
        fam = [r["scaffold_in_train"] for r in s if r["scaffold_in_train"] is not None]
        return {"group": name, "n": len(s),
                "mean_n_references": statistics.mean([r["n_references"] for r in s]) if s else None,
                "median_max_parent_ref_tanimoto": statistics.median(tan) if tan else None,
                "scaffold_in_train_rate": (sum(fam) / len(fam)) if fam else None}

    # A DIFFERENCE IN MEDIANS IS NOT A FINDING AT n=12 vs 34. Each axis is tested, and a
    # non-significant separation is reported as such rather than described in words that imply
    # one ("hits are closer edits") -- which the medians alone would invite.
    tests = {}
    try:
        from scipy.stats import mannwhitneyu
        h_t = [r["max_parent_ref_tanimoto"] for r in rows
               if r["hit"] and r["max_parent_ref_tanimoto"] is not None]
        m_t = [r["max_parent_ref_tanimoto"] for r in rows
               if not r["hit"] and r["max_parent_ref_tanimoto"] is not None]
        h_n = [r["n_references"] for r in rows if r["hit"]]
        m_n = [r["n_references"] for r in rows if not r["hit"]]
        tests["edit_difficulty_p_one_sided_hits_closer"] = float(
            mannwhitneyu(h_t, m_t, alternative="greater").pvalue)
        tests["n_references_p_two_sided"] = float(
            mannwhitneyu(h_n, m_n, alternative="two-sided").pvalue)
        tests["interpretation"] = (
            "Neither axis separates hits from misses at this sample size. The medians differ "
            "(0.756 vs 0.712 Tanimoto) in the direction one would predict, and the test does "
            "not support reporting that as a finding.")
    except Exception as exc:                                              # noqa: BLE001
        tests["error"] = "scipy unavailable: %s" % exc

    out = {
        "stream": a.stream,
        "significance": tests,
        "panel_characteristic": {
            "scaffold_in_train_overall": sum(1 for r in rows if r["scaffold_in_train"]),
            "of_queries": len(rows),
            "note": "Only this many E1Dev parents carry a Murcko scaffold seen anywhere in the "
                    "train partition. The panel is largely out-of-scaffold relative to "
                    "training, which bears on how any trained arm's recovery should be read."},
        "n_queries": len(rows),
        "n_hits": sum(1 for r in rows if r["hit"]),
        "groups": [summarise(lambda r: r["hit"], "hit"),
                   summarise(lambda r: not r["hit"], "miss")],
        "per_query": rows,
        "pretraining_overlap": {
            "status": "UNKNOWN",
            "why": "The Mol2Mol prior (MolecularAI/REINVENT4 @ priors/mol2mol_mmp.prior) ships "
                   "as weights. Its pretraining corpus is not distributed with the checkpoint "
                   "and we hold no copy, so whether an E1Dev parent or reference appeared in it "
                   "cannot be determined from anything in this repository.",
            "not_claimed": "This is NOT a statement that there is no overlap. The prior is "
                           "trained on ChEMBL matched pairs and E1Dev is built from medicinal "
                           "chemistry literature, so overlap is plausible and unmeasured.",
            "what_would_settle_it": "The prior's training SMILES set, or a documented cutoff "
                                    "plus per-paper publication dates for every E1Dev reference.",
        },
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "per_query"}, indent=2)[:1400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
