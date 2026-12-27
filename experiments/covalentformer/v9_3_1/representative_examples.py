#!/usr/bin/env python3
"""Representative chemical examples, selected by the rule frozen in
EXAMPLE_SELECTION_RULE.v1.frozen.md (commit e0ff376) BEFORE any example was chosen.

THE REPRESENTATIVE CASE IS THE MEDIAN. This project picked an illustrative case wrongly twice by
sorting: descending Tanimoto reached the only 4 of 617 pairs at exactly 1.000, and the other tail was
a fragment rather than an edit. So every category here builds a candidate set, sorts by a PRE-NAMED
axis, takes index len//2, and prints the candidate-set size, the chosen index, the axis and the axis
value at the median beside the molecule -- so a reader can see the case was not chosen for being
striking. Ties break by query_id ascending so a tie cannot smuggle in a second criterion.

ILLUSTRATIONS, NOT EVIDENCE. No rate, ranking or conclusion is drawn here; seven molecules cannot
support a claim that 381 queries could not. Every quantitative statement lives in the cumulative
table.

NO RATIONALE IS SCORED AGAINST ITS MOLECULE. Where a rationale is shown it is printed as text and NOT
adjudicated: whether the implemented edit is the proposed one needs a chemist, and that is
reasoning-owner's lane.
"""
import argparse
import collections
import glob
import json
import os
import re

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
SEED = 20261227
PARENT_NULL = 0.7170          # the panel's own parent-to-reference median; pins "near" in near-miss
PEPTIDE_SMARTS = "[NX3][CX4H1,CX4H2][CX3](=[OX1])[NX3]"
PEPTIDE_THR = 10
MIN_CANDIDATES = 3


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


def load_panel_stream(path):
    """M3 is a chain: its reasoning sits in rows[].plans[], joined through each attempt's
    plan_index, NOT on the attempt. Scoring the attempt alone once reported a chain arm at 100%
    `no_reasoning_emitted` over 2,146 parseable attempts -- an absent field read as a zero in the
    exact cell under test. The join is done here so the same error is not repeated."""
    out = collections.defaultdict(list)
    for r in json.load(open(path))["rows"]:
        plans = r.get("plans") or []
        for at in r.get("attempts", []):
            at = dict(at)
            pi = at.get("plan_index")
            if plans and isinstance(pi, int) and 0 <= pi < len(plans):
                pl = plans[pi] or {}
                h, stg = pl.get("hypothesis"), pl.get("strategy")
                if h or stg:
                    at["_plan_text"] = " | ".join(x for x in (h, stg) if x)
            out[r["query_id"]].append(at)
    return out


def load_jsonl_stream(path):
    sel = None
    if "#" in path:
        path, sel = path.rsplit("#", 1)
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ms = {r.get("method_id") for r in rows if r.get("method_id") is not None}
    if sel is None and len(ms) > 1:
        raise SystemExit("REFUSED: %s holds %d method_ids; pass path#method_id" % (path, len(ms)))
    if sel is not None:
        rows = [r for r in rows if r.get("method_id") == sel]
    out = collections.defaultdict(list)
    for r in rows:
        out[r["query_id"]].append(
            {"product_canonical": r.get("product_smiles_raw") or r.get("product_canonical"),
             "attempt_index": r.get("attempt_index")})
    return out


def load_m0y(root):
    idx = sorted({m.group(1) for m in (re.search(r"_shard(\d{2})", os.path.basename(x))
                 for x in glob.glob(os.path.join(root, "e2dev_k50_M0-Y_shard*"))) if m})
    out = collections.defaultdict(list)
    for i in idx:
        f = os.path.join(root, "e2dev_k50_M0-Y_shard%s__traces.jsonl" % i)
        rows = [json.loads(l) for l in open(f) if l.strip()]
        for r in sorted(rows, key=lambda x: (x["query_id"], x["attempt_index"])):
            out[r["query_id"]].append(
                {"product_canonical": r.get("untagged_canonical") or r.get("product_canonical"),
                 "attempt_index": r["attempt_index"], "raw_text": r.get("raw_text")})
    return out


def pick_median(cands, axis_name, axis_fn, label):
    """THE frozen rule: sort by the pre-named axis, take index len//2, tie-break on query_id."""
    if not cands:
        return None, {"category": label, "n_candidates": 0, "status": "NO CANDIDATES"}
    ordered = sorted(cands, key=lambda c: (axis_fn(c), c["query_id"]))
    i = len(ordered) // 2
    chosen = ordered[i]
    meta = {"category": label, "n_candidates": len(ordered), "chosen_index": i,
            "sort_axis": axis_name, "axis_value_at_median": round(float(axis_fn(chosen)), 4),
            "axis_min": round(float(axis_fn(ordered[0])), 4),
            "axis_max": round(float(axis_fn(ordered[-1])), 4),
            "status": "THIN -- a median over fewer than %d is not a median" % MIN_CANDIDATES
                      if len(ordered) < MIN_CANDIDATES else "OK"}
    return chosen, meta


def show(ex, meta, panel, exposure_of, pops_of):
    print("-" * 104)
    print("CASE: %s" % meta["category"])
    if meta["n_candidates"] == 0:
        print("   NO CANDIDATES -- reported, never silently dropped.")
        return
    print("   SELECTION: median of %d candidates, index %d, axis %s = %.4f (range %.4f..%.4f)  %s"
          % (meta["n_candidates"], meta["chosen_index"], meta["sort_axis"],
             meta["axis_value_at_median"], meta["axis_min"], meta["axis_max"], meta["status"]))
    q = ex["query_id"]
    print("   query_id   %s   publication %s" % (q, panel[q].get("paper_id")))
    print("   population %s" % ", ".join(pops_of.get(q, ["?"])))
    print("   policy     %s" % ex.get("parse_policy", "n/a"))
    print("   PARENT     %s" % panel[q]["parent_smiles"])
    if ex.get("objective"):
        print("   OBJECTIVE  %s" % str(ex["objective"])[:160])
    print("   PRODUCT    %s" % ex.get("product"))
    if ex.get("reference"):
        print("   REFERENCE  %s   exposure=%s   MATCHED=%s"
              % (ex["reference"], exposure_of.get((q, ex["reference"]), "unlabelled"),
                 ex.get("matched")))
    elif ex.get("best_sim") is not None:
        print("   REFERENCE  matched NONE; best similarity to any reference %.4f (parent null %.4f)"
              % (ex["best_sim"], PARENT_NULL))
    else:
        # A parent copy is not a near-miss candidate, so best-similarity was never computed for it.
        # Printing float('nan') here would be a manufactured non-value in the cell -- the absent-
        # presenting-as-a-measurement pattern, in this script's own output.
        print("   REFERENCE  matched NONE; best similarity NOT COMPUTED for this case (a parent "
              "copy is not a near-miss candidate)")
    print("   EDIT       Tanimoto(parent,product) %.4f · d_heavy %+d · d_MW %+.2f · scaffold %s"
          % (ex["tan"], ex["dh"], ex["dmw"],
             "RETAINED" if ex["scaf_same"] else "CHANGED"))
    r = ex.get("rationale")
    if r and ex.get("rationale_is_prose"):
        print("   RATIONALE (shown as text, NOT adjudicated against the molecule -- that split")
        print("              needs a chemist and is reasoning-owner's lane):")
        print("      %s" % str(r)[:300].replace("\n", " "))
    else:
        # Printing a bare SMILES under a RATIONALE heading would read as reasoning the arm never
        # produced. State what the arm emits instead, per arm.
        print("   RATIONALE  none at the attempt level for %s -- %s"
              % (ex.get("arm"), ex.get("rationale_absence_reason", "no reasoning text recorded")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--ref-split", required=True)
    ap.add_argument("--m3", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--mol2mol", required=True)
    ap.add_argument("--m0y-root", required=True)
    ap.add_argument("--pop-dir", default="data/baselines/e2dev_populations")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    rs = json.load(open(a.ref_split))["per_query"]
    parent = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    pmol = {q: mol(v["parent_smiles"]) for q, v in panel.items()}
    refs = {q: {x for x in (canon(r) for r in v["direct"]) if x} for q, v in panel.items()}
    exposure_of = {}
    for q in panel:
        for r in rs[q]["references"]:
            exposure_of[(q, r["reference_canonical"])] = "EXPOSED" if r["exposed"] else "unexposed"

    pops_of = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.pop_dir, "*.txt"))):
        nm = os.path.basename(f)[:-4]
        for l in open(f):
            if l.strip():
                pops_of[l.strip()].append(nm)

    patt = Chem.MolFromSmarts(PEPTIDE_SMARTS)
    peptide = {q for q in panel
               if pmol[q] is not None and len(pmol[q].GetSubstructMatches(patt)) >= PEPTIDE_THR}

    streams = {"M3": (load_panel_stream(a.m3), "contract"),
               "M1": (load_panel_stream(a.m1), "contract"),
               "mol2mol": (load_jsonl_stream(a.mol2mol), "as-generated"),
               "M0-Y frozen": (load_m0y(a.m0y_root), "permissive")}

    def edit_fields(q, prod):
        pm, rm = pmol[q], mol(prod)
        return {"tan": DataStructs.TanimotoSimilarity(fp(pm), fp(rm)),
                "dh": rm.GetNumHeavyAtoms() - pm.GetNumHeavyAtoms(),
                "dmw": Descriptors.MolWt(rm) - Descriptors.MolWt(pm),
                "scaf_same": scaf(rm) == scaf(pm)}

    # ---- build candidate sets
    recoveries = collections.defaultdict(list)
    parent_copies = []
    misses = []
    for lab, (st, policy) in streams.items():
        for q in panel:
            if pmol[q] is None:
                continue
            for at in st.get(q, [])[:a.k]:
                p = canon(at.get("product_canonical"))
                if not p:
                    continue
                base = {"query_id": q, "product": p, "parse_policy": policy,
                        "objective": panel[q].get("objective"),
                        "arm": lab}
                plan_text = at.get("_plan_text") or at.get("hypothesis") or at.get("strategy")
                if plan_text:
                    base["rationale"] = plan_text
                    base["rationale_is_prose"] = True
                else:
                    base["rationale"] = None
                    base["rationale_is_prose"] = False
                    base["rationale_absence_reason"] = {
                        "M1": "M1 is product-only: it emits <product> and no reasoning, so a zero "
                              "here is SILENCE and not incoherence",
                        "mol2mol": "mol2mol is goal-blind by its own recorded field and emits no "
                                   "text, only a molecule",
                        "M0-Y frozen": "the frozen arm's raw_text is a bare untagged SMILES, which "
                                       "is not a rationale",
                        "M3": "no plan text resolved for this attempt's plan_index",
                    }.get(lab, "no reasoning text recorded")
                if p == parent[q]:
                    parent_copies.append(dict(base, matched=False, **edit_fields(q, p)))
                    continue
                if p in refs[q]:
                    recoveries[lab].append(dict(base, reference=p, matched=True,
                                                **edit_fields(q, p)))
                else:
                    best = max((DataStructs.TanimotoSimilarity(fp(mol(p)), fp(mol(r)))
                                for r in refs[q] if mol(r)), default=0.0)
                    if best > PARENT_NULL:
                        misses.append(dict(base, matched=False, best_sim=best,
                                           **edit_fields(q, p)))

    print("=" * 104)
    print("REPRESENTATIVE CHEMICAL EXAMPLES  ·  rule frozen at e0ff376 BEFORE selection  ·  seed %d"
          % SEED)
    print("   K=%d · Morgan r=2/2048/chirality ON · Bemis-Murcko stereo preserved" % a.k)
    print("   ILLUSTRATIONS, NOT EVIDENCE. No rate or ranking is drawn from these cases.")
    print("=" * 104)

    cases = []
    tan = lambda c: c["tan"]                                            # noqa: E731

    m2m_exp = [c for c in recoveries["mol2mol"]
               if exposure_of.get((c["query_id"], c["reference"])) == "EXPOSED"]
    m2m_un = [c for c in recoveries["mol2mol"]
              if exposure_of.get((c["query_id"], c["reference"])) == "unexposed"]
    trained = recoveries["M3"] + recoveries["M1"]

    cases.append(pick_median(trained, "parent-product Tanimoto", tan,
                             "1. Recovery by a TRAINED arm (M3 or M1)"))
    cases.append(pick_median(recoveries["M0-Y frozen"], "parent-product Tanimoto", tan,
                             "2. Recovery by the FROZEN arm (M0-Y, permissive)"))
    cases.append(pick_median(m2m_exp, "parent-product Tanimoto", tan,
                             "3. mol2mol recovery of an EXPOSED reference"))
    cases.append(pick_median(m2m_un, "parent-product Tanimoto", tan,
                             "4. mol2mol recovery of an UNEXPOSED reference"))
    cases.append(pick_median(parent_copies, "parent molecular weight",
                             lambda c: Descriptors.MolWt(pmol[c["query_id"]]),
                             "5. PARENT COPY (the product is the input)"))
    pep = [c for c in (trained + recoveries["mol2mol"] + recoveries["M0-Y frozen"]
                       + parent_copies + misses) if c["query_id"] in peptide]
    cases.append(pick_median(pep, "parent heavy-atom count",
                             lambda c: pmol[c["query_id"]].GetNumHeavyAtoms(),
                             "6. PEPTIDE query (the population that depresses validity)"))
    # ---- cases 8 and 9: the SHARPEST concrete form of equal-aggregate-differing-molecules.
    # On the high-similarity unexposed population M3 and the frozen arm each recover 12 of 101
    # queries with only 6 in common, and 63% of the union of recovered molecules is found by one
    # arm only. A reader will ask to SEE that, so both directions ship as paired cases: a query the
    # frozen arm recovered and M3 did not, and the reverse.
    hit_q = {}
    for lab in ("M3", "M0-Y frozen"):
        hit_q[lab] = {c["query_id"] for c in recoveries[lab]}
    frozen_only = [c for c in recoveries["M0-Y frozen"]
                   if c["query_id"] not in hit_q["M3"]]
    m3_only = [c for c in recoveries["M3"]
               if c["query_id"] not in hit_q["M0-Y frozen"]]
    cases.append(pick_median(frozen_only, "parent-product Tanimoto", tan,
                             "8. Recovered by the FROZEN arm, NOT by M3 (same panel, same K)"))
    cases.append(pick_median(m3_only, "parent-product Tanimoto", tan,
                             "9. Recovered by M3, NOT by the frozen arm -- the REVERSE of case 8"))

    cases.append(pick_median(misses, "best similarity to any reference",
                             lambda c: c["best_sim"],
                             "10. NEAR-MISS: clears the parent null (%.4f), matched nothing"
                             % PARENT_NULL))

    doc = {"rule": "EXAMPLE_SELECTION_RULE.v1.frozen.md", "rule_commit": "e0ff376", "seed": SEED,
           "k": a.k, "parent_null": PARENT_NULL, "status": "ILLUSTRATIONS_NOT_EVIDENCE",
           "cases": []}
    for ex, meta in cases:
        show(ex, meta, panel, exposure_of, pops_of)
        rec = dict(meta)
        if ex:
            rec.update({k: v for k, v in ex.items() if k != "rationale"})
            rec["parent_smiles"] = panel[ex["query_id"]]["parent_smiles"]
            rec["populations"] = pops_of.get(ex["query_id"], [])
            rec["rationale_text_not_adjudicated"] = (str(ex.get("rationale"))[:600]
                                                     if ex.get("rationale") else None)
        doc["cases"].append(rec)

    print("-" * 104)
    print("   Candidate-set sizes are printed with every case. A case is the MEDIAN of its set,")
    print("   never the tail: an example chosen from a sorted tail is chosen for being extreme.")
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1, default=str)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
