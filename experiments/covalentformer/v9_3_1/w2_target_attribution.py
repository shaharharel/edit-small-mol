"""Protein attribution per pair and per outcome, in six classes that are kept distinct.

A cofold against the wrong protein produces a confident-looking structure that no downstream
metric catches, so attribution is never guessed. Every row carries the evidence that produced it,
and anything short of direct support says so.

TWO RULES THIS MODULE EXISTS TO ENFORCE, both of which have been violated on this project before:

* **Do not assign a target merely because a ligand was measured against that protein elsewhere.**
  Candidate activities are therefore bounded by the PUBLICATION the pair was extracted from. An
  arbitrary protein a molecule happens to have been screened against in some other paper is not
  the design target of this pair.
* **A missing ChEMBL measurement is not proof of an extraction error.** Absent evidence maps to an
  explicit no-evidence class, never to a negative verdict about the extraction.

A ligand-only match is kept separate from a ligand-target match throughout: `parent_measured_any`
and `product_measured_any` record that the molecule was measured at all, while
`shared_protein_targets` records the far stronger fact that BOTH members of the pair were measured
against the same protein at the same endpoint. Only the latter supports attribution.

THE SIX CLASSES
---------------
``directly_supported``
    Exactly one single-protein target, measured for BOTH members of the pair at this endpoint, and
    the publication offers only that one protein target. Unambiguous.
``multi_target_outcome_specific``
    The publication reports several protein targets, but THIS outcome's endpoint resolves to
    exactly one of them for both members. Attribution is outcome-specific and legitimate; it would
    be wrong to attribute the pair as a whole.
``plausible_unresolved``
    Protein evidence exists but does not single out a target: several survive, or only one member
    of the pair was measured. Not usable for cofolding without further evidence.
``unsuitable_endpoint``
    The admissible measurements for this endpoint are not against a protein at all -- cell line,
    whole organism, ADMET, tissue, or no target. A phenotypic readout has no protein to attribute.
``conflicting``
    The evidence actively disagrees: the two members of the pair were measured against DISJOINT
    protein targets at this endpoint, so the outcome is not a like-for-like comparison.
``no_chembl_evidence``
    No ChEMBL document, or no activity for either molecule within it. Says nothing about the
    extraction.

Step 5 (protein identity) and step 6 (comparison with the ACTUAL cofolding input) are attached as
columns rather than folded into the class, so that a cofold disagreement is visible without
silently reclassifying the ChEMBL evidence.

SEQUENCE LENGTH IS NOT AN IDENTITY. In the cofold queue 594 distinct sequences occupy only 435
distinct lengths, so deduplicating on length would wrongly merge 159 of them. Identity is the
accession and the sequence hash.

Nothing here writes back to an extraction record. Corrections are proposed, never applied.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments.covalentformer.v9_3_1.w2_chembl_core import load_cache          # noqa: E402
from experiments.covalentformer.v9_3_1.w2_measurement_validation import endpoint_type  # noqa: E402

ATTRIBUTOR_VERSION = "w2-attribution-1"
OUT_DIR = os.path.join(REPO, "data", "v93_d5k")
MANIFEST = "/private/tmp/claude-501/s/303668039373/scratchpad/cofold/MANIFEST_v5.tsv"

#: A single protein that a cofold can actually be run against.
COFOLDABLE = {"SINGLE PROTEIN"}
#: Protein in nature but not one cofoldable chain: kept apart from both protein and non-protein.
PROTEIN_NOT_SINGLE = {"PROTEIN COMPLEX", "PROTEIN FAMILY", "PROTEIN COMPLEX GROUP",
                      "SELECTIVITY GROUP", "CHIMERIC PROTEIN", "PROTEIN-PROTEIN INTERACTION"}
#: Endpoints with no protein to attribute.
NON_PROTEIN = {"CELL-LINE", "ORGANISM", "ADMET", "NO TARGET", "TISSUE", "NON-MOLECULAR",
               "UNCHECKED", "SUBCELLULAR", "METAL", "OLIGOSACCHARIDE", "SMALL MOLECULE",
               "NUCLEIC-ACID", "UNKNOWN", "PHENOTYPE", "LIPID", "MACROMOLECULE"}


def load_cofold_inputs() -> Dict[str, List[dict]]:
    """The ACTUAL cofolding inputs, keyed by ligand ChEMBL id.

    Read from the real queue manifest (MANIFEST_v5.tsv, md5 d78069b6394e1457a2e9ae11ec310a45,
    3,793 rows / 3,793 distinct keys, every row role='parent'). The figure '5,000' in older
    operational notes is stale.
    """
    out: Dict[str, List[dict]] = {}
    if not os.path.exists(MANIFEST):
        return out
    with open(MANIFEST, encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(hdr):
                continue
            r = dict(zip(hdr, parts))
            out.setdefault(r["ligand"], []).append({
                "cofold_key": r["key"], "cofold_target": r["target"],
                "cofold_accession": r["accession"], "cofold_seqhash": r["seqhash"],
                "cofold_seqlen": int(r["slen"]) if r.get("slen", "").isdigit() else None,
                "cofold_target_name": r.get("target_name"),
                "cofold_organism": r.get("organism"), "cofold_role": r.get("role"),
            })
    return out


def _split_targets(rows: List[dict]) -> Tuple[Set[str], Set[str], Set[str]]:
    """(cofoldable single proteins, protein-but-not-single, non-protein) target ids."""
    single, complexy, nonprot = set(), set(), set()
    for r in rows:
        tt = (r.get("target_type") or "").upper()
        t = r.get("target")
        if not t:
            nonprot.add("__no_target__")
            continue
        if tt in COFOLDABLE:
            single.add(t)
        elif tt in PROTEIN_NOT_SINGLE:
            complexy.add(t)
        else:
            nonprot.add(t)
    return single, complexy, nonprot


def classify(parent_rows: List[dict], product_rows: List[dict],
             paper_rows: List[dict], ep: Optional[str]) -> dict:
    """Six-class attribution for one outcome."""
    def by_ep(rows):
        if not ep:
            return rows
        return [r for r in rows if (r.get("standard_type") or "").upper() == ep.upper()]

    pe, qe = by_ep(parent_rows), by_ep(product_rows)
    p_single, p_cplx, p_non = _split_targets(pe)
    q_single, q_cplx, q_non = _split_targets(qe)
    paper_single, _, _ = _split_targets(paper_rows)

    shared = p_single & q_single
    res: Dict[str, object] = {
        "endpoint_type": ep,
        "endpoint_type_recognised": ep is not None,
        "parent_measured_any": bool(parent_rows),
        "product_measured_any": bool(product_rows),
        "parent_measured_at_endpoint": bool(pe),
        "product_measured_at_endpoint": bool(qe),
        "n_paper_protein_targets": len(paper_single),
        "n_parent_protein_targets": len(p_single),
        "n_product_protein_targets": len(q_single),
        "n_shared_protein_targets": len(shared),
        "shared_protein_targets": ";".join(sorted(shared)[:8]),
        "n_nonprotein_targets_at_endpoint": len(p_non | q_non),
        "n_protein_complex_targets_at_endpoint": len(p_cplx | q_cplx),
        "assigned_target": None,
    }

    if not parent_rows and not product_rows:
        res["attribution_class"] = "no_chembl_evidence"
        res["basis"] = ("no ChEMBL activity for either molecule within the matched publication. "
                        "A missing ChEMBL measurement is not proof of an extraction error.")
        return res

    if len(shared) == 1:
        res["assigned_target"] = next(iter(shared))
        if len(paper_single) > 1:
            res["attribution_class"] = "multi_target_outcome_specific"
            res["basis"] = (f"the publication reports {len(paper_single)} protein targets; this "
                            f"outcome's endpoint ({ep}) resolves to exactly one for both members. "
                            "Attribution holds for this outcome, not for the pair as a whole.")
        else:
            res["attribution_class"] = "directly_supported"
            res["basis"] = ("both members measured against the publication's single protein "
                            f"target at endpoint {ep}.")
        return res

    if len(shared) > 1:
        res["attribution_class"] = "plausible_unresolved"
        res["basis"] = (f"{len(shared)} protein targets are measured for both members at endpoint "
                        f"{ep}; the endpoint does not single one out.")
        return res

    # shared == 0
    if p_single and q_single:
        res["attribution_class"] = "conflicting"
        res["basis"] = ("both members were measured against protein targets at this endpoint but "
                        "the two sets are DISJOINT, so this outcome is not a like-for-like "
                        "comparison of the same protein.")
        return res

    if (pe or qe) and not (p_single or q_single):
        if p_cplx or q_cplx:
            res["attribution_class"] = "plausible_unresolved"
            res["basis"] = ("the only protein evidence at this endpoint is a complex, family or "
                            "selectivity group, which is not a single cofoldable chain.")
        else:
            res["attribution_class"] = "unsuitable_endpoint"
            res["basis"] = ("the admissible measurements at this endpoint are against a cell "
                            "line, whole organism, tissue, ADMET property or no target at all. "
                            "A phenotypic readout has no protein to attribute.")
        return res

    if p_single or q_single:
        res["attribution_class"] = "plausible_unresolved"
        res["basis"] = ("only one member of the pair was measured against a protein target at "
                        "this endpoint. A ligand-only match does not support attribution.")
        return res

    res["attribution_class"] = "no_chembl_evidence"
    res["basis"] = ("molecules resolve but no activity survives the endpoint filter. Not evidence "
                    "the extraction is wrong.")
    return res


def run(use: str = "quantitative", out_path: Optional[str] = None):
    import pandas as pd
    from src.covalentformer_eval.adapters.v93_reference import V93Reference

    cache = load_cache()
    acts, prot = cache["activities"], cache["proteins"]
    doc_map, paper_doi = cache["doi_to_doc"], cache["paper_to_doi"]
    keymap, smi2key = cache["chembl_key_to_id"], cache["our_smiles_to_key"]
    cofold = load_cofold_inputs()
    print(f"cofold inputs: {sum(len(v) for v in cofold.values()):,} rows for "
          f"{len(cofold):,} distinct ligands", flush=True)

    ref = V93Reference()
    pairs = ref.eligible_pairs(use)
    outcomes = ref._table("outcomes")
    oc = outcomes[outcomes.pair_uid.isin(set(pairs.pair_uid))].copy()
    if "outcome_is_placeholder" in oc.columns:
        oc = oc[~oc.outcome_is_placeholder.astype(str).isin(("1", "True", "true"))]
    pr = pairs.set_index("pair_uid")[["parent_smiles", "product_smiles"]]
    oc = oc.join(pr, on="pair_uid", rsuffix="_p")
    print(f"[{use}] outcome rows {len(oc):,} over {oc.pair_uid.nunique():,} pairs", flush=True)

    by_doc_mol: Dict[Tuple[str, str], List[dict]] = {}
    for doc, rows in acts.items():
        for r in rows:
            by_doc_mol.setdefault((doc, r["mol"]), []).append(r)

    now = datetime.now(timezone.utc).isoformat()
    recs = []
    for row in oc.itertuples(index=False):
        doc = doc_map.get(paper_doi.get(row.paper_id))
        pk = smi2key.get(row.parent_smiles)
        qk = smi2key.get(row.product_smiles)
        pcid = keymap.get(pk) if pk else None
        qcid = keymap.get(qk) if qk else None
        prows = by_doc_mol.get((doc, pcid), []) if (doc and pcid) else []
        qrows = by_doc_mol.get((doc, qcid), []) if (doc and qcid) else []
        paper_rows = acts.get(doc, []) if doc else []
        ep = endpoint_type(getattr(row, "endpoint", None))
        r = classify(prows, qrows, paper_rows, ep)

        # --- step 5: protein identity of the assigned target -------------------
        tgt = r.get("assigned_target")
        comps = prot.get(tgt, []) if tgt else []
        acc = [c["accession"] for c in comps if c.get("accession")]
        r.update({
            "target_name": comps[0]["target_name"] if comps else None,
            "target_organism": comps[0]["target_organism"] if comps else None,
            "target_tax_id": comps[0]["target_tax_id"] if comps else None,
            "n_protein_components": len([c for c in comps if c.get("accession")]),
            "accessions": ";".join(sorted(set(acc))[:6]),
            "sequence_md5": ";".join(sorted({c["sequence_md5sum"] for c in comps
                                             if c.get("sequence_md5sum")})[:4]),
            "sequence_length": comps[0].get("sequence_length") if comps else None,
            "db_source": comps[0].get("db_source") if comps else None,
        })
        # construct / mutation, from the assay records that supported the assignment
        muts = sorted({x["mutation"] for x in (prows + qrows)
                       if x.get("mutation") and (not tgt or x.get("target") == tgt)})
        r["assay_mutations"] = ";".join(muts[:4])
        r["assay_is_variant"] = bool(muts)

        # --- step 6: comparison with the ACTUAL cofolding input ----------------
        cof = cofold.get(pcid, []) if pcid else []
        r["cofold_queued_for_parent"] = bool(cof)
        r["cofold_n_entries"] = len(cof)
        r["cofold_targets"] = ";".join(sorted({c["cofold_target"] for c in cof})[:6])
        r["cofold_accessions"] = ";".join(sorted({c["cofold_accession"] for c in cof if c["cofold_accession"]})[:6])
        r["cofold_seqhashes"] = ";".join(sorted({c["cofold_seqhash"] for c in cof if c["cofold_seqhash"]})[:6])
        r["cofold_seqlens"] = ";".join(sorted({str(c["cofold_seqlen"]) for c in cof if c["cofold_seqlen"]})[:6])
        if tgt and cof:
            ct = {c["cofold_target"] for c in cof}
            r["cofold_target_matches_attribution"] = tgt in ct
            ca = {c["cofold_accession"] for c in cof if c["cofold_accession"]}
            r["cofold_accession_matches_attribution"] = bool(ca & set(acc)) if acc else None
            r["conflicts_with_cofold_input"] = tgt not in ct
        else:
            r["cofold_target_matches_attribution"] = None
            r["cofold_accession_matches_attribution"] = None
            r["conflicts_with_cofold_input"] = None

        r.update({
            "outcome_uid": row.outcome_uid, "pair_uid": row.pair_uid,
            "episode_uid": getattr(row, "episode_uid", None), "paper_id": row.paper_id,
            "reading_uid": getattr(row, "reading_uid", None),
            "our_endpoint": getattr(row, "endpoint", None),
            "chembl_doc": doc, "document_resolved": bool(doc),
            "parent_chembl": pcid, "product_chembl": qcid,
            "parent_resolved": bool(pcid), "product_resolved": bool(qcid),
            "chembl_release": "ChEMBL_36", "attributor_version": ATTRIBUTOR_VERSION,
            "run_timestamp": now, "population": use,
        })
        recs.append(r)

    df = pd.DataFrame(recs)
    out_path = out_path or os.path.join(OUT_DIR, "target_attribution.parquet")
    os.makedirs(OUT_DIR, exist_ok=True)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path}: {len(df):,} rows x {len(df.columns)} cols", flush=True)
    return df


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="quantitative")
    a = ap.parse_args()
    d = run(a.use)
    six = ("directly_supported", "multi_target_outcome_specific", "plausible_unresolved",
           "unsuitable_endpoint", "conflicting", "no_chembl_evidence")
    c = Counter(d.attribution_class.dropna())
    s = {
        "denominator_outcome_rows": int(len(d)),
        "denominator_distinct_pairs": int(d.pair_uid.nunique()),
        "six_classes_outcome_rows": {k: int(c.get(k, 0)) for k in six},
        "endpoint_type_unrecognised": int((d.endpoint_type_recognised.astype(str) == "False").sum()),
        "cofold_queued_for_parent": int((d.cofold_queued_for_parent.astype(str) == "True").sum()),
        "cofold_target_matches_attribution": int(
            (d.cofold_target_matches_attribution.astype(str) == "True").sum()),
        "conflicts_with_cofold_input": int(
            (d.conflicts_with_cofold_input.astype(str) == "True").sum()),
    }
    print(json.dumps(s, indent=2))
    with open(os.path.join(OUT_DIR, "target_attribution_summary.json"), "w") as fh:
        json.dump(s, fh, indent=2)
