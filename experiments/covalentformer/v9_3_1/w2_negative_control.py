"""Negative controls for the ChEMBL matcher. An arm that cannot fail proves nothing.

The matcher claims that 96.4% of single-admissible records carry the same number as ChEMBL. That
claim is only worth something if the same machinery FAILS when the identity it matches on is
destroyed. Three decoys, each breaking exactly one link in the identity chain while leaving
everything else intact:

``decoy_document``   the record keeps its molecule and endpoint but is looked up in a DIFFERENT
                     publication, drawn at random from the corpus's own resolved documents. If
                     agreement survives this, the match is not coming from the publication.
``decoy_molecule``   the record stays in its own publication but is attributed to a DIFFERENT
                     molecule measured in that same publication. This is the hard decoy: same
                     paper, same assays, same endpoint, same unit conventions -- only the compound
                     identity is wrong. A matcher that passes this is matching on context, not on
                     the compound.
``decoy_endpoint``   the record keeps molecule and publication but its endpoint type is swapped for
                     a different one (IC50 <-> Ki). Tests that the endpoint filter does work.

Reported for each: how many records still find exactly one admissible measurement, and of those
how many still agree numerically. Both must collapse.
"""
from __future__ import annotations

import os
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments.covalentformer.v9_3_1.w2_chembl_core import load_cache            # noqa: E402
from experiments.covalentformer.v9_3_1.w2_measurement_validation import (          # noqa: E402
    classify, endpoint_type)

SWAP = {"IC50": "Ki", "Ki": "IC50", "EC50": "Kd", "Kd": "EC50", "MIC": "IC50"}


def run(n: int = 25000, seed: int = 0) -> dict:
    import numpy as np
    import pandas as pd
    from src.covalentformer_eval.adapters.v93_reference import V93Reference

    rng = np.random.default_rng(seed)
    cache = load_cache()
    acts = cache["activities"]
    doc_map, paper_doi = cache["doi_to_doc"], cache["paper_to_doi"]
    keymap, smi2key = cache["chembl_key_to_id"], cache["our_smiles_to_key"]

    by_doc_mol = {}
    mols_in_doc = {}
    for doc, rows in acts.items():
        s = set()
        for r in rows:
            by_doc_mol.setdefault((doc, r["mol"]), []).append(r)
            s.add(r["mol"])
        mols_in_doc[doc] = sorted(s)
    all_docs = sorted(acts)

    ref = V93Reference()
    pairs = ref.eligible_pairs("quantitative")
    oc = ref._table("outcomes")
    oc = oc[oc.pair_uid.isin(set(pairs.pair_uid))]
    oc = oc[~oc.outcome_is_placeholder.astype(str).isin(("1", "True", "true"))]
    oc = oc.join(pairs.set_index("pair_uid")[["parent_smiles"]], on="pair_uid")
    oc = oc[oc.value_before_numeric.notna()]
    if len(oc) > n:
        oc = oc.sample(n, random_state=seed)
    print(f"negative control on {len(oc):,} records", flush=True)

    arms = {k: Counter() for k in ("true", "decoy_document", "decoy_molecule", "decoy_endpoint")}
    for row in oc.itertuples(index=False):
        doc = doc_map.get(paper_doi.get(row.paper_id))
        if not doc:
            continue
        k = smi2key.get(row.parent_smiles)
        cid = keymap.get(k) if k else None
        if not cid:
            continue
        ep_txt = getattr(row, "endpoint", None)
        base = {"endpoint": ep_txt, "units": getattr(row, "units", None),
                "value_numeric": float(row.value_before_numeric),
                "value_str": row.value_before if isinstance(row.value_before, str) else None,
                "relation": getattr(row, "censor_before", None)}

        # true
        variants = {"true": (doc, cid, base)}
        # decoy document
        d2 = all_docs[int(rng.integers(len(all_docs)))]
        variants["decoy_document"] = (d2, cid, base)
        # decoy molecule: a different compound measured in the SAME publication
        cands = mols_in_doc.get(doc, [])
        if len(cands) > 1:
            m2 = cands[int(rng.integers(len(cands)))]
            tries = 0
            while m2 == cid and tries < 5:
                m2 = cands[int(rng.integers(len(cands)))]
                tries += 1
            if m2 != cid:
                variants["decoy_molecule"] = (doc, m2, base)
        # decoy endpoint
        et = endpoint_type(ep_txt)
        if et and et in SWAP:
            b2 = dict(base); b2["endpoint"] = SWAP[et]
            variants["decoy_endpoint"] = (doc, cid, b2)

        for arm, (dd, mm, bb) in variants.items():
            r = classify(bb, by_doc_mol.get((dd, mm), []))
            arms[arm]["n"] += 1
            arms[arm][r["match_state"]] += 1
            if r["match_state"] == "comparable":
                if r.get("agreement_class") in ("exact_agreement",
                                                "compatible_after_normalization"):
                    arms[arm]["same_number"] += 1
                if r.get("agreement_class") != "not_quantitatively_comparable":
                    arms[arm]["numerically_defined"] += 1

    out = {}
    for arm, c in arms.items():
        nd = c["numerically_defined"]
        out[arm] = {
            "n_records": c["n"],
            "comparable": c["comparable"], "ambiguous": c["ambiguous"],
            "unmatched": c["unmatched"],
            "numerically_defined": nd,
            "same_number": c["same_number"],
            "agreement_rate_pct": round(100 * c["same_number"] / nd, 2) if nd else None,
        }
    return out


if __name__ == "__main__":
    import json
    r = run()
    print(json.dumps(r, indent=2))
    with open(os.path.join(REPO, "data/v93_d5k/negative_control.json"), "w") as fh:
        json.dump(r, fh, indent=2)
