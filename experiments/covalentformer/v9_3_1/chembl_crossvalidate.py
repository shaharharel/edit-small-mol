"""Cross-validate extracted measurements against full local ChEMBL 36.

THE RULE THAT DETERMINES THE DESIGN: an assay is matched on IDENTITY, never on numerical
agreement. Picking, among several competing assays from the same publication, whichever reports
the closest number and then reporting that closeness as validation is circular -- it measures our
own selection, not the extraction. So the assay set is fixed by document, molecule, target,
endpoint type, organism, relation and unit compatibility BEFORE any value is compared, and when
several assays remain admissible the record is reported as AMBIGUOUS rather than resolved.

Four outcomes, kept apart throughout:
  * comparable   - exactly one admissible ChEMBL measurement. Values may be compared.
  * ambiguous    - several admissible measurements that identity cannot separate.
  * unmatched    - no admissible measurement. Says nothing about correctness either way.
  * contradicted - one admissible measurement whose value disagrees beyond tolerance.

ORIGINAL AND STANDARDIZED VALUES ARE KEPT SEPARATE. ChEMBL's `standard_value` is already unit-
normalised; `value`/`units` are as published. Comparing a published value against a standardised
one manufactures unit discrepancies that exist only in the comparison, so each is compared only
against its own kind.

Nothing here writes back to an extraction record.
"""
from __future__ import annotations

import os
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

CHEMBL_DB = os.path.expanduser("~/.data/chembl/36/chembl_36.db")

#: Endpoint types treated as potency and compared only within their own type. IC50 is not Ki.
POTENCY_TYPES = ("IC50", "Ki", "Kd", "EC50", "AC50", "Potency", "GI50", "XC50")

#: Relations expressing censoring. A censored value is NOT numerically comparable to an exact one.
CENSORED = ("<", ">", "<=", ">=", "~")

#: Units mutually convertible to nM. Anything else is reported as an incompatible-unit record
#: rather than silently coerced.
#: Both mu spellings are present and they are DIFFERENT CODEPOINTS: U+00B5 MICRO SIGN and
#: U+03BC GREEK SMALL LETTER MU. The corpus uses U+03BC 51,025 times and U+00B5 30,543 times.
#: Listing only one silently failed conversion on the larger half, which then surfaced as
#: "unmatched" rather than as a unit error -- a wrong answer dressed as a missing one.
_MU = ("\u00b5", "\u03bc", "u")
TO_NM = {"nM": 1.0, "mM": 1e6, "M": 1e9, "pM": 0.001}
for _m in _MU:
    TO_NM[f"{_m}M"] = 1000.0


def normalise_units(u):
    """Collapse the mu variants and strip whitespace. Never guesses an absent unit."""
    if not isinstance(u, str):
        return None
    t = u.strip()
    for _m in ("\u00b5", "\u03bc"):
        t = t.replace(_m, "u")
    return t or None

#: Agreement bands, in multiplicative fold. Potency is log-distributed and assay-to-assay
#: reproducibility is itself ~2-3 fold (Landrum & Riniker JCIM 2024), so "exact" means the same
#: number, and anything inside 2x is within the literature's own noise.
EXACT_REL_TOL = 0.01
TOLERANCE_FOLDS = (2.0, 3.0, 10.0)

#: Unit-error signatures. These are the discrepancies a transcription slip produces.
DECADE_FOLDS = {10.0: "10x", 100.0: "100x", 1000.0: "1000x"}
DECADE_TOL = 0.05


def connect(db: str = CHEMBL_DB) -> sqlite3.Connection:
    if not os.path.exists(db):
        raise FileNotFoundError(f"ChEMBL not found at {db}")
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def to_nm(value: Optional[float], units: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
    """Convert to nM, or report why it could not be converted. Never guesses a unit."""
    if value is None:
        return None, "no_value"
    if not units:
        return None, "no_units"
    f = TO_NM.get(normalise_units(units) or "")
    if f is None:
        return None, f"incompatible_unit:{units}"
    return value * f, None


def fold_difference(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """Ratio of the larger to the smaller, so direction does not change the magnitude."""
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return max(a, b) / min(a, b)


def classify_numeric(ours_nm: Optional[float], theirs_nm: Optional[float]) -> Dict[str, object]:
    """Agreement bands plus an explicit decade-error check."""
    out: Dict[str, object] = {"fold": None, "exact": None, "within": {}, "decade_error": None}
    fold = fold_difference(ours_nm, theirs_nm)
    if fold is None:
        out["reason"] = "not numerically comparable"
        return out
    out["fold"] = fold
    out["exact"] = abs(fold - 1.0) <= EXACT_REL_TOL
    out["within"] = {f"{t:g}x": fold <= t for t in TOLERANCE_FOLDS}
    for f, label in DECADE_FOLDS.items():
        if abs(fold - f) / f <= DECADE_TOL:
            out["decade_error"] = label
            break
    return out


def relation_agreement(ours: Optional[str], theirs: Optional[str]) -> str:
    """Censoring agreement, which is a separate question from numerical agreement.

    A '>' against an exact value is a genuine disagreement about what was observed even when the
    numbers coincide: one says the true value lies beyond the number, the other says it is that
    number.
    """
    o = (ours or "=").strip() or "="
    t = (theirs or "=").strip() or "="
    if o == t:
        return "same_relation"
    o_cen, t_cen = o in CENSORED, t in CENSORED
    if o_cen and t_cen:
        return "both_censored_differently"
    if o_cen != t_cen:
        return "censored_vs_exact"
    return "different_relation"


def load_document_activities(con, doc_chembl_ids: List[str]) -> Dict[str, List[dict]]:
    """Every potency activity reported in each publication, with its full identity context.

    Keyed by document so the candidate set is bounded by the PAPER, as the chemists' own
    experiments were. An unscoped lookup across all of ChEMBL averaged 17.7 candidate targets per
    row against 2.9 when scoped, and overstated ambiguity accordingly.
    """
    if not doc_chembl_ids:
        return {}
    out: Dict[str, List[dict]] = defaultdict(list)
    CH = 400
    for i in range(0, len(doc_chembl_ids), CH):
        batch = doc_chembl_ids[i:i + CH]
        q = f"""
            SELECT d.chembl_id AS doc, md.chembl_id AS mol, cs.canonical_smiles AS smiles,
                   td.chembl_id AS target, td.pref_name AS target_name, td.organism AS organism,
                   td.target_type AS target_type,
                   a.standard_type, a.standard_relation, a.standard_value, a.standard_units,
                   a.type AS raw_type, a.relation AS raw_relation, a.value AS raw_value,
                   a.units AS raw_units,
                   ass.chembl_id AS assay, ass.description AS assay_desc,
                   ass.assay_type, ass.confidence_score
            FROM activities a
            JOIN assays ass        ON ass.assay_id = a.assay_id
            JOIN docs d            ON d.doc_id = ass.doc_id
            JOIN target_dictionary td ON td.tid = ass.tid
            JOIN molecule_dictionary md ON md.molregno = a.molregno
            LEFT JOIN compound_structures cs ON cs.molregno = md.molregno
            WHERE d.chembl_id IN ({','.join('?' * len(batch))})
              AND a.standard_type IN ({','.join('?' * len(POTENCY_TYPES))})
        """
        for r in con.execute(q, batch + list(POTENCY_TYPES)):
            keys = ("doc", "mol", "smiles", "target", "target_name", "organism", "target_type",
                    "standard_type", "standard_relation", "standard_value", "standard_units",
                    "raw_type", "raw_relation", "raw_value", "raw_units",
                    "assay", "assay_desc", "assay_type", "confidence_score")
            out[r[0]].append(dict(zip(keys, r)))
    return dict(out)


def endpoint_type(text: Optional[str]) -> Optional[str]:
    """Pull the measurement TYPE out of a free-text endpoint label.

    Our endpoint field describes the assay, e.g. "p38alpha IC50" or "HepG2 cell viability IC50".
    ChEMBL's standard_type is the bare type, "IC50". An exact string comparison between the two
    matches essentially nothing. The rest of the label names the target and biological context,
    which is genuine attribution evidence and is used elsewhere -- but it is not the type.

    Returns None when no known potency type appears, so the caller can skip the filter rather
    than narrow on a guess.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    up = text.upper()
    # Longest first, so EC50 is not matched inside AC50-like strings by accident.
    for t in sorted(POTENCY_TYPES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(t.upper())}\b", up):
            return t
    return None


def admissible(cands: List[dict], *, endpoint: Optional[str], target: Optional[str],
               organism: Optional[str]) -> List[dict]:
    """Narrow candidates by IDENTITY only. Values are never consulted here.

    Each filter is applied only when we actually hold the corresponding field: absent information
    must not silently narrow the candidate set, because that would turn a gap in our extraction
    into apparent precision.
    """
    out = list(cands)
    e = endpoint_type(endpoint)
    if e:
        out = [c for c in out if (c.get("standard_type") or "").upper() == e.upper()]
    if target:
        out = [c for c in out if c.get("target") == target]
    if organism:
        o = organism.strip().lower()
        out = [c for c in out if (c.get("organism") or "").strip().lower() == o]
    return out


def compare_record(ours: dict, candidates: List[dict]) -> dict:
    """One extracted measurement against its admissible ChEMBL candidates."""
    adm = admissible(candidates,
                     endpoint=ours.get("endpoint"),
                     target=ours.get("target_chembl_id"),
                     organism=ours.get("organism"))
    res: Dict[str, object] = {
        "n_candidates_in_document": len(candidates),
        "n_admissible": len(adm),
        "admissible_assays": sorted({c["assay"] for c in adm})[:10],
    }
    if not adm:
        res["outcome"] = "unmatched"
        res["note"] = ("no ChEMBL measurement matches on identity. This is not evidence the "
                       "extraction is wrong: ChEMBL does not curate every reported number.")
        return res
    if len(adm) > 1:
        # Deliberately NOT resolved by picking the nearest value.
        res["outcome"] = "ambiguous"
        res["distinct_targets"] = sorted({c["target"] for c in adm})
        res["distinct_values_nm"] = sorted({c["standard_value"] for c in adm
                                           if c["standard_value"] is not None})[:10]
        res["note"] = ("several measurements admissible on identity. Selecting the closest value "
                       "would make agreement a product of our own choice.")
        return res

    c = adm[0]
    ours_nm, ours_err = to_nm(ours.get("value_numeric"), ours.get("units"))
    theirs_nm, theirs_err = to_nm(c.get("standard_value"), c.get("standard_units"))
    res["unit_conversion"] = {"ours": ours_err, "theirs": theirs_err}
    res["standardized"] = classify_numeric(ours_nm, theirs_nm)
    # Published values compared only against published values.
    raw_ours_nm, _ = to_nm(ours.get("value_numeric"), ours.get("units"))
    raw_theirs_nm, _ = to_nm(c.get("raw_value"), c.get("raw_units"))
    res["original"] = classify_numeric(raw_ours_nm, raw_theirs_nm)
    res["relation"] = relation_agreement(ours.get("relation"), c.get("standard_relation"))
    res["chembl_assay"] = c["assay"]
    res["chembl_target"] = c["target"]

    std = res["standardized"]
    if std.get("exact"):
        res["outcome"] = "comparable"
        res["agreement"] = "exact"
    elif std.get("fold") is not None and std["within"].get("3x"):
        res["outcome"] = "comparable"
        res["agreement"] = "within_3x"
    elif std.get("fold") is None:
        res["outcome"] = "unmatched"
        res["agreement"] = "not_comparable"
    else:
        res["outcome"] = "contradicted"
        res["agreement"] = "beyond_tolerance"
    return res


def summarise(results: List[dict]) -> dict:
    """Counts only. No rates that mix the four outcomes into one denominator."""
    out = Counter(r.get("outcome") for r in results)
    comparable = [r for r in results if r.get("outcome") in ("comparable", "contradicted")]
    agree = Counter(r.get("agreement") for r in comparable)
    decades = Counter(r["standardized"]["decade_error"] for r in comparable
                      if r.get("standardized", {}).get("decade_error"))
    rels = Counter(r.get("relation") for r in comparable)
    return {
        "n_records": len(results),
        "outcomes": dict(out),
        "n_value_comparable": len(comparable),
        "agreement_bands": dict(agree),
        "unit_decade_errors": dict(decades),
        "relation_agreement": dict(rels),
        "note": ("Rates are reported over n_value_comparable, never over n_records: an unmatched "
                 "or ambiguous record carries no information about numerical agreement and "
                 "including it in the denominator would understate and overstate at once."),
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def doi_to_chembl_doc(con, dois) -> Dict[str, str]:
    """Map DOI to ChEMBL document id. Case- and whitespace-normalised on both sides."""
    want = {}
    for d in dois:
        if isinstance(d, str) and d.strip():
            want[d.strip().lower()] = d
    if not want:
        return {}
    out = {}
    for doi, cid in con.execute("SELECT doi, chembl_id FROM docs WHERE doi IS NOT NULL"):
        k = (doi or "").strip().lower()
        if k in want:
            out[want[k]] = cid
    return out


def chembl_molecules_by_structure(con, keys):
    """Canonical-structure key -> ChEMBL molecule id, for the molecules we actually need.

    Indexed lookups only. An earlier version canonicalised all 2.8M ChEMBL molecules to answer a
    question about a few thousand, used 1.6 GB and did not finish.
    """
    from src.covalentformer_eval.molkey import mol_key
    want = set(keys)
    hit = {}
    for cid, smi in con.execute(
            "SELECT md.chembl_id, cs.canonical_smiles FROM molecule_dictionary md "
            "JOIN compound_structures cs ON cs.molregno=md.molregno "
            "WHERE cs.canonical_smiles IS NOT NULL"):
        try:
            k = mol_key(smi).key
        except Exception:
            continue
        if k in want and k not in hit:
            hit[k] = cid
    return hit


def run(use: str = "quantitative", limit_papers: Optional[int] = None) -> dict:
    """Cross-validate one eligibility stratum."""
    import pandas as pd
    sys_path_fix = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    if sys_path_fix not in __import__("sys").path:
        __import__("sys").path.insert(0, sys_path_fix)
    from src.covalentformer_eval.adapters.v93_reference import V93Reference
    from src.covalentformer_eval.molkey import mol_key

    ref = V93Reference()
    pairs = ref.eligible_pairs(use)
    outcomes = ref._table("outcomes")
    papers = ref._table("papers")

    keep = set(pairs.pair_uid)
    oc = outcomes[outcomes.pair_uid.isin(keep)].copy()
    # A placeholder outcome records that no number was reported; it is not a measurement.
    if "outcome_is_placeholder" in oc.columns:
        oc = oc[~oc.outcome_is_placeholder.astype(str).isin(("1", "True", "true"))]
    print(f"[{use}] eligible pairs {len(pairs):,}; outcome rows {len(oc):,}", flush=True)

    pr = pairs.set_index("pair_uid")[["parent_smiles", "product_smiles", "paper_id"]]
    oc = oc.join(pr, on="pair_uid", rsuffix="_p")

    doi_map = papers.set_index("paper_id").doi.to_dict()
    con = connect()
    try:
        dois = sorted({doi_map.get(p) for p in oc.paper_id.unique()} - {None})
        doc_map = doi_to_chembl_doc(con, dois)
        print(f"[{use}] papers with a ChEMBL document: {len(doc_map):,} of {len(dois):,} DOIs",
              flush=True)

        docs = sorted(set(doc_map.values()))
        if limit_papers:
            docs = docs[:limit_papers]
        acts = load_document_activities(con, docs)
        print(f"[{use}] documents with potency activities: {len(acts):,}; "
              f"activity rows {sum(len(v) for v in acts.values()):,}", flush=True)

        smis = set(oc.parent_smiles.dropna()) | set(oc.product_smiles.dropna())
        keys = set()
        smi2key = {}
        for s in smis:
            try:
                k = mol_key(s).key
            except Exception:
                k = None
            smi2key[s] = k
            if k:
                keys.add(k)
        molmap = chembl_molecules_by_structure(con, keys)
        print(f"[{use}] molecules resolved in ChEMBL: {len(molmap):,} of {len(keys):,}",
              flush=True)
    finally:
        con.close()

    results = []
    for row in oc.itertuples(index=False):
        doc = doc_map.get(doi_map.get(row.paper_id))
        cands_doc = acts.get(doc, []) if doc else []
        for side, smi, val, cen in (
                ("before", row.parent_smiles, getattr(row, "value_before_numeric", None),
                 getattr(row, "censor_before", None)),
                ("after", row.product_smiles, getattr(row, "value_after_numeric", None),
                 getattr(row, "censor_after", None))):
            if val is None or (isinstance(val, float) and val != val):
                continue
            k = smi2key.get(smi)
            cid = molmap.get(k) if k else None
            cands = [c for c in cands_doc if c["mol"] == cid] if cid else []
            ours = {"endpoint": getattr(row, "endpoint", None),
                    "units": getattr(row, "units", None),
                    "value_numeric": float(val),
                    "relation": cen,
                    "target_chembl_id": None, "organism": None}
            r = compare_record(ours, cands)
            r.update({"pair_uid": row.pair_uid, "outcome_uid": row.outcome_uid, "side": side,
                      "paper_id": row.paper_id, "chembl_doc": doc,
                      "molecule_resolved": bool(cid),
                      "document_resolved": bool(doc)})
            results.append(r)
    return {"use": use, "results": results, "summary": summarise(results)}
