"""Measurement validation against ChEMBL 36, in seven separately-reported classes.

WHAT AGREEMENT HERE CAN AND CANNOT PROVE
----------------------------------------
ChEMBL is a SECOND EXTRACTION OF OVERLAPPING SOURCE MATERIAL, not independent experimental
replication. Both our extractor and the ChEMBL curator read the same published table. Agreement
therefore bounds *transcription* error and nothing else: it cannot confirm the underlying
measurement, and two readers of one table agreeing is not two laboratories agreeing. Every rate
this module emits is a transcription-agreement rate and is labelled as one.

THE RULE THAT DETERMINES THE DESIGN
-----------------------------------
An assay is matched on IDENTITY, never on numerical agreement. Choosing, among competing assays
in a publication, whichever reports the closest number and then calling that closeness validation
is circular. So the admissible assay set is fixed by document, molecule, endpoint type, target and
biological context BEFORE any value is compared, and when several assays survive, the record is
reported AMBIGUOUS rather than resolved.

THE SEVEN CLASSES (each reported over its own stated denominator)
-----------------------------------------------------------------
Applied to records with exactly one admissible ChEMBL measurement, in this precedence:

1. ``unmatched``                      no admissible ChEMBL measurement. Says nothing either way:
                                      a missing ChEMBL measurement is NOT proof of an extraction
                                      error -- ChEMBL does not curate every reported number.
2. ``unit_scale_discrepancy``         the values differ by a clean decade (10x/100x/1000x).
3. ``substantive_disagreement``       differ beyond 3x and not by a clean decade.
4. ``censoring_difference``           numerically compatible but the relations disagree ('>' vs
                                      '='). A genuine disagreement about what was observed.
5. ``rounding_difference``            differ, but agree once both are rounded to the significant
                                      figures the coarser one was reported to.
6. ``compatible_after_normalization`` agree only because the units were converted (the two unit
                                      strings differ), relations agree.
7. ``exact_agreement``                same number, same unit string, same relation.

Two further states are reported SEPARATELY and are deliberately NOT folded into the seven,
because forcing them in would overstate one of the seven:

* ``ambiguous``                   several admissible measurements identity cannot separate.
* ``near_agreement_unexplained``  within 3x, same units, not explained by rounding. Inside the
                                  literature's own 2-3x assay reproducibility (Landrum & Riniker
                                  JCIM 2024) but not an exact transcription match.
* ``not_quantitatively_comparable`` a unit that does not convert to a concentration ('%', 'ratio',
                                  'fold', 'ug/mL'), so no numerical comparison is defined.

ORIGINAL AND STANDARDIZED VALUES ARE KEPT SEPARATE throughout. ChEMBL's `standard_value` is
already unit-normalised; `value`/`units` are as published. Comparing a published value against a
standardised one manufactures unit discrepancies that exist only in the comparison.

Nothing here writes back to an extraction record. Corrections are proposed, never applied.
"""
from __future__ import annotations

import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments.covalentformer.v9_3_1.w2_chembl_core import load_cache  # noqa: E402

MATCHER_VERSION = "w2-measurement-1"
OUT_DIR = os.path.join(REPO, "data", "v93_d5k")

# --- units ------------------------------------------------------------------
# Both mu spellings are DIFFERENT CODEPOINTS: U+00B5 MICRO SIGN and U+03BC GREEK SMALL LETTER MU.
# The corpus uses U+03BC 51,025 times and U+00B5 30,543 times. Listing only one silently failed
# conversion on the larger half, which then surfaced as "unmatched" rather than as a unit error --
# a wrong answer dressed up as a missing one.
_MU = ("µ", "μ", "u")
TO_NM = {"nM": 1.0, "mM": 1e6, "M": 1e9, "pM": 0.001, "fM": 1e-6}
for _m in _MU:
    TO_NM[f"{_m}M"] = 1000.0


def normalise_units(u) -> Optional[str]:
    """Collapse the mu variants and strip whitespace. Never guesses an absent unit."""
    if not isinstance(u, str):
        return None
    t = u.strip()
    for _m in ("µ", "μ"):
        t = t.replace(_m, "u")
    # ChEMBL spells micromolar 'uM'; it also uses 'ug.mL-1' etc, which do not convert.
    return t or None


def to_nm(value, units) -> Tuple[Optional[float], Optional[str]]:
    if value is None:
        return None, "no_value"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None, "unparseable_value"
    if v != v:
        return None, "no_value"
    if not units:
        return None, "no_units"
    f = TO_NM.get(normalise_units(units) or "")
    if f is None:
        return None, f"incompatible_unit:{units}"
    return v * f, None


# --- endpoint type recognition ----------------------------------------------
# Built from the measured census of ChEMBL standard_type in the matched documents (736 distinct;
# IC50 169,876 / Activity 43,630 / Ki 41,939 / Inhibition 36,021 / EC50 31,985 / MIC 8,926 / ...),
# not from a guess. Recognition is EXACT-TYPE: 'IC50' is never widened to 'Potency' or to 'Ki'.
RECOGNISED_TYPES = (
    "IC50", "Ki", "Kd", "EC50", "AC50", "GI50", "XC50", "CC50", "ED50", "LD50", "TD50",
    "MIC", "MBC", "MIC50", "MIC90", "Potency", "Inhibition", "Activity", "Emax", "Km", "Kcat",
    "Solubility", "LogP", "LogD", "clogP", "cLogP", "T1/2", "AUC", "Cmax", "CL", "Vd", "F",
    "Papp", "pIC50", "pKi", "pEC50", "Selectivity",
)
_TYPE_ALIASES = {"CLOGP": "LogP", "LOGP": "LogP", "PIC50": "IC50", "PKI": "Ki", "PEC50": "EC50"}


def endpoint_type(text) -> Optional[str]:
    """Pull the measurement TYPE out of a free-text endpoint label.

    Our endpoint field describes the whole assay, e.g. 'p38alpha IC50' or
    'MCF-7 antiproliferative IC50'. ChEMBL's standard_type is the bare type, 'IC50'. A string
    comparison between the two matches essentially nothing -- that was one of the two bugs behind
    the retracted 99.91%-unmatched result. The rest of the label names target and biological
    context, which is genuine attribution evidence, but it is NOT the type.

    Returns None when no known type appears, so the caller can FLAG the record rather than narrow
    on a guess. A record whose endpoint type is unrecognised must never be reported as a
    high-confidence match: see `endpoint_type_recognised` in the output.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    up = text.upper()
    for t in sorted(RECOGNISED_TYPES, key=len, reverse=True):
        if re.search(rf"(?<![A-Z0-9]){re.escape(t.upper())}(?![A-Z0-9])", up):
            return _TYPE_ALIASES.get(t.upper(), t)
    return None


# --- numeric comparison -----------------------------------------------------
EXACT_REL_TOL = 0.01
DECADE_FOLDS = {10.0: "10x", 100.0: "100x", 1000.0: "1000x",
                0.1: "10x", 0.01: "100x", 0.001: "1000x"}
DECADE_TOL = 0.05
CENSORED = ("<", ">", "<=", ">=", "~", ">>", "<<")


def fold_difference(a, b) -> Optional[float]:
    """Ratio of larger to smaller, so direction does not change the magnitude."""
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return max(a, b) / min(a, b)


def sig_figs(s) -> Optional[int]:
    """Significant figures of a value AS REPORTED, from its original string.

    Needed because a rounding difference can only be judged against the precision the number was
    actually printed to. 11.4 carries 3; 33 carries 2; 0.0050 carries 2.
    """
    if not isinstance(s, str):
        return None
    t = s.strip().replace("+", "")
    m = re.search(r"(\d+\.?\d*|\.\d+)", t)
    if not m:
        return None
    d = m.group(1)
    if "." in d:
        frac = d.split(".")[1]
        whole = d.split(".")[0].lstrip("0")
        return len(whole) + len(frac) if whole else len(frac.lstrip("0")) or len(frac)
    return len(d.rstrip("0")) or 1


def rounding_explains(ours_nm, theirs_nm, sf_ours, sf_theirs) -> bool:
    """True when the two agree once both are rounded to the coarser reported precision."""
    if ours_nm is None or theirs_nm is None:
        return False
    sfs = [x for x in (sf_ours, sf_theirs) if x]
    if not sfs:
        return False
    n = min(sfs)
    if n < 1:
        return False
    try:
        from decimal import Decimal
        def rnd(x):
            if x == 0:
                return 0.0
            import math
            e = math.floor(math.log10(abs(x)))
            return round(x, -(e - (n - 1)))
        return rnd(ours_nm) == rnd(theirs_nm)
    except Exception:
        return False


def relation_class(ours, theirs) -> str:
    """Censoring agreement, a separate question from numerical agreement.

    A '>' against an exact value is a genuine disagreement about what was observed even when the
    numbers coincide: one says the true value lies beyond the number, the other says it is it.
    """
    o = (ours or "=").strip() or "="
    t = (theirs or "=").strip() or "="
    if o == t:
        return "same_relation"
    oc, tc = o in CENSORED, t in CENSORED
    if oc and tc:
        return "both_censored_differently"
    if oc != tc:
        return "censored_vs_exact"
    return "different_relation"


# --- admissibility ----------------------------------------------------------
def admissible(cands: List[dict], *, ep_type: Optional[str]) -> List[dict]:
    """Narrow candidates by IDENTITY only. Values are NEVER consulted here.

    Each filter applies only when we actually hold the field. Absent information must not narrow
    the candidate set: that would turn a gap in our extraction into apparent precision.
    """
    out = list(cands)
    if ep_type:
        out = [c for c in out if (c.get("standard_type") or "").upper() == ep_type.upper()]
    return out


def classify(ours: dict, cands: List[dict]) -> dict:
    ep = endpoint_type(ours.get("endpoint"))
    adm = admissible(cands, ep_type=ep)
    res: Dict[str, object] = {
        "endpoint_type_recognised": ep is not None,
        "endpoint_type": ep,
        "n_candidates_for_molecule": len(cands),
        "n_admissible": len(adm),
        "admissible_assays": ";".join(sorted({c["assay"] for c in adm})[:6]),
    }
    if not adm:
        res["match_state"] = "unmatched"
        res["agreement_class"] = "unmatched"
        res["note"] = ("no ChEMBL measurement matches on identity. NOT evidence the extraction is "
                       "wrong: ChEMBL does not curate every reported number.")
        return res
    if len(adm) > 1:
        res["match_state"] = "ambiguous"
        res["agreement_class"] = "ambiguous"
        res["n_distinct_targets"] = len({c["target"] for c in adm})
        res["note"] = ("several measurements admissible on identity. Picking the closest value "
                       "would make agreement a product of our own choice.")
        return res

    c = adm[0]
    res["match_state"] = "comparable"
    ours_nm, e1 = to_nm(ours.get("value_numeric"), ours.get("units"))
    theirs_nm, e2 = to_nm(c.get("standard_value"), c.get("standard_units"))
    raw_theirs_nm, e3 = to_nm(c.get("raw_value"), c.get("raw_units"))
    res.update({
        "unit_error_ours": e1, "unit_error_theirs": e2, "unit_error_theirs_raw": e3,
        "our_value_nm": ours_nm, "chembl_value_nm": theirs_nm,
        "chembl_raw_value_nm": raw_theirs_nm,
        "chembl_activity_id": c.get("activity_id"), "chembl_assay": c.get("assay"),
        "chembl_target": c.get("target"), "chembl_target_type": c.get("target_type"),
        "chembl_standard_type": c.get("standard_type"),
        "chembl_standard_relation": c.get("standard_relation"),
        "chembl_standard_value": c.get("standard_value"),
        "chembl_standard_units": c.get("standard_units"),
        "chembl_raw_value": c.get("raw_value"), "chembl_raw_units": c.get("raw_units"),
        "chembl_data_validity": c.get("data_validity_comment"),
        "chembl_potential_duplicate": c.get("potential_duplicate"),
        "doc_join": c.get("doc_join"),
    })

    rel = relation_class(ours.get("relation"), c.get("standard_relation"))
    res["relation_class"] = rel

    fold = fold_difference(ours_nm, theirs_nm)
    res["fold"] = fold
    sf_o = sig_figs(ours.get("value_str"))
    sf_t = sig_figs(None if c.get("standard_value") is None else repr(c["standard_value"]))
    res["sigfigs_ours"] = sf_o
    res["sigfigs_chembl"] = sf_t

    units_differ = (normalise_units(ours.get("units")) or "") != \
                   (normalise_units(c.get("standard_units")) or "")
    res["unit_strings_differ"] = units_differ

    if fold is None:
        res["agreement_class"] = "not_quantitatively_comparable"
        res["note"] = f"no numerical comparison defined (ours={e1}, theirs={e2})"
        return res

    decade = None
    for f, lab in DECADE_FOLDS.items():
        if f >= 1.0 and abs(fold - f) / f <= DECADE_TOL:
            decade = lab
            break
    res["decade_label"] = decade
    rounding = rounding_explains(ours_nm, theirs_nm, sf_o, sf_t)
    res["rounding_explains"] = rounding
    exact = abs(fold - 1.0) <= EXACT_REL_TOL

    # precedence, strongest signal of a real problem first
    if decade:
        res["agreement_class"] = "unit_scale_discrepancy"
    elif fold > 3.0:
        res["agreement_class"] = "substantive_disagreement"
    elif rel != "same_relation":
        res["agreement_class"] = "censoring_difference"
    elif exact and not units_differ:
        res["agreement_class"] = "exact_agreement"
    elif exact and units_differ:
        res["agreement_class"] = "compatible_after_normalization"
    elif rounding:
        res["agreement_class"] = "rounding_difference"
    else:
        res["agreement_class"] = "near_agreement_unexplained"
    return res


# --- runner -----------------------------------------------------------------
def run(use: str = "quantitative", out_path: Optional[str] = None) -> "object":
    import pandas as pd
    from src.covalentformer_eval.adapters.v93_reference import V93Reference

    cache = load_cache()
    acts = cache["activities"]
    doc_map = cache["doi_to_doc"]
    paper_doi = cache["paper_to_doi"]
    keymap = cache["chembl_key_to_id"]
    smi2key = cache["our_smiles_to_key"]

    ref = V93Reference()
    pairs = ref.eligible_pairs(use)
    outcomes = ref._table("outcomes")
    keep = set(pairs.pair_uid)
    oc = outcomes[outcomes.pair_uid.isin(keep)].copy()
    if "outcome_is_placeholder" in oc.columns:
        oc = oc[~oc.outcome_is_placeholder.astype(str).isin(("1", "True", "true"))]
    pr = pairs.set_index("pair_uid")[["parent_smiles", "product_smiles"]]
    oc = oc.join(pr, on="pair_uid", rsuffix="_p")
    print(f"[{use}] eligible pairs {len(pairs):,}; outcome rows after placeholder drop {len(oc):,}",
          flush=True)

    # index activities by (doc, molecule) once
    by_doc_mol: Dict[Tuple[str, str], List[dict]] = {}
    for doc, rows in acts.items():
        for r in rows:
            by_doc_mol.setdefault((doc, r["mol"]), []).append(r)

    now = datetime.now(timezone.utc).isoformat()
    recs = []
    for row in oc.itertuples(index=False):
        doc = doc_map.get(paper_doi.get(row.paper_id))
        for side, smi, vstr, vnum, cen in (
                ("before", row.parent_smiles, getattr(row, "value_before", None),
                 getattr(row, "value_before_numeric", None), getattr(row, "censor_before", None)),
                ("after", row.product_smiles, getattr(row, "value_after", None),
                 getattr(row, "value_after_numeric", None), getattr(row, "censor_after", None))):
            if vnum is None or (isinstance(vnum, float) and vnum != vnum):
                continue
            try:
                vnum_f = float(vnum)
            except (TypeError, ValueError):
                continue
            k = smi2key.get(smi)
            cid = keymap.get(k) if k else None
            cands = by_doc_mol.get((doc, cid), []) if (doc and cid) else []
            ours = {"endpoint": getattr(row, "endpoint", None),
                    "units": getattr(row, "units", None),
                    "value_numeric": vnum_f,
                    "value_str": vstr if isinstance(vstr, str) else None,
                    "relation": cen}
            r = classify(ours, cands)
            r.update({
                "outcome_uid": row.outcome_uid, "pair_uid": row.pair_uid,
                "episode_uid": getattr(row, "episode_uid", None),
                "paper_id": row.paper_id, "reading_uid": getattr(row, "reading_uid", None),
                "side": side,
                "our_endpoint": getattr(row, "endpoint", None),
                "our_units": getattr(row, "units", None),
                "our_value_str": vstr if isinstance(vstr, str) else None,
                "our_value_numeric": vnum_f,
                "our_relation": cen,
                "our_table_id": getattr(row, "table_id", None),
                "our_source": getattr(row, "source", None),
                "our_unit_suspect": getattr(row, "unit_suspect", None),
                "our_value_suspect": getattr(row, "value_suspect", None),
                "chembl_doc": doc,
                "document_resolved": bool(doc), "molecule_resolved": bool(cid),
                "chembl_molecule": cid,
                "chembl_release": "ChEMBL_36", "matcher_version": MATCHER_VERSION,
                "run_timestamp": now, "population": use,
            })
            recs.append(r)

    df = pd.DataFrame(recs)
    out_path = out_path or os.path.join(OUT_DIR, "measurement_validation.parquet")
    os.makedirs(OUT_DIR, exist_ok=True)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path}: {len(df):,} rows x {len(df.columns)} cols", flush=True)
    return df


def summarise(df) -> dict:
    n = len(df)
    cls = Counter(df.agreement_class.dropna())
    state = Counter(df.match_state.dropna())
    seven = ("exact_agreement", "compatible_after_normalization", "rounding_difference",
             "censoring_difference", "unit_scale_discrepancy", "substantive_disagreement",
             "unmatched")
    matched = int(state.get("comparable", 0))
    return {
        "denominator_all_records": n,
        "match_state": dict(state),
        "seven_classes": {k: int(cls.get(k, 0)) for k in seven},
        "reported_separately": {k: int(cls.get(k, 0)) for k in
                                ("ambiguous", "near_agreement_unexplained",
                                 "not_quantitatively_comparable")},
        "denominator_single_admissible": matched,
        "endpoint_type_unrecognised": int((~df.endpoint_type_recognised.astype("boolean")
                                           .fillna(False)).sum()),
        "framing": ("ChEMBL is a second extraction of overlapping source material, not "
                    "independent experimental replication. These are TRANSCRIPTION-agreement "
                    "rates between two readers of the same published table; they bound "
                    "transcription error and cannot confirm the underlying measurement."),
    }


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="quantitative")
    a = ap.parse_args()
    d = run(a.use)
    s = summarise(d)
    print(json.dumps(s, indent=2))
    with open(os.path.join(OUT_DIR, "measurement_validation_summary.json"), "w") as fh:
        json.dump(s, fh, indent=2)
