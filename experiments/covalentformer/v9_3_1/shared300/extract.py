#!/usr/bin/env python3
"""Build ONE per-pair frame per engine, with identical rules applied to both.

Every derived predicate below is computed from the same code path for both engines. Where the
two submissions genuinely differ in shape (GPT arrives as ingested parquet, Claude as raw
submission JSON), the mapping is written out field by field so an asymmetry is visible rather
than buried.

PROVISIONAL-W1 definitions used here (identical across engines):
  eligible_structural  -- both parent and product resolve to an RDKit-parseable SMILES through
                          the SAME answer key (ANSWER_KEY_DO_NOT_SHIP.json) with the SAME
                          resolver (export_review_package.smiles_for), and the canonical SMILES
                          differ (a null edit is not a structural example).
  eligible_quantitative-- at least one outcome whose value_before and value_after BOTH parse to
                          a number by common.parse_numeric.
  pair identity        -- (paper_id, canonical parent SMILES, canonical product SMILES);
                          DIRECTED, so parent/product order is part of the identity.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import (GPT_TABLES, OUT, REPO, canon_smiles, claude_primary_path,  # noqa: E402
                    claude_submission_paths, dict_field, is_quantitative_outcome, load_claude_submission,
                    nonempty, norm_label, norm_quote, parse_numeric, shared300_roster)

# Two answer keys exist and BOTH are needed: the GPT key covers the 3,000 production papers,
# the Claude key the 2,296 fresh ones. They overlap on exactly the shared 300 and agree on all
# 10,625 label->SMILES mappings there, with ZERO disagreements -- so the structural ground truth
# is identical between cohorts, not merely the packets. The union is used so that Claude's
# internal-duplicate papers (disjoint from the 3,000) can be resolved at all; without it every
# Claude-Claude identity came back empty.
ANSWER_KEYS = (os.path.join(REPO, "data", "v9_3_prod3000", "ANSWER_KEY_DO_NOT_SHIP.json"),
               os.path.join(REPO, "data", "v93_claude_cohort", "ANSWER_KEY_DO_NOT_SHIP.json"))
ANSWER_KEY = ANSWER_KEYS[0]


# ---------------------------------------------------------------------------
# Pocket-reasoning vocabulary.
#
# Deliberately BROAD, per the standing lesson that a six-word probe nearly produced a false
# correction. Rates from a narrow vocabulary understate both engines; the asymmetry risk is
# nil because the identical vocabulary runs over both.
# ---------------------------------------------------------------------------

AA3 = ("ala|arg|asn|asp|cys|gln|glu|gly|his|ile|leu|lys|met|phe|pro|ser|thr|trp|tyr|val|sec|pyl")
RESIDUE_RE = re.compile(rf"\b(?:{AA3})[a-z]*[- ]?\d{{1,4}}\b", re.IGNORECASE)
RESIDUE_RE_1L = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}\b")

INTERACTION_STEMS = (
    "hydrogen bond", "h-bond", "hbond", "hydrogen-bond", "salt bridge", "salt-bridge",
    "pi-stack", "pi stack", "π-stack", "π stack", "stacking", "t-shaped",
    "hydrophobic contact", "hydrophobic interaction", "van der waals", "vdw",
    "halogen bond", "cation-π", "cation-pi", "chelat", "coordinat",
    "covalent bond", "covalent adduct", "michael acceptor", "warhead",
    "h-bond donor", "h-bond acceptor", "hinge binder", "hinge-binding", "bidentate",
    "π-π", "pi-pi", "dipole", "electrostatic interaction", "water-mediated",
)
SPATIAL_STEMS = (
    "pocket", "subpocket", "sub-pocket", "cleft", "groove", "cavity", "channel",
    "buried", "solvent-exposed", "solvent exposed", "surface-exposed", "occupanc",
    "occupies", "occupy", "steric clash", "clash", "vector", "exit vector",
    "back pocket", "front pocket", "selectivity pocket", "hydrophobic pocket",
    "p-loop", "gatekeeper", "allosteric site", "active site", "binding site",
    "s1 pocket", "s2 pocket", "s1'", "s2'", "deep pocket", "shallow",
    "ångstr", "angstrom", " Å", "crystal structure", "co-crystal", "cocrystal",
    "docking", "docked", "x-ray", "pdb", "conformation", "dihedral", "torsion",
    "protrud", "extend into", "points into", "projects into", "oriented toward",
)


def _hay(*parts) -> str:
    t = " ".join(p for p in parts if isinstance(p, str) and p.strip())
    return unicodedata.normalize("NFKC", t)


def pocket_signals(text: str) -> dict:
    low = text.casefold()
    res = set(m.group(0).casefold() for m in RESIDUE_RE.finditer(text))
    res |= set(m.group(0) for m in RESIDUE_RE_1L.finditer(text))
    inter = [s for s in INTERACTION_STEMS if s in low]
    spat = [s for s in SPATIAL_STEMS if s in low]
    return {"n_residue_mentions": len(res),
            "residues": sorted(res)[:12],
            "has_residue": bool(res),
            "n_interaction_terms": len(inter),
            "has_interaction": bool(inter),
            "n_spatial_terms": len(spat),
            "has_spatial": bool(spat)}


# ---------------------------------------------------------------------------
# Structural resolution -- the SAME resolver for both engines.
# ---------------------------------------------------------------------------

_KEYIDX = None


def keyidx():
    global _KEYIDX
    if _KEYIDX is None:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from export_review_package import answer_key
        merged = {}
        for path in ANSWER_KEYS:
            if not os.path.exists(path):
                continue
            for doc, labels in answer_key(path).items():
                if labels:
                    merged.setdefault(doc, {}).update(labels)
        _KEYIDX = merged
    return _KEYIDX


def resolve(pid, label):
    from export_review_package import smiles_for
    return smiles_for(keyidx(), pid, label)


def structural(pid, before_label, after_label, parent_given=None, product_given=None):
    """Resolve a directed pair to canonical SMILES.

    ``*_given`` lets the GPT arm use the structure its own ingest already resolved; the answer-key
    replay is run for BOTH engines regardless and recorded separately, so the comparison can be
    made on the replay alone (fully symmetric) and the ingest's own column is only a cross-check.
    """
    rp, rq = resolve(pid, before_label), resolve(pid, after_label)
    cp_replay, cq_replay = canon_smiles(rp), canon_smiles(rq)
    cp_given, cq_given = canon_smiles(parent_given), canon_smiles(product_given)
    return {
        "parent_smiles_replay": cp_replay, "product_smiles_replay": cq_replay,
        "parent_smiles_given": cp_given, "product_smiles_given": cq_given,
        "resolved_replay": bool(cp_replay and cq_replay),
        "resolved_given": bool(cp_given and cq_given),
        "null_edit_replay": bool(cp_replay and cq_replay and cp_replay == cq_replay),
        "identity_replay": (pid, cp_replay, cq_replay) if (cp_replay and cq_replay) else None,
        "identity_label": (pid, str(before_label or "").strip().casefold(),
                           str(after_label or "").strip().casefold()),
        "identity_given": (pid, cp_given, cq_given) if (cp_given and cq_given) else None,
    }


# ---------------------------------------------------------------------------
# Claude arm
# ---------------------------------------------------------------------------

def claude_pairs(papers: set, which: str = "primary") -> list:
    """Per-pair records for the Claude cohort on a paper set.

    ``which`` = 'primary' (one reading per paper) or 'all' (every delivered reading).
    """
    subs = claude_submission_paths()
    rows = []
    for doc in sorted(papers):
        paths = subs.get(doc) or []
        if not paths:
            continue
        chosen = [claude_primary_path(paths)] if which == "primary" else sorted(paths)
        for path in chosen:
            j = load_claude_submission(path)
            if j is None:
                continue
            ws = path.split(os.sep)[-3]
            for ei, ep in enumerate(j.get("episodes") or []):
                obj_t, obj_q = dict_field(ep.get("objective"))
                hyp_t, hyp_q = dict_field(ep.get("hypothesis"))
                str_t, str_q = dict_field(ep.get("strategy"))
                pcs = ep.get("pair_changes") or []
                for pi, p in enumerate(pcs):
                    outs = p.get("outcomes") or []
                    mech_q = p.get("mechanism_quote")
                    if not nonempty(mech_q):
                        mech_q = ep.get("mechanism_quote") if nonempty(ep.get("mechanism_quote")) else None
                    st = structural(doc, p.get("before"), p.get("after"))
                    hay = _hay(obj_t, obj_q, hyp_t, hyp_q, str_t, str_q, mech_q,
                               p.get("change_quote"), p.get("note"), ep.get("note"),
                               p.get("intent_pair_link_quote"),
                               *[o.get("note") for o in outs])
                    rows.append({
                        "engine": "claude", "reading_key": ws, "paper_id": doc,
                        "episode_key": f"{ws}|{ep.get('episode_id') or ei}",
                        "pair_key": f"{ws}|{ep.get('episode_id') or ei}|{pi}",
                        "before_label": p.get("before"), "after_label": p.get("after"),
                        "objective_text": obj_t, "objective_quote": obj_q,
                        "hypothesis_text": hyp_t, "hypothesis_quote": hyp_q,
                        "strategy_text": str_t, "strategy_quote": str_q,
                        "mechanism_quote": mech_q,
                        "comparison_quote": p.get("comparison_quote"),
                        "change_quote": p.get("change_quote"),
                        "pair_source": p.get("pair_source"),
                        "n_outcomes": len(outs),
                        "n_quant_outcomes": sum(1 for o in outs if is_quantitative_outcome(o)),
                        "outcomes": [{"endpoint": o.get("endpoint"), "units": o.get("units"),
                                      "vb": parse_numeric(o.get("value_before")),
                                      "va": parse_numeric(o.get("value_after")),
                                      # raw, UNPARSED strings: parse_numeric drops censoring
                                      # operators ('>', '<') and any trailing qualifier, so an
                                      # identical parsed tuple can hide '>10000' vs '10000'.
                                      # Added for the W6 measurement reconciliation; purely
                                      # additive, no existing consumer reads these keys.
                                      "vb_raw": o.get("value_before"),
                                      "va_raw": o.get("value_after"),
                                      "table_id": o.get("table_id"), "column": o.get("column"),
                                      "source": o.get("source"),
                                      "dir": o.get("observed_direction")} for o in outs],
                        "value_suspect": any(o.get("value_suspect") for o in outs) or bool(p.get("value_suspect")),
                        "unit_suspect": any(o.get("unit_suspect") for o in outs),
                        "bases": sorted({str(o.get("objective_met_basis")) for o in outs
                                         if o.get("objective_met_basis")}),
                        "author_stated": any((o.get("objective_met_basis") or "") == "author_stated"
                                             for o in outs),
                        **st,
                        **pocket_signals(hay),
                    })
    return rows


# ---------------------------------------------------------------------------
# GPT arm
# ---------------------------------------------------------------------------

def gpt_pairs(papers: set, which: str = "primary") -> list:
    import pandas as pd
    pr = pd.read_parquet(os.path.join(GPT_TABLES, "pairs.parquet"))
    ep = pd.read_parquet(os.path.join(GPT_TABLES, "episodes.parquet"))
    ou = pd.read_parquet(os.path.join(GPT_TABLES, "outcomes.parquet"))
    pr = pr[pr.paper_id.isin(papers)]
    if which == "primary":
        pr = pr[pr.reading_role.astype(str) == "primary"]
    ep = ep[ep.episode_uid.isin(set(pr.episode_uid))].set_index("episode_uid")
    ou = ou[ou.pair_uid.isin(set(pr.pair_uid))]
    obyp = defaultdict(list)
    for r in ou.itertuples():
        obyp[r.pair_uid].append(r)
    rows = []
    for r in pr.itertuples():
        e = ep.loc[r.episode_uid] if r.episode_uid in ep.index else None
        obj_t = e["objective"] if e is not None else None
        obj_q = e["objective_quote"] if e is not None else None
        hyp_t = e["hypothesis_text"] if e is not None else None
        hyp_q = e["hypothesis_quote"] if e is not None else None
        str_t = e["strategy"] if e is not None else None
        str_q = e["strategy_quote"] if e is not None else None
        outs = obyp.get(r.pair_uid, [])
        st = structural(r.paper_id, r.before_label, r.after_label,
                        getattr(r, "parent_smiles", None), getattr(r, "product_smiles", None))
        hay = _hay(obj_t, obj_q, hyp_t, hyp_q, str_t, str_q, r.mechanism_quote,
                   r.change_quote, r.pair_note, (e["episode_note"] if e is not None else None),
                   r.intent_pair_link_quote, r.interpretation,
                   *[o.outcome_note for o in outs])
        rows.append({
            "engine": "gpt", "reading_key": r.reading_uid, "paper_id": r.paper_id,
            "episode_key": r.episode_uid, "pair_key": r.pair_uid,
            "before_label": r.before_label, "after_label": r.after_label,
            "objective_text": obj_t if nonempty(obj_t) else None,
            "objective_quote": obj_q if nonempty(obj_q) else None,
            "hypothesis_text": hyp_t if nonempty(hyp_t) else None,
            "hypothesis_quote": hyp_q if nonempty(hyp_q) else None,
            "strategy_text": str_t if nonempty(str_t) else None,
            "strategy_quote": str_q if nonempty(str_q) else None,
            "mechanism_quote": r.mechanism_quote if nonempty(r.mechanism_quote) else None,
            "comparison_quote": r.comparison_quote if nonempty(r.comparison_quote) else None,
            "change_quote": r.change_quote,
            "pair_source": r.pair_source,
            "n_outcomes": len(outs),
            "n_quant_outcomes": sum(1 for o in outs if is_quantitative_outcome(
                {"value_before": o.value_before, "value_after": o.value_after})),
            "outcomes": [{"endpoint": o.endpoint, "units": o.units,
                          "vb": parse_numeric(o.value_before),
                          "va": parse_numeric(o.value_after),
                          "vb_raw": o.value_before, "va_raw": o.value_after,
                          "table_id": o.table_id, "column": o.column, "source": o.source,
                          "dir": o.observed_direction} for o in outs],
            "value_suspect": any(str(o.value_suspect).strip().lower() in ("1", "true", "yes")
                                 for o in outs),
            "unit_suspect": any(str(o.unit_suspect).strip().lower() in ("1", "true", "yes")
                                for o in outs),
            "bases": sorted({str(o.objective_met_basis) for o in outs
                             if o.objective_met_basis and str(o.objective_met_basis) != "None"}),
            "author_stated": any(str(o.objective_met_basis) == "author_stated" for o in outs),
            **st,
            **pocket_signals(hay),
        })
    return rows
