#!/usr/bin/env python3
"""Shared-300 controlled comparison: roster, loaders, canonicalisation.

Workstream 3 of the CF-v93 consolidation campaign. Read-only over both cohorts:
nothing under ``data/v93_claude_cohort/workspaces/*/answers/`` or
``data/v93_production_reference/`` is written, ever.

PROVISIONAL DEFINITIONS NOTICE
-----------------------------
Workstream 1 owns the unified eligibility / structural-resolution / numeric-parsing /
dedup definitions. At the time this module was written ``data/v93_d5k/`` contained only
CAMPAIGN_MANDATE.json, so W1's definitions had NOT landed. Every definition below is
therefore provisional and is applied *identically to both engines*, which is the property
the comparison actually needs: an asymmetry between engines invalidates the comparison,
whereas a shared imperfect rule only shifts both arms together.

Each definition is tagged PROVISIONAL-Wn in its docstring so W1 can diff against it.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from functools import lru_cache

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

CLAUDE_ROOT = os.path.join(REPO, "data", "v93_claude_cohort", "workspaces")
GPT_TASKS = os.path.join(REPO, "data", "v9_3_prod3000", "tasks_final")
GPT_TABLES = os.path.join(REPO, "data", "v93_production_reference", "tables")
DRAW_CLAUDE = os.path.join(REPO, "data", "v93_claude_cohort", "DRAW_CLAUDE_COHORT.json")
GPT_DESIGN = os.path.join(REPO, "data", "v9_3_prod3000", "ASSIGNMENT_DESIGN.json")
OUT = os.path.join(REPO, "data", "v93_d5k")


# ---------------------------------------------------------------------------
# Roster: the shared 300, with strata and the draw's own inclusion probabilities.
# ---------------------------------------------------------------------------

def shared300_roster() -> dict:
    """paper_id -> {stratum, inclusion_probability, weight, doi, n_compounds, quintile}.

    The two strata are NOT interchangeable. The draw oversampled 75 papers that the GPT
    cohort had already double-read (inclusion probability 0.394737) and took 225 from the
    remaining production pool (0.082721) -- a 4.77x enrichment. Pooling them unweighted
    biases any population estimate toward whatever is special about double-read papers.
    ``weight`` is 1/inclusion_probability, for Horvitz-Thompson population estimates.
    """
    d = json.load(open(DRAW_CLAUDE))
    roster = {}
    for key in ("shared_gpt_double_read", "shared_remaining"):
        for rec in d[key]:
            roster[rec["paper_id"]] = {
                "stratum": rec["stratum"],
                "inclusion_probability": rec["inclusion_probability"],
                "weight": 1.0 / rec["inclusion_probability"],
                "doi": rec.get("doi"),
                "n_compounds": rec.get("n_compounds"),
                "quintile": rec.get("quintile"),
            }
    return roster


def claude_internal_duplicate_roster() -> list:
    return list(json.load(open(DRAW_CLAUDE))["internal_duplicates"])


def gpt_declared_duplicates() -> list:
    return list(json.load(open(GPT_DESIGN))["duplicates"])


# ---------------------------------------------------------------------------
# Submission loading
# ---------------------------------------------------------------------------

def claude_submission_paths() -> dict:
    """paper_id -> [submission paths], every delivered reading (duplicates included)."""
    by_doc = defaultdict(list)
    for p in sorted(glob.glob(f"{CLAUDE_ROOT}/claude_*/answers/*.json")):
        if p.endswith(".meta.json"):
            continue
        by_doc[os.path.basename(p)[:-5]].append(p)
    return dict(by_doc)


def load_claude_submission(path: str):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def claude_primary_path(paths: list) -> str:
    """PROVISIONAL-W1: one reading per paper for Claude, mirroring the GPT adapter.

    The GPT adapter selects 'the primary passing reading per paper'. Claude submissions
    carry no reading_role, so the deterministic analogue is the lexicographically first
    workspace -- which is the earliest-dispatched workspace, i.e. the first reading. This
    is an arbitrary-but-symmetric tie-break, NOT a quality selection; selecting the richer
    of two readings would be exactly the retrospective enrichment W5 forbids.
    """
    return sorted(paths)[0]


# ---------------------------------------------------------------------------
# Field shape. Established from CONTRACT.md + several real submissions before any
# measurement, per the standing instruction (the '12,205 violations' lesson).
# ---------------------------------------------------------------------------

def dict_field(v):
    """objective / hypothesis / strategy are DICTS {text, quote}; tolerate bare strings."""
    if v is None:
        return None, None
    if isinstance(v, dict):
        t = v.get("text")
        q = v.get("quote")
        return (t if isinstance(t, str) and t.strip() else None,
                q if isinstance(q, str) and q.strip() else None)
    if isinstance(v, str):
        return (v if v.strip() else None), None
    return None, None


def nonempty(s) -> bool:
    return isinstance(s, str) and bool(s.strip())


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------

_CANON_CACHE: dict = {}


def canon_smiles(smi):
    """RDKit canonical SMILES, or None. Cached; silent on parse failure by design.

    String equality is NOT sufficient: a prior worker found alias SMILES for the same
    molecule across engines, so a string match understates agreement.
    """
    if not isinstance(smi, str) or not smi.strip():
        return None
    s = smi.strip()
    if s in _CANON_CACHE:
        return _CANON_CACHE[s]
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(s)
        out = Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        out = None
    _CANON_CACHE[s] = out
    return out


def norm_label(x):
    if not isinstance(x, str):
        return None
    s = unicodedata.normalize("NFKC", x).strip().casefold()
    return s or None


_WS = re.compile(r"\s+")


def norm_quote(s):
    """Whitespace-normalised, NFKC-folded quote text, for byte-exactness comparisons."""
    if not isinstance(s, str):
        return None
    t = _WS.sub(" ", unicodedata.normalize("NFKC", s)).strip()
    return t or None


# ---------------------------------------------------------------------------
# Numeric parsing -- PROVISIONAL-W1, applied identically to both engines.
# ---------------------------------------------------------------------------

_NUM = re.compile(r"[-+−]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def parse_numeric(v):
    """Leading number out of a measured value. U+2212 MINUS is handled (checker defect
    CHECKER_U2212_RANGE_DEFECT.json); ranges take the low end; '>'/'<' keep the bound."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = unicodedata.normalize("NFKC", str(v)).replace("−", "-").replace(",", "")
    m = _NUM.search(s)
    if not m:
        return None
    try:
        return float(m.group(0).replace("−", "-"))
    except ValueError:
        return None


def is_quantitative_outcome(o: dict) -> bool:
    """PROVISIONAL-W1: an outcome is quantitative when BOTH sides parse to a number."""
    return (parse_numeric(o.get("value_before")) is not None
            and parse_numeric(o.get("value_after")) is not None)
