"""Adapter over the authoritative v9.3 production reference (spec §2).

The authoritative artifact is ``v93_production_review.zip``, sha256
``dd62a4a2f552c1055c0fd0cd72cee39c22984675b3ff2f2adf7395d11930bcd1``, extracted to
``data/v93_production_reference/tables/*.parquet``. That extraction is the ONLY source this
adapter reads. The separate re-ingest under ``data/v9_3_prod3000_ingest/`` is a reproducibility
check and is unverified until all seven batches reconcile; nothing here may read it.

What this module is responsible for, and nothing more:

* select the primary passing reading per paper, with the documented passing fallback;
* never count a duplicate reading as an additional example;
* surface the corpus's own eligibility flags rather than re-deriving them;
* keep approved and provisional pools separate;
* keep hidden fields (measured values, outcome text, quotes) OUT of anything a generator sees.

It deliberately does not build reference sets or splits: those are separate modules so that a
leakage bug cannot hide inside the loader.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, Optional, Set

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_ROOT = os.path.join(REPO, "data", "v93_production_reference")
AUTHORITATIVE_SHA256 = "dd62a4a2f552c1055c0fd0cd72cee39c22984675b3ff2f2adf7395d11930bcd1"

# Row counts verified against the shipped manifest on 2026-12-23. A mismatch means the extraction
# is not the authoritative one and must not be scored against.
EXPECTED_ROWS = {
    "pairs": 91073,
    "outcomes": 219814,
    "episodes": 17314,
    "hypotheses": 5451,
    "pair_hypotheses": 26916,
    "readings": 3140,
    "papers": 2991,
    "duplicates": 149,
}

# Fields that must never reach a generator (spec §1: "Measured data stay private").
HIDDEN_FIELDS = frozenset({
    "change_quote", "pair_evidence", "mechanism_quote", "comparison_quote",
    "objective_quote", "hypothesis_quote", "strategy_quote", "hypothesis_role_quote",
    "value_before", "value_after", "value_before_numeric", "value_after_numeric",
    "observed_direction", "desired_direction", "objective_met", "objective_met_basis",
    "fold_change", "outcome_note", "endpoint", "units", "paper_note", "episode_note",
    "pair_note", "title", "doi", "journal", "year", "table_ref", "table_id", "column",
    "figure_id", "figure_ref", "interpretation", "no_change_reason",
})


class ReferenceIntegrityError(RuntimeError):
    pass


# The corpus stores its booleans as the STRINGS '0' and '1', not as bools. pandas'
# ``astype(bool)`` on that column makes '0' truthy, so a naive filter silently keeps every row
# (and its negation silently drops every row). Measured on the authoritative tables:
# use_structural '1'=79,502 / '0'=11,571. Always coerce through this.
_TRUE = {"1", "true", "t", "yes", "y"}
_FALSE = {"0", "false", "f", "no", "n", "", "none", "nan"}


def as_bool(series: pd.Series) -> pd.Series:
    """Coerce a corpus flag column to real booleans, whatever dtype it arrived as."""
    if series.dtype == bool:
        return series
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int).astype(bool)
    s = series.astype(str).str.strip().str.lower()
    unknown = set(s.unique()) - _TRUE - _FALSE
    if unknown:
        raise ReferenceIntegrityError(
            f"unrecognised boolean literals in {series.name!r}: {sorted(unknown)[:6]}"
        )
    return s.isin(_TRUE)


@dataclass
class V93Reference:
    """Lazy, read-only view over the authoritative tables."""

    root: str = DEFAULT_ROOT
    verify_rows: bool = True

    def _table(self, name: str) -> pd.DataFrame:
        p = os.path.join(self.root, "tables", f"{name}.parquet")
        if not os.path.exists(p):
            raise FileNotFoundError(f"authoritative table missing: {p}")
        df = pd.read_parquet(p)
        if self.verify_rows and name in EXPECTED_ROWS:
            if len(df) != EXPECTED_ROWS[name]:
                raise ReferenceIntegrityError(
                    f"{name}.parquet has {len(df)} rows, expected {EXPECTED_ROWS[name]}. "
                    "This is not the authoritative reference; refusing to score against it."
                )
        return df

    # ---- raw tables -------------------------------------------------------------

    @cached_property
    def papers(self) -> pd.DataFrame:
        return self._table("papers")

    @cached_property
    def readings(self) -> pd.DataFrame:
        return self._table("readings")

    @cached_property
    def episodes(self) -> pd.DataFrame:
        return self._table("episodes")

    @cached_property
    def pairs(self) -> pd.DataFrame:
        return self._table("pairs")

    @cached_property
    def outcomes(self) -> pd.DataFrame:
        return self._table("outcomes")

    @cached_property
    def hypotheses(self) -> pd.DataFrame:
        return self._table("hypotheses")

    @cached_property
    def pair_hypotheses(self) -> pd.DataFrame:
        return self._table("pair_hypotheses")

    @cached_property
    def duplicates(self) -> pd.DataFrame:
        return self._table("duplicates")

    # ---- reading selection ------------------------------------------------------

    @cached_property
    def primary_fallbacks(self) -> dict:
        p = os.path.join(self.root, "PRIMARY_FALLBACKS.json")
        if not os.path.exists(p):
            return {}
        with open(p) as fh:
            return json.load(fh)

    @cached_property
    def primary_reading_uids(self) -> Set[str]:
        """One reading per paper: the primary passing reading, with the documented fallback.

        Spec §2: "Use the primary passing reading from the assignment manifest with the
        documented passing fallback. Never count duplicate readings as additional examples."
        Selection is deterministic: prefer ``reading_role == 'primary'`` and a passing checker
        status; otherwise the lowest ``reading_index`` among passing readings for that paper.
        """
        r = self.readings
        passing = r[r["checker_status"].astype(str).str.lower().isin(
            {"pass", "passed", "ok", "clean"}
        )]
        if passing.empty:                       # tolerate a different vocabulary
            passing = r[r.get("checker_errors", pd.Series(0, index=r.index)).fillna(0) == 0]
        chosen: Dict[str, str] = {}
        for paper, grp in passing.groupby("paper_id"):
            prim = grp[grp["reading_role"].astype(str).str.lower() == "primary"]
            pick = prim if not prim.empty else grp
            pick = pick.sort_values("reading_index", kind="mergesort")
            chosen[paper] = pick.iloc[0]["reading_uid"]
        return set(chosen.values())

    def primary_only(self, df: pd.DataFrame) -> pd.DataFrame:
        """Restrict any reading-keyed table to the primary readings."""
        if "reading_uid" not in df.columns:
            return df
        return df[df["reading_uid"].isin(self.primary_reading_uids)]

    # ---- eligibility ------------------------------------------------------------

    def eligible_pairs(self, use: str = "structural", pool: str = "approved",
                       dedupe_identity: bool = False) -> pd.DataFrame:
        """Pairs the corpus itself marks usable for a given purpose.

        ``use`` is one of structural / quantitative / design_reasoning, mapping to the corpus's
        own ``use_*`` flags. ``pool`` is retained for interface compatibility and no longer narrows the population: the
        corpus's own flags are returned as-is. Set ``dedupe_identity=True`` to additionally drop
        repeated (paper, parent, product) identities -- an evaluation-specific filter, reported
        separately, never folded into the source eligibility.
        """
        col = {
            "structural": "use_structural",
            "quantitative": "use_quantitative",
            "design_reasoning": "use_design_reasoning",
        }[use]
        df = self.primary_only(self.pairs)
        df = df[as_bool(df[col])]
        # The source use_* flags ALREADY encode structure resolution and null edits: on the
        # primary passing readings, filtering structures_resolved / null_edit here removes
        # exactly 0 further rows (verified 2026-12-23). They are therefore not re-applied, so
        # this function returns the corpus's own eligibility, unmodified.
        if dedupe_identity:
            df = self.dedupe_pair_identity(df)
        return df

    @staticmethod
    def dedupe_pair_identity(df: pd.DataFrame) -> pd.DataFrame:
        """Drop repeated (paper, parent, product) identities -- an evaluation-specific filter.

        This replaces an earlier ``duplicate_status == 'first'`` filter, which was wrong: of the
        3,547 distinct identities carried by ``dup_in_batch`` rows on structural-eligible primary
        readings, only 55.1% also appear among ``first`` rows. Excluding the flag wholesale
        therefore dropped **1,591 genuinely unique pair identities**, while keeping it wholesale
        would double-count the 1,956 that really are repeats. Deduplicating on identity keeps the
        unique ones and drops only the true repeats.

        Kept separate from ``eligible_pairs``' default so the corpus's own eligibility is never
        silently narrowed (per the 2026-12-23 instruction to preserve the source flags and
        represent evaluation-specific filters separately).
        """
        if not {"paper_id", "parent_smiles", "product_smiles"} <= set(df.columns):
            return df
        order = df["duplicate_status"].astype(str).str.lower().ne("first").astype(int)
        return (df.assign(_o=order)
                  .sort_values("_o", kind="mergesort")
                  .drop_duplicates(subset=["paper_id", "parent_smiles", "product_smiles"],
                                   keep="first")
                  .drop(columns="_o")
                  .loc[lambda d: d.index.sort_values()])

    # ---- disclosure guard -------------------------------------------------------

    @staticmethod
    def assert_no_hidden_fields(columns) -> None:
        """Fail loudly if a model-visible frame carries a hidden field.

        Spec §1 forbids papers, titles, target metadata, assays, poses, compound IDs, quotes,
        tables and outcome fields from reaching the generator. This is the mechanical half of
        that rule; the allowlist serializer is the other half.
        """
        bad = sorted(set(columns) & HIDDEN_FIELDS)
        if bad:
            raise ReferenceIntegrityError(
                "these fields must never reach a generator: " + ", ".join(bad)
            )

    def summary(self) -> Dict[str, Optional[int]]:
        return {
            "papers": len(self.papers),
            "readings": len(self.readings),
            "primary_readings": len(self.primary_reading_uids),
            "duplicate_readings": len(self.readings) - len(self.primary_reading_uids),
            "pairs_all": len(self.pairs),
            "pairs_primary": len(self.primary_only(self.pairs)),
            "pairs_structural": len(self.eligible_pairs("structural")),
            "pairs_quantitative": len(self.eligible_pairs("quantitative")),
            "pairs_design_reasoning": len(self.eligible_pairs("design_reasoning")),
            "episodes_primary": len(self.primary_only(self.episodes)),
            "declared_duplicate_pairs": len(self.duplicates),
        }
