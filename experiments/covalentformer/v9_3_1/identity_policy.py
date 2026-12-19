#!/usr/bin/env python3
"""v9.3.1 MOLECULAR IDENTITY POLICY -- review-first, plus two mechanically demonstrable faults.

WHY THIS MODULE EXISTS
----------------------
The blinded 200-pair audit scored the v9.3 automated identity quarantine against independent
adjudication. Population-weighted, it is 16.9% precise and 17.0% sensitive. Implied over the
3,021-pair population: ~144 true identity faults, of which the detector catches ~23 and misses
~122, while removing ~111 sound pairs -- for a 0.6-point gain in identity accuracy
(95.1% -> 95.7%).

  * The RAW recall of 72.2% (13/18) must never be quoted. The audit strata are DEFINED by the
    detector's own predictions and predicted-faulty was oversampled 8.2x, so every true positive
    sits in a stratum of design weight 1.70-1.98 while every false negative sits in one of weight
    22.10-25.80. Weighted is the real number.

The lead's binding instruction follows from that: USE THE DETECTOR TO PRIORITISE VERIFICATION AND
RESERVE AUTOMATIC EXCLUSION FOR DEMONSTRATED FAULTS. This module is that policy. It is NOT a
redevelopment of the detector -- the channels, tiers and flag sets are untouched. Only the ACTION
taken on a flag changes, plus two cheap new review signals the auditors asked for.

DEMONSTRATED vs PRESUMPTIVE
---------------------------
DEMONSTRATED -- the record itself proves the fault, no paper reading required. Automatic
exclusion is preserved:
  * `null_edit__structures_identical_as_supplied`  -- parent and product are the SAME structure.
    Four confirmed in the run cohort: doc_8136/e5/p0, doc_8136/e5/p3, doc_8136/e7/p0,
    doc_47097/e1/p1, all four byte-identical SMILES strings. a07 and a09 both recommended a
    one-line `parent == product` check and they are right.
  * `both_identities_contradicted` / `one_identity_contradicted` -- an adjudicator read the paper
    and recorded a contradiction. That IS the demonstration.
  * `identity_materially_ambiguous__source_conflict` -- an adjudicated source conflict.
  * `label_case_collision__no_structure_returned` -- the lookup returned nothing, so there is no
    structure to train on. Vacuously demonstrated.

PRESUMPTIVE -- the flag is evidence that a human should look, not that the pair is wrong. These
move to `review_queue`:
  * `sweep_flagged_identity__tier_strong` -- 72 of the audited removals; 61 had BOTH endpoints
    verified by auditors.
  * `sweep_flagged_identity__tier_review` -- already a review queue; unchanged.
  * `null_edit__counterion_or_salt_difference_only` -- all 8 such removals in the audit sample
    were judged structurally CONSISTENT and 7 of 8 had both endpoints verified. A salt/counterion
    difference is a real edit at the salt level, not a null edit.
  * the two new checks below.

MEASURED EVIDENCE PROVENANCE OF THE FALSE POSITIVES (tested, reported either way)
--------------------------------------------------------------------------------
Hypothesis under test: the detector compares against MINED ANSWER-KEY labels while auditors read
the PDF, and three auditors independently found printed formula lines unreliable (doc_129458
prints C29H27N5O6 for five different compounds 10j-10n with five different masses; the masses
match the recorded structures to +-0.01 and the formulas are simply wrong). If true, the false
positives are an answer-key quality problem, not detector logic.

VERDICT: HALF-CONFIRMED, and the other half matters.
Of the 61 flagged-but-both-endpoints-verified pairs:
    33 (54.1%) formula-derived  (prose formula channel +- its shared-shape promotion; 1 table
                                 formula) -- the auditors' mechanism exactly
    28 (45.9%) duplicate_structure, subtype `one_record_under_several_labels` -- ONE ChEMBL
                                 molregno reused under several compound_keys. This channel never
                                 reads a printed formula at all.
     0 (0.0%)  tabulated-mass-derived
     0 (0.0%)  name-derived
Corpus-wide the MW/mass sweep read ZERO tables in this run and there is no name channel, so NO
flag anywhere in the 100-paper run came from the two channels the auditors found reliable. The
general claim therefore holds -- every false positive traces to an answer-key artefact and none to
a channel the auditors trust -- but the specific mechanism (bad printed formula lines) covers only
54% of them. Repairing formula lines alone would leave 46% of the false positives in place.

TWO NEW MECHANICALLY DETECTABLE FAULTS (a04's A-28)
---------------------------------------------------
Both are REVIEW signals under the policy above, never automatic exclusions.

A-28a `outcome_values_not_from_parent_label_row`
    Asserts that `values_before` comes from the `parent_label`'s own table row, by COLUMN
    POSITION: locate the column of the named table in which `values_after` sits exactly in the
    product_label's own row, then read the parent_label's own row at that same column.
    The product-side exact match is the calibrator -- it proves the row and column reading works
    for this table, so an absence on the parent side is informative rather than a parsing
    artefact. A footnote marker, 'NA' or an empty parent cell is UNVERIFIABLE, never a fault.
    Measured on the 3,021-pair run cohort: 8 findings in 2 papers, among them
    doc_17246/e0/p14 -- the wrong-parent 5x error two auditors found independently -- together
    with its two unaudited siblings e0/p13 and e0/p15, which carry the same substitution
    (compound 1's Table 6 values recorded against parent 14, whose own Table 1 row reads 0.7(2)).

A-28b `conjugate_formula_breaks_series_arithmetic`
    Recomputes conjugate product formulas from the paper's stated naming convention by exact
    formula arithmetic. Where a key label L2 is the conjugate of a label L, the element delta
    formula(L2) - formula(L) must be CONSTANT across the series cohort that shares L2's arm.
    Measured on the run cohort: 2 findings, both in doc_16893, zero in the other 99 papers.
    One of them is "5R2", which two auditors independently showed is structurally 5Q2 -- and
    indeed 5R2 and 5Q2 carry the same molregno 49430 and byte-identical SMILES. Its delta is
    C5N2O1S2 where its siblings 4R2 and 6R2 both give C9H8N2O3S2.

NOTHING HERE MUTATES THE ANSWER KEY OR THE FROZEN COHORT.
"""

from __future__ import annotations

import collections
import json
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

POLICY_VERSION = "v9.3.1-identity-review-first-1"

# --------------------------------------------------------------------------------------------
# scope vocabulary (shared with the correction layer and the exporter)
# --------------------------------------------------------------------------------------------
SCOPE_QUARANTINE_PAIR = "quarantine_pair"
SCOPE_EXCLUDE_PRIMARY = "exclude_from_primary_training"
SCOPE_NORMALISE_ONLY = "normalise_only"
SCOPE_GEN_ONLY = "quarantine_from_generation_training_only"
SCOPE_REVIEW_QUEUE = "review_queue"

REMOVING_SCOPES = frozenset({SCOPE_QUARANTINE_PAIR, SCOPE_EXCLUDE_PRIMARY, SCOPE_GEN_ONLY})

# --------------------------------------------------------------------------------------------
# reason classification
# --------------------------------------------------------------------------------------------
# The record itself proves the fault. Automatic exclusion is PRESERVED for these.
DEMONSTRATED_REASONS = frozenset({
    "both_identities_contradicted",
    "one_identity_contradicted",
    "identity_materially_ambiguous__source_conflict",
    "label_case_collision__no_structure_returned",
    "null_edit__structures_identical_as_supplied",
})

# The flag says LOOK, not WRONG. These move from exclusion to the review queue.
PRESUMPTIVE_REASONS = frozenset({
    "sweep_flagged_identity__tier_strong",
    "sweep_flagged_identity__tier_review",
    "null_edit__counterion_or_salt_difference_only",
    "outcome_values_not_from_parent_label_row",
    "conjugate_formula_breaks_series_arithmetic",
})

# Carry no exclusion of their own in either policy.
ADVISORY_REASONS = frozenset({
    "spurious_tautomer_edit__normalised_originals_preserved",
    "label_case_collision__resolved_exactly__no_action",
})

# Legacy reason string, kept so a legacy-policy report can be reproduced byte-for-byte.
LEGACY_NULL_EDIT_REASON = "null_edit__salt_normalisation_declared"


def is_demonstrated(reasons: Iterable[str]) -> bool:
    """True when at least one reason proves the fault from the record alone."""
    return any(r in DEMONSTRATED_REASONS for r in reasons)


def review_first_scope(reasons: List[str], legacy_scope: Optional[str],
                       gen_block_demonstrated: bool) -> str:
    """The review-first scope for one quarantine decision.

    `legacy_scope` is whatever the detector's own precedence assigned (None when it assigned
    nothing). `gen_block_demonstrated` is True only for a null edit whose two structures are the
    same as supplied.

    Automatic exclusion survives ONLY for a demonstrated fault. Everything else that would have
    been removed becomes `review_queue`; a record that carried no exclusion in the first place
    keeps its advisory scope.
    """
    if is_demonstrated(reasons):
        if gen_block_demonstrated and legacy_scope is None:
            return SCOPE_GEN_ONLY
        return legacy_scope or SCOPE_GEN_ONLY
    if any(r in PRESUMPTIVE_REASONS for r in reasons):
        return SCOPE_REVIEW_QUEUE
    return legacy_scope or SCOPE_NORMALISE_ONLY


# --------------------------------------------------------------------------------------------
# demonstrated null edit -- the one-line check a07 and a09 both asked for
# --------------------------------------------------------------------------------------------

# A missing structure is not a structure. Pandas reads an empty SMILES cell as NaN and `str()`
# turns it into the four characters "nan", so a naive `parent == product` test calls every pair
# with NO structure on either side a null edit. Measured on the run cohort that is 10 spurious
# hits (doc_72175 e6/e7 and doc_118858/e0/p4), which would have been removed under a reason
# asserting the two structures are the SAME when in fact neither exists. An unresolved pair is a
# different fault with a different scope; it is not this one.
_NOT_A_STRUCTURE = frozenset({"", "nan", "none", "null", "na", "n/a", "-", "?"})


def demonstrated_null_edit(parent_smiles, product_smiles, parses=None) -> bool:
    """A null edit that needs no chemistry to prove: the two SMILES strings are identical.

    Byte-identical after nothing but a strip. This is deliberately the STRICTEST possible test:
    it is the one the audit confirmed four times over (doc_8136/e5/p0, doc_8136/e5/p3,
    doc_8136/e7/p0, doc_47097/e1/p1) and it cannot fire on a salt, a tautomer or a stereo
    variant, each of which is a real edit at its own level.

    `parses(smiles) -> bool` is optional and, when given, is required to hold: it is the caller's
    own parser, so this module needs no RDKit. With it supplied, the check agrees EXACTLY with the
    chemistry-based `as_supplied` null-edit scan on the 3,021-pair run cohort (13 = 13), which is
    the useful result: a07's and a09's one-liner needs no RDKit, no canonicalisation and no
    tautomer model to find everything the chemistry finds.
    """
    a, b = str(parent_smiles or "").strip(), str(product_smiles or "").strip()
    if a.lower() in _NOT_A_STRUCTURE or a != b:
        return False
    return True if parses is None else bool(parses(a))


# --------------------------------------------------------------------------------------------
# evidence provenance -- which CHANNEL flagged a label
# --------------------------------------------------------------------------------------------
# paper_sweep record field -> channel name. The value of each field is a list of findings; a
# finding names either one `label` or a group of `labels`.
_CHANNEL_FIELDS = {
    "formula_mismatches": "prose_formula",
    "table_formula_mismatches": "table_formula",
    "mw_mismatches": "tabulated_mass",
    "stereo_findings": "stereo",
    "multi_structure_labels": "multi_structure_label",
    "duplicate_structures": "duplicate_structure",
}

# Channels that read a PRINTED EMPIRICAL FORMULA. These are the ones three auditors independently
# showed to be unreliable in the source papers.
FORMULA_DERIVED_CHANNELS = frozenset({
    "prose_formula", "prose_formula_shared_shape", "table_formula",
})
MASS_DERIVED_CHANNELS = frozenset({"tabulated_mass"})
NAME_DERIVED_CHANNELS: frozenset = frozenset()          # the sweep has no IUPAC-name channel
STRUCTURE_DERIVED_CHANNELS = frozenset({
    "duplicate_structure", "multi_structure_label", "stereo",
})


def channel_map(paper_record: dict) -> Dict[str, set]:
    """label -> set of evidence channels that flagged it, for one paper_sweep record."""
    out: Dict[str, set] = collections.defaultdict(set)
    for field, channel in _CHANNEL_FIELDS.items():
        for finding in (paper_record.get(field) or []):
            labels = finding.get("labels") if "labels" in finding else [finding.get("label")]
            for lab in (labels or []):
                if lab is not None:
                    out[str(lab)].add(channel)
    # a shared disagreement shape is the prose formula channel promoted to paper-shaped evidence
    for shape in (paper_record.get("shared_shapes") or []):
        for lab in (shape.get("labels") or []):
            out[str(lab)].add("prose_formula_shared_shape")
    return dict(out)


def channels_for_pair(paper_record: dict, parent_label, product_label,
                      cmap: Optional[Dict[str, set]] = None) -> set:
    """Every channel that flagged either endpoint of a pair."""
    cmap = channel_map(paper_record) if cmap is None else cmap
    flagged = set(paper_record.get("flagged_labels") or [])
    chans: set = set()
    for lab in (str(parent_label), str(product_label)):
        if lab in flagged:
            chans |= cmap.get(lab, set())
    return chans


def classify_channels(channels: Iterable[str]) -> str:
    """One word for where a pair's identity flag came from."""
    chans = set(channels)
    if not chans:
        return "unattributed"
    formula = bool(chans & FORMULA_DERIVED_CHANNELS)
    mass = bool(chans & MASS_DERIVED_CHANNELS)
    name = bool(chans & NAME_DERIVED_CHANNELS)
    struct = bool(chans & STRUCTURE_DERIVED_CHANNELS)
    if formula and not (mass or name or struct):
        return "formula_derived"
    if mass and not (formula or name or struct):
        return "mass_derived"
    if name and not (formula or mass or struct):
        return "name_derived"
    if struct and not (formula or mass or name):
        return "structure_derived"
    return "mixed"


# --------------------------------------------------------------------------------------------
# A-28a -- values_before must come from the parent_label's own table row
# --------------------------------------------------------------------------------------------

def _nrm(s) -> str:
    return re.sub(r"\s+", "", str(s if s is not None else "")).strip().lower()


def _numeric_tokens(s) -> List[str]:
    return re.findall(r"\d+(?:\.\d+)?", str(s if s is not None else ""))


def _table_number(ref) -> Optional[str]:
    m = re.search(r"(\d+)", str(ref if ref is not None else ""))
    return m.group(1) if m else None


def packet_table_renderings(task: dict) -> Dict[str, List[List[List[str]]]]:
    """table number -> list of row-grids, one grid per rendering of that table.

    Both renderings are read. The repaired objects dropped every activity column in some packets
    (doc_17246's own extraction note says so) and `tables_original` is the only place those
    columns survive, so a check that read one rendering only would be blind on exactly the paper
    the auditors caught. Grids are kept SEPARATE, never concatenated: the check compares cells by
    column index and indices only align inside one rendering.
    """
    out: Dict[str, List[List[List[str]]]] = collections.defaultdict(list)
    for field in ("tables", "tables_original"):
        for tbl in (task.get(field) or []):
            num = _table_number(tbl.get("table") if tbl.get("table") is not None
                               else tbl.get("table_number"))
            rows = tbl.get("rows") or []
            if num and rows:
                out[num].append([[str(c) for c in row] for row in rows])
    return dict(out)


def _row_for_label(rows: List[List[str]], label) -> Tuple[Optional[List[str]], Optional[int]]:
    """The row whose first non-empty cell IS the label, and that cell's index."""
    for row in rows:
        filled = [i for i, c in enumerate(row) if str(c).strip() != ""]
        if filled and _nrm(row[filled[0]]) == _nrm(label):
            return row, filled[0]
    return None, None


def check_values_before_provenance(parent_label, product_label, table_ref,
                                   values_before, values_after,
                                   renderings: Dict[str, List[List[List[str]]]]) -> dict:
    """A-28a for ONE outcome of one pair.

    Returns {"verdict": confirmed | mismatch | unverifiable, ...}. `mismatch` means the parent
    label's own row, at the column where the product's value sits exactly, carries a determinate
    value that is not `values_before`.
    """
    num = _table_number(table_ref)
    vb, va = str(values_before or "").strip(), str(values_after or "").strip()
    if not num or num not in renderings:
        return {"verdict": "unverifiable", "why": "named table not in the packet"}
    if not vb or not va:
        return {"verdict": "unverifiable", "why": "no before/after value to place"}

    evidence = None
    for rows in renderings[num]:
        prow, pidx = _row_for_label(rows, parent_label)
        crow, cidx = _row_for_label(rows, product_label)
        if prow is None or crow is None:
            continue
        # The calibrator: the column in which the PRODUCT's value sits EXACTLY in its own row.
        # Exact only -- a token-subset match picks up R-group cells ('NH2' contains '2').
        columns = [j for j, c in enumerate(crow)
                   if j != cidx and str(c).strip() and _nrm(c) == _nrm(va)]
        for j in columns:
            if j >= len(prow):
                continue
            cell = prow[j]
            if not re.search(r"\d", cell):
                continue            # footnote marker / NA / empty -> says nothing
            vb_toks, cell_toks = _numeric_tokens(vb), _numeric_tokens(cell)
            same_lead = bool(vb_toks) and bool(cell_toks) and vb_toks[0] == cell_toks[0]
            if set(vb_toks) <= set(cell_toks) or same_lead:
                # tolerant on purpose: the table splitter truncates '35.7 [41.1; 30.3]' and
                # renders '37 +- 3' as '37 3'
                return {"verdict": "confirmed", "column_index": j, "parent_cell": cell}
            evidence = evidence or {"verdict": "mismatch", "column_index": j,
                                    "parent_cell": cell}
    return evidence or {"verdict": "unverifiable",
                        "why": "no column where the product's value sits exactly in its own row"}


def values_before_provenance_scan(df, tasks_dir: str, docs: Optional[set] = None) -> dict:
    """A-28a over a whole exported pairs frame."""
    stats = collections.Counter()
    findings: List[dict] = []
    cache: Dict[str, dict] = {}

    def renderings_of(doc: str):
        if doc not in cache:
            path = os.path.join(tasks_dir, "doc_%s.json" % str(doc).replace("doc_", ""))
            task = json.load(open(path)) if os.path.exists(path) else {}
            cache[doc] = packet_table_renderings(task)
        return cache[doc]

    for _, row in df.iterrows():
        doc = str(row.get("paper_id"))
        if docs is not None and doc not in docs:
            continue
        parent, product = str(row.get("parent_label")), str(row.get("product_label"))
        sources = str(row.get("outcome_source") or "").split("||")
        tables = str(row.get("outcome_table_id") or "").split("||")
        befores = str(row.get("values_before") or "").split("||")
        afters = str(row.get("values_after") or "").split("||")
        rend = renderings_of(doc)
        for i, before in enumerate(befores):
            pick = lambda seq: (seq[i] if i < len(seq) else seq[-1]).strip()  # noqa: E731
            source, table = pick(sources), pick(tables)
            after, before = pick(afters), before.strip()
            if source != "table" or not before or before.lower() in ("nan", "none"):
                stats["skipped__not_a_table_outcome"] += 1
                continue
            res = check_values_before_provenance(parent, product, table, before, after, rend)
            if res["verdict"] == "confirmed":
                stats["confirmed__value_in_parent_label_own_row"] += 1
            elif res["verdict"] == "unverifiable":
                stats["unverifiable"] += 1
            else:
                stats["MISMATCH__value_not_in_parent_label_own_row"] += 1
                findings.append({
                    "pair_uid": row.get("pair_uid"), "paper": doc,
                    "parent_label": parent, "product_label": product,
                    "outcome_index": i, "table": table,
                    "values_before": before, "values_after": after,
                    "parent_cell_in_that_column": res.get("parent_cell"),
                    "column_index": res.get("column_index"),
                    "reading": ("`values_before` is not in the parent label's own row at the "
                                "column where the product's value sits exactly in its own row"),
                })
    return {
        "check": "A-28a__values_before_must_come_from_the_parent_label_own_table_row",
        "counts": dict(stats),
        "n_findings": len(findings),
        "papers_with_a_finding": sorted({f["paper"] for f in findings}),
        "pair_uids": sorted({str(f["pair_uid"]) for f in findings}),
        "findings": findings,
        "action": "review_queue -- never an automatic exclusion",
    }


# --------------------------------------------------------------------------------------------
# A-28b -- conjugate product formula arithmetic
# --------------------------------------------------------------------------------------------

_CONJUGATE_LABEL = re.compile(r"(.*?[A-Za-z])(\d+)")


def conjugate_formula_scan(key: dict, formula_of) -> dict:
    """A-28b over a whole answer key.

    `formula_of(smiles) -> collections.Counter | None` is injected so this module needs no RDKit
    of its own and the caller's canonicalisation is the one that is used.

    A key label `L2` whose stem `L` is also a key label is a CONJUGATE under the convention the
    papers state ("the metal complexes are labelled by prefixing the ligand's own label with the
    metal, as Zn-5M2 for the Zn(II) complex of the bis-amide 5M2"). The element delta
    formula(L2) - formula(L) is the arm that was added, so it must be identical across every
    series that shares that arm. A cohort member whose delta differs is reported with the exact
    arithmetic difference.

    Multi-fragment entries (salts, metal complexes) and entries with no SMILES are EXCLUDED:
    a counterion or a written-out dianion shifts the delta by whole formula units and would make
    every metal complex a false positive.
    """
    findings: List[dict] = []
    examined = 0
    for doc, labels in (key or {}).items():
        if doc == "meta" or not isinstance(labels, dict):
            continue
        formulas: Dict[str, collections.Counter] = {}
        for lab, entries in labels.items():
            if not isinstance(entries, list) or not entries:
                continue
            smiles = (entries[0] or {}).get("smiles")
            if not smiles or "." in str(smiles):
                continue                       # no structure, or a salt/complex
            counts = formula_of(smiles)
            if counts:
                formulas[str(lab)] = counts

        deltas: Dict[str, Tuple[dict, str, str]] = {}
        for lab in formulas:
            m = _CONJUGATE_LABEL.fullmatch(lab)
            if not m:
                continue
            stem, suffix = m.group(1), m.group(2)
            if stem not in formulas:
                continue
            delta = collections.Counter(formulas[lab])
            delta.subtract(formulas[stem])
            deltas[lab] = ({el: n for el, n in delta.items() if n}, stem, suffix)
        examined += len(deltas)

        cohorts: Dict[Tuple[str, str], Dict[str, str]] = collections.defaultdict(dict)
        for lab, (delta, stem, suffix) in deltas.items():
            cohorts[(stem[-1], suffix)][lab] = json.dumps(delta, sort_keys=True)
        for cohort_key, members in cohorts.items():
            if len(members) < 3:
                continue                      # one agreeing sibling is not a convention
            counted = collections.Counter(members.values())
            modal, n_modal = counted.most_common(1)[0]
            if n_modal < 2:
                continue
            for lab, observed in members.items():
                if observed == modal:
                    continue
                expected, got = json.loads(modal), json.loads(observed)
                diff = collections.Counter(got)
                diff.subtract(expected)
                findings.append({
                    "doc": doc, "label": lab, "stem": deltas[lab][1],
                    "cohort": sorted(members), "n_siblings_agreeing": n_modal,
                    "expected_delta": expected, "observed_delta": got,
                    "arithmetic_difference": {e: n for e, n in diff.items() if n},
                    "reading": ("the conjugate's element delta from its own stem breaks the "
                                "arithmetic its series cohort agrees on"),
                })
    return {
        "check": "A-28b__conjugate_product_formula_recomputed_from_the_stated_naming_convention",
        "n_conjugate_pairs_examined": examined,
        "n_findings": len(findings),
        "papers_with_a_finding": sorted({f["doc"] for f in findings}),
        "findings": findings,
        "action": "review_queue -- never an automatic exclusion",
    }


# --------------------------------------------------------------------------------------------
# weighted measurement -- every rate RAW and POPULATION-WEIGHTED, with counts
# --------------------------------------------------------------------------------------------

def _f(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def weighted_rates(audit_rows: List[dict], removing_of) -> dict:
    """Precision, recall and identity accuracy, raw and population-weighted.

    `removing_of(row) -> bool` says whether the POLICY UNDER TEST removes that audited pair.
    Weights are the audit design weights: the strata are defined by the detector's own
    predictions and predicted-faulty was oversampled 8.2x, so an unweighted rate is an artefact
    of the sampling design, not a property of the corpus.
    """
    raw = collections.Counter()
    wgt = collections.Counter()
    W = 0.0
    for r in audit_rows:
        w = _f(r.get("design_weight"))
        W += w
        removed = bool(removing_of(r))
        fault = str(r.get("adjudicated_identity_fault", "")).strip().lower() == "yes"
        cell = ("TP" if (removed and fault) else "FP" if removed else
                "FN" if fault else "TN")
        raw[cell] += 1
        wgt[cell] += w
        raw["n"] += 1
        wgt["n"] += w

    def rates(c):
        tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
        return {
            "TP": round(tp, 2), "FP": round(fp, 2), "FN": round(fn, 2), "TN": round(tn, 2),
            "precision": (round(tp / (tp + fp), 4) if (tp + fp) else None),
            "recall": (round(tp / (tp + fn), 4) if (tp + fn) else None),
            "n_removed": round(tp + fp, 2),
            "n_faults": round(tp + fn, 2),
            # identity accuracy = share of the RETAINED pool that carries no identity fault
            "identity_accuracy_before_quarantine":
                (round((tn + fp) / (tp + fp + fn + tn), 4) if (tp + fp + fn + tn) else None),
            "identity_accuracy_after_quarantine":
                (round(tn / (tn + fn), 4) if (tn + fn) else None),
        }
    return {
        "raw": {**rates(raw), "n_audited_pairs": raw["n"]},
        "population_weighted": {**rates(wgt), "population_total": round(W, 1)},
        "weighting_note": (
            "RAW recall is an ARTEFACT and must never be quoted: the strata are defined by the "
            "detector's own predictions and predicted-faulty was oversampled 8.2x, so every true "
            "positive sits in a stratum of design weight 1.70-1.98 while every false negative "
            "sits in one of weight 22.10-25.80."
        ),
    }


# --------------------------------------------------------------------------------------------
# measurement CLI -- the yield impact of the policy change, and the hypothesis test
# --------------------------------------------------------------------------------------------

def _load_decisions(path: str) -> Dict[str, dict]:
    """pair_uid -> decision, from either a correction-layer report or a frozen prediction file."""
    blob = json.load(open(path))
    recs = (blob.get("quarantine") or {}).get("decisions")
    if recs is None:
        recs = blob.get("predictions")
    if recs is None:
        raise SystemExit("%s holds neither quarantine.decisions nor predictions" % path)
    return {str(r["pair_uid"]): r for r in recs}


def _removing(dec: Optional[dict]) -> bool:
    return bool(dec) and dec.get("scope") in REMOVING_SCOPES


def measure_policy_impact(audit_csv: str, legacy_path: str, review_path: str,
                          sweep_path: Optional[str] = None) -> dict:
    import csv as _csv

    rows = list(_csv.DictReader(open(audit_csv)))
    legacy = _load_decisions(legacy_path)
    review = _load_decisions(review_path)

    # ---- exact corpus counts. These are NOT estimates: every pair in the cohort has a decision.
    n_considered = json.load(open(review_path)).get("quarantine", {}).get("n_pairs_considered")
    leg_removing = {u for u, d in legacy.items() if _removing(d)}
    rev_removing = {u for u, d in review.items() if _removing(d)}
    returned = sorted(leg_removing - rev_removing)
    newly_removed = sorted(rev_removing - leg_removing)
    rev_scopes = collections.Counter(d["scope"] for d in review.values())
    leg_scopes = collections.Counter(d["scope"] for d in legacy.values())

    # ---- the audit join. EVERY audited row is scored, including the 115 that carry no
    # quarantine record at all: a pair with no record is simply not removed, and those rows are
    # the true negatives and -- decisively -- the FALSE NEGATIVES. Scoring only the rows that
    # have a record drops the recall denominator and inflates recall from 0.117 to 0.214 raw and
    # from 0.491 to 0.929 weighted. The audit's own published numbers (13 TP / 67 FP / 5 FN)
    # are over all 200 rows.
    n_with_record = sum(1 for r in rows if r["pair_uid"] in legacy or r["pair_uid"] in review)
    unmatched = [r["pair_uid"] for r in rows
                 if str(r.get("quarantine_scope") or "").strip()
                 and r["pair_uid"] not in legacy]

    out = {
        "policy_version": POLICY_VERSION,
        "inputs": {"audit": audit_csv, "legacy": legacy_path, "review_first": review_path},
        "exact_corpus_counts": {
            "n_pairs_considered": n_considered,
            "n_records_legacy": len(legacy),
            "n_records_review_first": len(review),
            "n_removing_legacy": len(leg_removing),
            "n_removing_review_first": len(rev_removing),
            "n_pairs_returned_to_the_usable_pool": len(returned),
            "n_pairs_newly_removed": len(newly_removed),
            "pairs_newly_removed": newly_removed,
            "scope_counts_legacy": dict(leg_scopes),
            "scope_counts_review_first": dict(rev_scopes),
            "note": ("These are exact counts over the whole cohort, not survey estimates: "
                     "every pair carries a decision. Only the FAULT rates below are estimated "
                     "from the 200-pair audit, and those are design-weighted."),
        },
        "audit_join": {
            "n_audit_rows": len(rows), "n_rows_carrying_a_quarantine_record": n_with_record,
            "scored": "all 200 audit rows; a row with no record counts as not removed",
            "audit_rows_with_a_scope_but_no_decision": unmatched,
        },
        # what, exactly, comes back -- the yield question, answered with its fault composition
        "returned_pairs": {
            "n_exact": len(returned),
            "pair_uids": returned,
            "by_paper": dict(collections.Counter(
                (review.get(u) or legacy.get(u) or {}).get("paper") for u in returned)),
            "composition": weighted_rates(rows, lambda r: r["pair_uid"] in set(returned)),
            "reading": ("`composition` scores the RETURNED set as if it were the removal set, so "
                        "its TP column is the faulty pairs coming back and its FP column the "
                        "sound ones."),
        },
        "weighting_self_check": {
            "claim": ("the design weights are self-consistent: the weighted count of pairs the "
                      "legacy policy removes must reproduce the EXACT removal count"),
            "exact_removals": len(leg_removing),
        },
        "measured_legacy": weighted_rates(rows, lambda r: _removing(legacy.get(r["pair_uid"]))),
        "measured_review_first": weighted_rates(rows,
                                                lambda r: _removing(review.get(r["pair_uid"]))),
    }

    # ---- the hypothesis test: which evidence channel flagged the false positives?
    if sweep_path:
        papers = (json.load(open(sweep_path)).get("paper_sweep") or {}).get("papers") or {}
        cmaps = {d: channel_map(p) for d, p in papers.items()}
        buckets: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        detail = []
        for r in rows:
            dec = legacy.get(r["pair_uid"])
            if not _removing(dec):
                continue
            doc = dec.get("paper") or r["paper_id"]
            prec = papers.get(doc)
            if not prec:
                continue
            chans = channels_for_pair(prec, dec.get("parent_label"), dec.get("product_label"),
                                      cmaps.get(doc))
            if not chans:
                continue            # a null-edit-only removal carries no sweep channel
            both_verified = (r.get("identity_parent") == "verified"
                             and r.get("identity_product") == "verified")
            klass = classify_channels(chans)
            key = "both_endpoints_verified" if both_verified else "an_endpoint_not_verified"
            buckets[key][klass] += 1
            buckets["all_sweep_flagged_removals"][klass] += 1
            detail.append({"pair_uid": r["pair_uid"], "paper": doc,
                           "channels": sorted(chans), "class": klass,
                           "both_endpoints_verified": both_verified,
                           "adjudicated_identity_fault": r.get("adjudicated_identity_fault")})
        out["evidence_provenance_of_the_false_positives"] = {
            "question": ("Were the flagged-but-verified pairs flagged on a FORMULA-derived key "
                         "label, or on a name- or mass-derived one? Three auditors independently "
                         "found printed formula lines unreliable while IUPAC names and masses "
                         "checked out, so if the false positives are formula-derived they are an "
                         "answer-key quality problem rather than detector logic."),
            "counts": {k: dict(v) for k, v in buckets.items()},
            "detail": detail,
        }
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="v9.3.1 identity policy impact measurement")
    ap.add_argument("--audit", default="data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv")
    ap.add_argument("--legacy", default="data/v9_3_run/QUARANTINE_PREDICTIONS.run.frozen.json")
    ap.add_argument("--review-first",
                    default="data/v9_3_1/identity/correction_layer_run_REVIEW_FIRST.json")
    ap.add_argument("--sweep", default="data/v9_3_run/correction_layer_run.json")
    ap.add_argument("--out", default="data/v9_3_1/identity/POLICY_IMPACT.json")
    ap.add_argument("--queue-out", default="data/v9_3_1/identity/REVIEW_QUEUE.csv",
                    help="the operational deliverable: one row per pair a human must look at, "
                         "worst-evidence-first. Empty string to skip.")
    a = ap.parse_args(argv)

    rep = measure_policy_impact(a.audit, a.legacy, a.review_first, a.sweep)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)

    L = rep["measured_legacy"]["population_weighted"]
    rep["weighting_self_check"]["weighted_removals"] = round(L["TP"] + L["FP"], 2)
    rep["weighting_self_check"]["agrees"] = (
        abs((L["TP"] + L["FP"]) - rep["weighting_self_check"]["exact_removals"]) < 0.5)

    # ---- the operational deliverable. A review queue nobody can work is a backlog, so it ships
    # as a flat table ordered worst-evidence-first, with the paper clustering visible: 18 of the
    # 19 flagged-but-fine fresh-cohort records belong to ONE paper, and a reviewer who clears
    # doc_16342 clears 25 rows at once.
    if a.queue_out:
        review = _load_decisions(a.review_first)
        queue = [d for d in review.values() if d.get("scope") == SCOPE_REVIEW_QUEUE]
        per_paper = collections.Counter(d.get("paper") for d in queue)
        rank = {"sweep_flagged_identity__tier_strong": 0,
                "conjugate_formula_breaks_series_arithmetic": 1,
                "outcome_values_not_from_parent_label_row": 2,
                "sweep_flagged_identity__tier_review": 3,
                "null_edit__counterion_or_salt_difference_only": 4}
        queue.sort(key=lambda d: (min((rank.get(r, 9) for r in d["reasons"]), default=9),
                                  -per_paper[d.get("paper")], str(d["pair_uid"])))
        os.makedirs(os.path.dirname(a.queue_out), exist_ok=True)
        import csv as _w
        with open(a.queue_out, "w", newline="") as fh:
            wr = _w.writer(fh)
            wr.writerow(["pair_uid", "paper", "n_review_rows_in_this_paper", "parent_label",
                         "product_label", "reasons", "evidence_is_demonstrated"])
            for d in queue:
                wr.writerow([d["pair_uid"], d.get("paper"), per_paper[d.get("paper")],
                             d.get("parent_label"), d.get("product_label"),
                             ";".join(d["reasons"]), "no"])
        rep["review_queue"] = {
            "path": a.queue_out, "n_rows": len(queue),
            "papers": len(per_paper),
            "rows_per_paper": dict(per_paper.most_common()),
            "ownership": ("THIS QUEUE NEEDS AN OWNER AND A DISPOSITION RULE. The policy converts "
                          "a silent removal of ~111 sound pairs into a visible queue; if nobody "
                          "works it, it is a backlog, not a finding."),
        }
        json.dump(rep, open(a.out, "w"), indent=1)

    ec = rep["exact_corpus_counts"]
    print("=== v9.3.1 identity policy impact (%s) ===" % POLICY_VERSION)
    print("pairs considered            : %s" % ec["n_pairs_considered"])
    print("removing  legacy -> review  : %d -> %d" % (ec["n_removing_legacy"],
                                                      ec["n_removing_review_first"]))
    print("returned to the usable pool : %d" % ec["n_pairs_returned_to_the_usable_pool"])
    print("newly removed               : %d %s" % (ec["n_pairs_newly_removed"],
                                                   ec["pairs_newly_removed"]))
    print("scopes legacy               : %s" % ec["scope_counts_legacy"])
    print("scopes review_first         : %s" % ec["scope_counts_review_first"])
    for name in ("measured_legacy", "measured_review_first"):
        print("\n-- %s --" % name)
        for view in ("raw", "population_weighted"):
            v = rep[name][view]
            print("   %-20s TP=%-7s FP=%-7s FN=%-7s TN=%-8s precision=%-8s recall=%-8s "
                  "identity_acc %s -> %s"
                  % (view, v["TP"], v["FP"], v["FN"], v["TN"], v["precision"], v["recall"],
                     v["identity_accuracy_before_quarantine"],
                     v["identity_accuracy_after_quarantine"]))
    rp = rep["returned_pairs"]["composition"]["population_weighted"]
    print("\n-- the %d pairs that return to the usable pool --" % rep["returned_pairs"]["n_exact"])
    print("   population-weighted: %.1f pairs, %.1f carry a fault (%.1f%%), %.1f are sound"
          % (rp["n_removed"], rp["TP"], 100 * rp["TP"] / max(rp["n_removed"], 1e-9), rp["FP"]))
    ws = rep["weighting_self_check"]
    print("   weighting self-check: weighted removals %.2f vs exact %d -> agrees=%s"
          % (ws["weighted_removals"], ws["exact_removals"], ws["agrees"]))

    ep = rep.get("evidence_provenance_of_the_false_positives")
    if ep:
        print("\n-- evidence provenance of the sweep-flagged removals --")
        for k, v in ep["counts"].items():
            print("   %-28s %s" % (k, dict(v)))
    print("\nwritten: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
