"""Tests for the authoritative-reference adapter.

The first test is a regression guard for a bug found on 2026-12-23: the corpus stores its
boolean flags as the STRINGS '0' and '1'. ``pandas.Series.astype(bool)`` makes '0' truthy, so a
naive eligibility filter kept every row, and its negation dropped every row. The observable
symptom was ``pairs_structural = 0`` alongside ``pairs_design_reasoning = 83,598`` (every primary
pair) -- two wrong denominators from one coercion mistake.
"""
import os
import sys

import pandas as pd
import pytest

#: When the full frozen reference is absent (as in the review package), fall back to the
#: bundled 25-paper sample so the adapter's mechanics are still exercised. Exact-count
#: regressions remain skipped: they assert against the full corpus and a sample cannot
#: reproduce them without being the corpus.
#: Searched at both plausible locations. In the review package the sample sits at the archive
#: ROOT, two levels up from this file, not beside tests/. Resolving only one of the two made the
#: bundled sample invisible in a clean unpack, so three adapter tests skipped as "sample not
#: present" while the sample was sitting right there.
def _find_sample_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for up in (os.path.join(here, ".."), os.path.join(here, "..", "..")):
        cand = os.path.abspath(os.path.join(up, "sample_reference"))
        if os.path.exists(os.path.join(cand, "tables", "pairs.parquet")):
            return cand
    return os.path.abspath(os.path.join(here, "..", "sample_reference"))


SAMPLE_ROOT = _find_sample_root()


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.covalentformer_eval.adapters.v93_reference import (  # noqa: E402
    DEFAULT_ROOT,
    HIDDEN_FIELDS,
    ReferenceIntegrityError,
    V93Reference,
    as_bool,
)

HAVE_REFERENCE = os.path.exists(os.path.join(DEFAULT_ROOT, "tables", "pairs.parquet"))
HAVE_SAMPLE = os.path.exists(os.path.join(SAMPLE_ROOT, "tables", "pairs.parquet"))

#: The adapter root to test against: the full frozen reference when present, otherwise the
#: bundled 25-paper sample.
TEST_ROOT = DEFAULT_ROOT if HAVE_REFERENCE else SAMPLE_ROOT


def ref_under_test():
    """The adapter pointed at whichever reference is available.

    ``verify_rows`` is the integrity guard that asserts each table's exact row count against the
    frozen corpus. It is correctly ON for the real reference and correctly OFF for the sample,
    which is not the corpus and must not pretend to be.
    """
    return V93Reference(root=TEST_ROOT, verify_rows=HAVE_REFERENCE)

#: Mechanics (eligibility filtering, primary selection, dedup, joins) run on either.
needs_ref = pytest.mark.skipif(
    not (HAVE_REFERENCE or HAVE_SAMPLE),
    reason="neither the authoritative reference nor the bundled sample is present")

#: Exact-count regressions assert against the FULL corpus. A sample cannot reproduce them
#: without being the corpus, so they skip rather than being weakened to fit a sample --
#: a regression test that passes on any input is not a regression test.
needs_full_ref = pytest.mark.skipif(
    not HAVE_REFERENCE,
    reason="exact-count regression requires the full frozen reference, not the sample")


def test_string_zero_is_false_regression():
    """'0' must be False. astype(bool) would make it True."""
    s = pd.Series(["0", "1", "0", "1"], name="use_structural")
    assert list(as_bool(s)) == [False, True, False, True]
    # the naive version this guards against
    assert list(s.astype(bool)) == [True, True, True, True]


def test_as_bool_handles_real_bools_and_numbers():
    assert list(as_bool(pd.Series([True, False]))) == [True, False]
    assert list(as_bool(pd.Series([1, 0, 1]))) == [True, False, True]
    assert list(as_bool(pd.Series([1.0, 0.0]))) == [True, False]


def test_as_bool_tolerates_blank_and_missing():
    assert list(as_bool(pd.Series(["", "none", "nan", "1"]))) == [False, False, False, True]


def test_as_bool_rejects_unknown_literal():
    """An unrecognised literal must fail loudly, not be guessed."""
    with pytest.raises(ReferenceIntegrityError):
        as_bool(pd.Series(["1", "maybe"], name="use_structural"))


def test_hidden_field_guard_blocks_measured_values():
    with pytest.raises(ReferenceIntegrityError) as e:
        V93Reference.assert_no_hidden_fields(
            ["parent_smiles", "objective", "value_after", "change_quote"]
        )
    msg = str(e.value)
    assert "value_after" in msg and "change_quote" in msg


def test_hidden_field_guard_allows_model_visible_set():
    # spec §1: parent SMILES and the task text may enter the generator; nothing else here does
    V93Reference.assert_no_hidden_fields(["parent_smiles", "objective", "hypothesis_text"])


def test_hidden_fields_cover_the_spec_categories():
    for f in ("value_before", "value_after", "endpoint", "units", "observed_direction",
              "change_quote", "objective_quote", "doi", "title", "table_id"):
        assert f in HIDDEN_FIELDS


@needs_full_ref
def test_row_counts_match_the_authoritative_manifest():
    r = V93Reference()
    assert len(r.pairs) == 91073
    assert len(r.outcomes) == 219814
    assert len(r.episodes) == 17314
    assert len(r.hypotheses) == 5451
    assert len(r.papers) == 2991


@needs_full_ref
def test_wrong_row_count_is_refused():
    """A reference that is not the authoritative one must not be scored against."""
    r = V93Reference()
    r.verify_rows = True
    import src.covalentformer_eval.adapters.v93_reference as mod
    original = dict(mod.EXPECTED_ROWS)
    mod.EXPECTED_ROWS["papers"] = original["papers"] + 1
    try:
        with pytest.raises(ReferenceIntegrityError):
            V93Reference()._table("papers")
    finally:
        mod.EXPECTED_ROWS.clear()
        mod.EXPECTED_ROWS.update(original)


@needs_ref
def test_one_primary_reading_per_paper():
    """Duplicate readings are never additional examples (spec §2)."""
    r = ref_under_test()
    prim = r.readings[r.readings["reading_uid"].isin(r.primary_reading_uids)]
    assert prim["paper_id"].duplicated().sum() == 0
    assert len(prim) == len(r.primary_reading_uids)


@needs_full_ref
def test_eligibility_filters_actually_filter():
    """Each use-flag must select a strict subset of the primary pairs."""
    r = V93Reference()
    n_primary = len(r.primary_only(r.pairs))
    for use in ("structural", "quantitative", "design_reasoning"):
        n = len(r.eligible_pairs(use))
        assert 0 < n < n_primary, f"{use} returned {n} of {n_primary}"


@needs_ref
def test_structural_pairs_are_resolved_and_non_null():
    r = ref_under_test()
    df = r.eligible_pairs("structural")
    assert as_bool(df["structures_resolved"]).all()
    assert not as_bool(df["null_edit"]).any()


@needs_full_ref
def test_pool_no_longer_silently_drops_dup_in_batch():
    """CORRECTED 2026-12-23. The old assertion -- that eligible_pairs keeps only
    duplicate_status == 'first' -- encoded a real defect: it discarded 3,717 structural rows,
    and 1,591 of those identities appear nowhere among the 'first' rows. The corpus's own
    eligibility is now returned unmodified and dedup is opt-in and identity-based."""
    r = V93Reference()
    df = r.eligible_pairs("structural")
    assert (df["duplicate_status"].astype(str).str.lower() != "first").any(), \
        "dup_in_batch rows must no longer be silently dropped"


# ---- exact reference-count regression (mandated 2026-12-23) -------------------
#
# These pin the authoritative v9.3-GPT-3K denominators, independently recomputed by a second
# analyst. Any drift here means the adapter, not the data, has changed.

EXACT_ELIGIBILITY = {
    "structural":       (79_502, 2_748),
    "quantitative":     (61_900, 2_436),
    "design_reasoning": (19_307, 1_624),
}


@needs_full_ref
@pytest.mark.parametrize("use,expected", list(EXACT_ELIGIBILITY.items()))
def test_eligibility_counts_are_exact(use, expected):
    n_rows, n_papers = expected
    ref = V93Reference()
    df = ref.eligible_pairs(use)
    assert len(df) == n_rows, f"{use}: expected {n_rows} pair rows, got {len(df)}"
    assert df.paper_id.nunique() == n_papers


@needs_full_ref
def test_primary_passing_readings_is_exactly_2898():
    assert len(V93Reference().primary_reading_uids) == 2_898


@needs_full_ref
def test_primary_pair_rows_is_exactly_83598():
    ref = V93Reference()
    assert len(ref.primary_only(ref.pairs)) == 83_598


@needs_ref
def test_eligible_pairs_does_not_apply_hidden_extra_filters():
    """The source use_* flags are returned unmodified.

    structures_resolved / null_edit were previously re-applied here and removed exactly 0 rows;
    a duplicate_status filter removed 3,717 structural rows, 1,591 of which were unique pair
    identities. Neither narrowing may come back silently.
    """
    from src.covalentformer_eval.adapters.v93_reference import as_bool
    ref = ref_under_test()
    df = ref.primary_only(ref.pairs)
    assert len(df[as_bool(df["use_structural"])]) == len(ref.eligible_pairs("structural"))


@needs_full_ref
def test_dedupe_identity_is_opt_in_and_keeps_unique_dup_rows():
    """dup_in_batch is NOT a clean duplicate flag: 1,591 of its identities are unique."""
    ref = V93Reference()
    base = ref.eligible_pairs("structural")
    dd = ref.eligible_pairs("structural", dedupe_identity=True)
    assert len(dd) < len(base), "dedup must remove the true repeats"
    # a blanket duplicate_status filter would have left 75,785; identity dedup keeps more
    assert len(dd) > 75_785, (
        "identity dedup must keep the unique dup_in_batch identities that the old "
        "duplicate_status filter wrongly discarded"
    )


@needs_ref
def test_dedupe_identity_leaves_no_repeated_identity():
    dd = ref_under_test().eligible_pairs("structural", dedupe_identity=True)
    assert not dd.duplicated(subset=["paper_id", "parent_smiles", "product_smiles"]).any()
