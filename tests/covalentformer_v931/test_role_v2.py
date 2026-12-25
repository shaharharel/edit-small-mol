"""Tests for the recovered role_v2 attribution rule.

The headline test is test_reproduces_the_original_manifest_exactly: it is the only evidence that
this rule is the ORIGINAL rule and not a plausible-looking reimplementation.
"""
import os
import sys

import pytest

# Importable from the repository AND from the standalone review package, where the attribution
# modules sit in attribution/ rather than under experiments/. A test that only resolves against
# repository paths cannot verify the shipped archive, which is the whole point of shipping it.
_HERE = os.path.dirname(__file__)
for _cand in (os.path.join(_HERE, "..", ".."),
              os.path.join(_HERE, "..", "..", "attribution")):
    _abs = os.path.abspath(_cand)
    if os.path.isdir(_abs):
        sys.path.insert(0, _abs)

try:
    from experiments.covalentformer.v9_3_1.role_v2 import (  # noqa: E402
        CONFIDENT_TIERS,
        DEFERRED_TIERS,
        PRECEDENCE,
        assert_reproduces_manifest,
        classify_frame,
        is_confident,
        role_v2,
    )
except ModuleNotFoundError:
    from role_v2 import (  # noqa: E402
        CONFIDENT_TIERS,
        DEFERRED_TIERS,
        PRECEDENCE,
        assert_reproduces_manifest,
        classify_frame,
        is_confident,
        role_v2,
)

MANIFEST = "/private/tmp/claude-501/s/859600023788/scratchpad/v93verify/item1_manifest_v2.csv"


@pytest.mark.skipif(not os.path.exists(MANIFEST), reason="recovered manifest not extracted")
def test_reproduces_the_original_manifest_exactly():
    """5,000/5,000 or the rule is not the rule."""
    assert assert_reproduces_manifest(MANIFEST) == 5_000


def test_counter_screen_is_low_precedence_not_high():
    """The bug that cost a wrong first derivation.

    A target named in the design reasoning stays a design target even when it ALSO appears in a
    counter-screen panel. Testing counter_screen first mislabels 11 of the 5,000 manifest rows,
    9 as the highest-confidence tier. Evidence of intent outranks evidence of measurement.
    """
    assert role_v2(in_reasoning=True, in_endpoint=True, is_counter_screen=True,
                   syn_matched=True, n_alt_targets=2) == "primary_design_target"
    assert role_v2(in_reasoning=True, in_endpoint=False, is_counter_screen=True,
                   syn_matched=False, n_alt_targets=2) == "reasoning_matched"
    assert role_v2(in_reasoning=False, in_endpoint=True, is_counter_screen=True,
                   syn_matched=False, n_alt_targets=2) == "endpoint_matched"
    # with no reasoning or endpoint evidence, counter_screen DOES win
    assert role_v2(in_reasoning=False, in_endpoint=False, is_counter_screen=True,
                   syn_matched=True, n_alt_targets=1) == "counter_screen"


def test_each_tier_is_reachable():
    cases = {
        "primary_design_target":          (True, True, False, False, 1),
        "reasoning_matched":              (True, False, False, False, 1),
        "endpoint_matched":               (False, True, False, False, 1),
        "counter_screen":                 (False, False, True, False, 1),
        "named_in_reasoning_or_endpoint": (False, False, False, True, 2),
        "sole_measured_target":           (False, False, False, False, 1),
        "UNRESOLVED_multitarget":         (False, False, False, False, 2),
    }
    for want, args in cases.items():
        assert role_v2(*args) == want, want
    assert set(cases) == set(PRECEDENCE)


def test_multitarget_without_evidence_is_unresolved_never_guessed():
    """The safety property: several candidates and no evidence must NEVER pick one."""
    for n in (2, 5, 50):
        assert role_v2(False, False, False, False, n) == "UNRESOLVED_multitarget"


def test_synonym_match_outranks_bare_multitarget_but_not_real_evidence():
    assert role_v2(False, False, False, True, 9) == "named_in_reasoning_or_endpoint"
    assert role_v2(True, False, False, True, 9) == "reasoning_matched"


def test_confident_and_deferred_tiers_partition_every_tier():
    assert set(CONFIDENT_TIERS) | set(DEFERRED_TIERS) == set(PRECEDENCE)
    assert not set(CONFIDENT_TIERS) & set(DEFERRED_TIERS)


def test_counter_screen_and_unresolved_are_not_confident():
    assert not is_confident("counter_screen")
    assert not is_confident("UNRESOLVED_multitarget")
    for t in CONFIDENT_TIERS:
        assert is_confident(t)


def test_unknown_tier_is_not_confident():
    """A typo or a new tier must fail closed, not schedule GPU work."""
    assert not is_confident("")
    assert not is_confident("primary_design_target ")
    assert not is_confident("probably_fine")


def test_missing_column_raises_rather_than_defaulting():
    import pandas as pd
    df = pd.DataFrame({"in_reasoning": [True], "in_endpoint": [True]})
    with pytest.raises(KeyError, match="role_v2 needs columns"):
        classify_frame(df)


def test_classify_frame_matches_scalar():
    import pandas as pd
    df = pd.DataFrame({
        "in_reasoning":      [True, False, False, False],
        "in_endpoint":       [True, True, False, False],
        "is_counter_screen": [False, False, True, False],
        "syn_matched":       [False, False, False, False],
        "n_alt_targets":     [1, 1, 1, 3],
    })
    assert list(classify_frame(df)) == [
        "primary_design_target", "endpoint_matched", "counter_screen", "UNRESOLVED_multitarget"]
