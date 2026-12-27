"""Where the molecule lives is ARM-DEPENDENT, and reading one field scores the other arm empty.

Measured on the E2Dev streams: M0-HSY has product_canonical 658 non-empty and untagged_canonical 0;
M0-Y has product_canonical 0 of 1600 and untagged_canonical 1382. Three scorers read
`product_canonical or product_raw` and never `untagged_canonical`, so scoring M0-Y would have
returned a clean ZERO in every molecule-dependent cell -- the absent-field-as-zero trap, armed for an
arm that exists on disk. No shipped figure was affected because M0-Y was never scored with them.
"""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1")


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(V, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    rc = _load("reasoning_consistency", "reasoning_consistency.py")
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="rdkit unavailable")


@needs
def test_an_M0Y_shaped_attempt_yields_its_molecule_rather_than_a_zero():
    """THE FIX FIRING. Before this, product_canonical alone returned '' for every M0-Y attempt."""
    att = {"product_canonical": "", "untagged_canonical": "CCO", "product_raw": ""}
    smi, field = rc.product_of(att)
    assert smi == "CCO"
    assert field == "untagged_canonical"


@needs
def test_an_M0HSY_shaped_attempt_still_reads_the_TAGGED_product():
    """NON-PERTURBATION. M0-HSY's molecules are in product_canonical and must stay there."""
    att = {"product_canonical": "CCN", "untagged_canonical": "", "product_raw": "x"}
    smi, field = rc.product_of(att)
    assert smi == "CCN" and field == "product_canonical"


@needs
def test_the_tagged_product_WINS_when_both_are_present():
    """Measured as never happening on these streams (0 rows), so this is a tie-break that does
    not fire -- pinned so the precedence cannot silently invert."""
    att = {"product_canonical": "CCN", "untagged_canonical": "CCO"}
    smi, field = rc.product_of(att)
    assert smi == "CCN" and field == "product_canonical"


@needs
def test_an_attempt_with_no_molecule_returns_an_EMPTY_and_a_NONE_FIELD():
    """The field is None rather than a default, so 'no molecule' and 'molecule from field X' are
    distinguishable downstream instead of collapsing."""
    smi, field = rc.product_of({"product_canonical": "", "untagged_canonical": None})
    assert smi == "" and field is None


@needs
def test_whitespace_only_is_not_a_molecule():
    smi, field = rc.product_of({"product_canonical": "   ", "untagged_canonical": "CCO"})
    assert smi == "CCO" and field == "untagged_canonical"


@needs
def test_all_three_scorers_use_the_SHARED_reader_not_their_own():
    """A guard present in two scorers and absent from the third is how the defect returns."""
    for fname in ("structural_strategy_check.py", "plan_vs_attempt_level.py"):
        src = open(os.path.join(V, fname)).read()
        assert "_rc.product_of(" in src, fname
        assert 'get("product_canonical") or' not in src, f"{fname} still reads one field"
    hub = open(os.path.join(V, "reasoning_consistency.py")).read()
    assert "def product_of(" in hub
    assert "PRODUCT_FIELDS" in hub


@needs
def test_the_precedence_is_recorded_with_its_measurement():
    hub = open(os.path.join(V, "reasoning_consistency.py")).read()
    assert "untagged_canonical 1382" in hub, "the measurement that motivates it must travel with it"
    assert "absent-field-as-zero" in hub
