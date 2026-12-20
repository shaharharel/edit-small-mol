"""The shipped tools must carry no internal provenance, and must still be our checker.

Two defects sit behind this file, and they pull in opposite directions:

1. The shipped executables named 21 confirmation-cohort papers in their comments and described the
   defect found in each -- one of them inside a WARNING THE CHECKER PRINTS, so an extractor could be
   told by our own tool which episode of their own paper was wrong.
2. The first fix for (1) rewrote `r'[\\x01-\\x08...]'` into `r'[\\one reader-...]'`, because the
   reader-id pattern matched inside hex escapes. A guard that silently edits functional code is far
   worse than the leak it removes.

So both directions are asserted here. A sanitiser that leaks fails; a sanitiser that changes
behaviour fails. Neither can be traded for the other.
"""
from __future__ import annotations

import importlib.util
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1/external')
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')


def _mod():
    p = os.path.join(EXT, 'sanitise_shipped_tools.py')
    s = importlib.util.spec_from_file_location('sanitise_shipped_tools', p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@pytest.fixture(scope='module')
def san():
    return _mod()


# --------------------------------------------------------------------------------------------
# it must not leak
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name', ['outcome_semantics.py', 'check_my_submission.py'])
def test_sanitised_source_carries_no_internal_reference(san, name):
    src = open(os.path.join(V931, name), encoding='utf-8').read()
    out, _, _ = san.sanitise_source(src)
    assert san.residual(out) == [], san.residual(out)


@pytest.mark.parametrize('name', ['outcome_semantics.py', 'check_my_submission.py'])
def test_the_repo_source_still_has_its_provenance(name):
    """We strip the SHIPPED copies. Our own keep their ids: that is the audit trail."""
    src = open(os.path.join(V931, name), encoding='utf-8').read()
    assert re.search(r'doc_\d+', src), 'repo provenance was stripped; it should not be'


def test_a_cohort_paper_id_in_a_warning_message_is_removed(san):
    """The real defect: an id inside a message the checker prints to the extractor."""
    src = ("W.append('mapping rests on the printed order alone. doc_57816 carries both cases "
           "in one paper -- e12 is four against four and WRONG.')\n")
    out, _, n_str = san.sanitise_source(src)
    assert 'doc_57816' not in out
    assert n_str == 1
    #: the teaching content survives
    assert 'four against four' in out
    assert 'printed order alone' in out


def test_an_extractor_id_attached_to_a_paper_is_removed(san):
    src = "# 524 of them on x12/doc_13344 alone, every one unfixable.\n"
    out, _, _ = san.sanitise_source(src)
    assert 'x12' not in out and 'doc_13344' not in out
    assert '524' in out, 'the measurement should survive; only the attribution goes'


def test_cohort_framing_is_removed(san):
    src = "# readings MEASURED across this cohort show the flag is load-bearing.\n"
    out, _, _ = san.sanitise_source(src)
    assert 'this cohort' not in out.lower()


# --------------------------------------------------------------------------------------------
# it must not change behaviour
# --------------------------------------------------------------------------------------------
def test_a_control_character_regex_is_left_alone(san):
    """THE REGRESSION. `\\x01` contains `x01`, which a naive reader-id pattern matches."""
    src = "s = re.sub(r'[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]', ' ', s)\n"
    out, _, _ = san.sanitise_source(src)
    assert out.strip() == src.strip(), 'a live control-character regex was rewritten'
    assert 'one reader' not in out


def test_raw_and_escaped_literals_are_treated_as_patterns(san):
    assert san._is_pattern("r'[axy]\\d\\d'")
    assert san._is_pattern("'\\x01\\x02'")
    assert not san._is_pattern("'doc_57816 carries both cases in one paper'")


def test_an_abbott_compound_code_is_not_mistaken_for_a_finding_id(san):
    """A-198401 is a real compound name a paper may print. Rewriting it would corrupt chemistry."""
    src = "# the packet mined A-198401 from the compound table correctly.\n"
    out, _, _ = san.sanitise_source(src)
    assert 'A-198401' in out, 'a genuine compound code was rewritten as an internal finding id'


def test_residual_audit_does_not_flag_hex_escapes_as_reader_ids(san):
    """The audit had the same bug the scrub was fixed for, and reported work that must not be done."""
    assert san.residual("re.sub(r'[\\x00-\\x08]', ' ', s)") == []


@pytest.mark.parametrize('name', ['outcome_semantics.py', 'check_my_submission.py'])
def test_sanitised_source_still_compiles(san, name):
    src = open(os.path.join(V931, name), encoding='utf-8').read()
    out, _, _ = san.sanitise_source(src)
    compile(out, name, 'exec')


def test_scrub_is_idempotent(san):
    """Running the build twice must not keep degrading the prose."""
    src = "# one real paper carries both cases; see doc_57816 and doc_13344.\n"
    once, _, _ = san.sanitise_source(src)
    twice, _, _ = san.sanitise_source(once)
    assert once == twice
