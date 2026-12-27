"""The eval table must refuse inputs that declare DIFFERENT panels.

An E1Dev specificity artifact in an E2Dev table renders perfectly and is a cross-panel mix. This
project has already been bitten by a FILENAME asserting the wrong panel -- a 46-query E1Dev run named
`PANEL_M2_complete.json` -- so identity is read from each artifact's own declared restriction, never
from its name. Found by the author making exactly this mistake: `ls | head -1` picked the E1Dev file
alphabetically and the table rendered it without complaint.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1", "reasoning_eval_table.py")


def _art(tmp, name, ident, n, arms=("M3",)):
    d = {"restriction": {"query_ids_sha256": ident, "n_query_ids": n, "panel_id": "p"},
         "classes": {a: {"2or3_changed_edit_described": {"n": 1, "pct_of_parseable": 100.0},
                         "1_unchanged_despite_proposal": {"n": 0, "pct_of_parseable": 0.0},
                         "4_generic_or_unsupported_rationale": {"n": 0, "pct_of_parseable": 0.0},
                         "5_design_without_adequate_reasoning": {"n": 0, "pct_of_parseable": 0.0},
                         "no_reasoning_emitted": {"n": 0, "pct_of_parseable": 0.0},
                         "other": {"n": 0, "pct_of_parseable": 0.0},
                         "pct_of_proposals_implemented": 100.0} for a in arms},
         "row_accounting": {a: {"rows_scored": n, "parseable_attempts": 1} for a in arms},
         "arms": {a: {"within_query": {}, "cross_paper": {}} for a in arms}}
    p = os.path.join(tmp, name)
    json.dump(d, open(p, "w"))
    return p


def _run(cons, spec, out):
    return subprocess.run([sys.executable, SCRIPT, "--consistency", cons, "--specificity", spec,
                           "--out", out], capture_output=True, text=True)


def test_inputs_declaring_DIFFERENT_panels_are_refused(tmp_path):
    t = str(tmp_path)
    cons = _art(t, "c.json", "a" * 64, 100)
    spec = _art(t, "s.json", "b" * 64, 46)
    r = _run(cons, spec, os.path.join(t, "o.txt"))
    assert r.returncode == 5, r.stdout + r.stderr
    assert "DIFFERENT panels" in r.stderr
    assert "filename is not a panel identity" in r.stderr
    assert not os.path.exists(os.path.join(t, "o.txt")), "nothing may be written on a refusal"


def test_inputs_declaring_the_SAME_panel_are_ACCEPTED(tmp_path):
    """NON-VACUITY. Without this a guard that refused everything would pass its own test."""
    t = str(tmp_path)
    ident = "c" * 64
    cons = _art(t, "c.json", ident, 100)
    spec = _art(t, "s.json", ident, 100)
    out = os.path.join(t, "o.txt")
    r = _run(cons, spec, out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.path.exists(out)


def test_an_ABSENT_identity_does_not_read_as_AGREEMENT(tmp_path):
    """The inversion that has already shipped once in this lane: unknown collapsing into uniform.

    An artifact with no declared restriction must be treated as UNCHECKABLE, so it neither blocks a
    matched pair nor silently vouches for a mismatched one.
    """
    t = str(tmp_path)
    ident = "d" * 64
    cons = _art(t, "c.json", ident, 100)
    spec = _art(t, "s.json", ident, 100)
    # A third input with NO restriction block at all. It must be STRUCTURAL-SHAPED: passing a
    # consistency-shaped artifact as --structural fails on a missing key, which tests the fixture
    # rather than the guard.
    bp = os.path.join(t, "bare.json")
    json.dump({"arms": {"M3": {"unambiguously_settled": 0,
                               "n_attempts_with_reasoning_and_product": 1,
                               "verdict_counts": {}}}}, open(bp, "w"))
    out = os.path.join(t, "o.txt")
    r = subprocess.run([sys.executable, SCRIPT, "--consistency", cons, "--specificity", spec,
                        "--structural", bp, "--out", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    # And the bare input must not be able to launder a genuine mismatch either.
    other = _art(t, "other.json", "e" * 64, 46)
    r2 = subprocess.run([sys.executable, SCRIPT, "--consistency", cons, "--specificity", other,
                         "--structural", bp, "--out", os.path.join(t, "o2.txt")],
                        capture_output=True, text=True)
    assert r2.returncode == 5, "a mismatch must still refuse when a third input is unchecked"


def test_the_guard_reads_the_ARTIFACTS_own_identity_not_the_filename(tmp_path):
    """A file NAMED as E2Dev but declaring an E1Dev panel must still be refused."""
    t = str(tmp_path)
    cons = _art(t, "E2DEV_looks_right.json", "f" * 64, 100)
    spec = _art(t, "E2DEV_also_looks_right.json", "g" * 64, 46)
    r = _run(cons, spec, os.path.join(t, "o.txt"))
    assert r.returncode == 5, "both names say E2DEV; only the declared identity disagrees"
