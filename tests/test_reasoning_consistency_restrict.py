"""Guards for --restrict-to on reasoning_consistency.py, with non-vacuity pairs.

The flag exists so the five-class scheme can be run over the FROZEN reasoning panel. It is
additive: absent, the script must behave byte-identically to before it existed, and that
direction is tested here as well as the refusals -- an additive flag whose default path drifted
would invalidate every figure already committed under the old behaviour.
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1", "reasoning_consistency.py")

PANEL = os.path.join(ROOT, "data", "e2dev_panel", "E2Dev_inputs.json")
ARM = os.path.join(ROOT, "data", "baselines", "e2dev_m3", "PANEL_M3_E2Dev.json")
FROZEN = os.path.join(ROOT, "data", "e2dev_reasoning_panel", "E2Dev_REASONING_100_v1.json")

HAVE = all(os.path.exists(p) for p in (PANEL, ARM, FROZEN))
needs = pytest.mark.skipif(
    not HAVE, reason="E2Dev panel/arm/frozen-panel are gitignored data, absent from this checkout")


def run(extra, out):
    cmd = [sys.executable, SCRIPT, "--panel", PANEL, "--arm", f"M3={ARM}", "--out", out] + extra
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


@needs
def test_ACCEPTS_a_restriction_and_scores_exactly_the_frozen_queries():
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "r.json")
        p = run(["--restrict-to", FROZEN], out)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        frozen = json.load(open(FROZEN))
        assert d["restriction"]["n_query_ids"] == 100
        assert d["restriction"]["query_ids_sha256"] == frozen["query_ids_sha256"]
        assert d["row_accounting"]["M3"]["rows_scored"] == 100
        assert d["row_accounting"]["M3"]["rows_in_artifact"] == 381


@needs
def test_ACCEPTS_no_restriction_and_leaves_the_default_path_alone():
    """NON-VACUITY: the flag must not change behaviour when it is absent."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "n.json")
        p = run([], out)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        assert d["restriction"] is None, "an absent restriction must render as None, not invented"
        assert d["row_accounting"]["M3"]["rows_scored"] == 381
        assert d["row_accounting"]["M3"]["rows_scored"] == d["row_accounting"]["M3"]["rows_in_artifact"]


@needs
def test_REFUSES_a_manifest_with_no_query_ids_and_names_the_keys_present():
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad.json")
        json.dump({"panel_id": "x", "ids": ["a"]}, open(bad, "w"))
        p = run(["--restrict-to", bad], os.path.join(td, "o.json"))
        assert p.returncode != 0
        assert "carries no 'query_ids'" in p.stderr
        assert "ids" in p.stderr, "the refusal must print the keys present beside the complaint"


@needs
def test_REFUSES_a_restriction_the_panel_cannot_satisfy():
    """A frozen id absent from the panel would silently shorten every denominator."""
    with tempfile.TemporaryDirectory() as td:
        frozen = json.load(open(FROZEN))
        frozen["query_ids"] = frozen["query_ids"][:5] + ["e2_NOT_A_REAL_QUERY"]
        bad = os.path.join(td, "short.json")
        json.dump(frozen, open(bad, "w"))
        p = run(["--restrict-to", bad], os.path.join(td, "o.json"))
        assert p.returncode != 0
        assert "absent from --panel" in p.stderr
        assert "e2_NOT_A_REAL_QUERY" in p.stderr


@needs
def test_M1_reports_structural_ineligibility_rather_than_a_zero_score():
    """M1 emits product only. Its 100% must be reported as an absent field with its counts."""
    arm1 = os.path.join(ROOT, "data", "baselines", "e2dev_m1", "PANEL_M1_E2Dev.json")
    if not os.path.exists(arm1):
        pytest.skip("M1 E2Dev stream absent")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "m1.json")
        cmd = [sys.executable, SCRIPT, "--panel", PANEL, "--arm", f"M1={arm1}",
               "--restrict-to", FROZEN, "--out", out]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        cls = d["classes"]["M1"]
        n_silent = cls["no_reasoning_emitted"]["n"]
        assert n_silent == d["row_accounting"]["M1"]["parseable_attempts"] > 0
        assert all(cls[k]["n"] == 0 for k in cls
                   if k not in ("no_reasoning_emitted", "pct_of_proposals_implemented"))
        assert "no reasoning block" in p.stdout
