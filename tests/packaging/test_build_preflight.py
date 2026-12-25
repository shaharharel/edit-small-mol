"""The preflight builder's one job beyond copying files: make absence visible.

A section that nobody produced must not arrive looking like a section that was produced and
found empty. Those are different claims and they render identically if absence is not
declared -- the failure shape that has cost this project most: a `budget: None` reading as
`fine` rather than as `not checked`, a `grep -E '\\b'` reporting HEAD clean while 74 files
carried the old names, a `2>/dev/null` turning a failure into a plausible zero.

These tests exercise the builder end to end against a temporary tree, so they check what the
ZIP actually contains rather than what the code appears to do.
"""
import importlib.util
import json
import os
import subprocess
import sys
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
BUILDER = os.path.join(ROOT, "packaging", "build_preflight.py")


def _mod():
    spec = importlib.util.spec_from_file_location("_build_preflight", BUILDER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _inputs(tmp_path):
    clean = tmp_path / "clean.json"
    clean.write_text(json.dumps({"scoped": {"failed": 1, "passed": 1461}}))
    replay = tmp_path / "sampler_replay.json"
    replay.write_text(json.dumps({
        "M2": [{"visits": 855, "prompts": 855, "plan_texts": 469,
                "distinct_XGHSY": 800, "top_plan_visits": 14},
               {"visits": 1710, "prompts": 855, "plan_texts": 469,
                "distinct_XGHSY": 1200, "top_plan_visits": 28},
               {"visits": 2565, "prompts": 855, "plan_texts": 469,
                "distinct_XGHSY": 1564, "top_plan_visits": 42}],
        "M3-R": [{"visits": 2565, "prompts": 855, "plan_texts": 469,
                  "distinct_XGHSY": None, "top_plan_visits": 44}] * 3,
    }))
    split = tmp_path / "split_and_exposure.json"
    split.write_text(json.dumps({"fit": {"distinct_targets": 3650}}))
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"jobs": [{"job": "x", "status": "DONE"}], "blockers": []}))
    return clean, replay, split, status


def _build(tmp_path, env=None):
    clean, replay, split, status = _inputs(tmp_path)
    out = tmp_path / "pf.zip"
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run([sys.executable, BUILDER, "--out", str(out),
                        "--clean-run", str(clean), "--replay", str(replay),
                        "--split", str(split), "--status", str(status)],
                       capture_output=True, text=True, cwd=ROOT, env=e)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(out) as z:
        return json.loads(z.read("MANIFEST.json")), z.read("README.md").decode(), z.namelist()


def test_a_section_nobody_produced_ships_as_ABSENT_with_a_reason_and_an_owner(tmp_path,
                                                                               monkeypatch):
    """Absence is PLANTED, because relying on a real one made this test self-defeating.

    It first asserted that some section was genuinely missing. That held while bullet 3 was
    outstanding and stopped holding the moment every section shipped -- so the test passed
    for exactly as long as the package was incomplete, and failed on success. It said so in
    its own failure message, which is the only reason this was a two-minute fix.

    Now it moves a declared section's evidence path to somewhere nothing exists, so the
    ABSENT branch is exercised whatever the real package contains.
    """
    m = _mod()
    victim = "training_gates"
    monkeypatch.setitem(m.SECTIONS[victim], "path", "data/__no_such_file_for_this_test__.json")
    manifest, readme, _ = _build(tmp_path, env={"SARSMITH_PREFLIGHT_PLANT_ABSENT": victim})
    absent = [k for k, v in manifest["sections"].items() if v["status"] == "ABSENT"]
    assert victim in absent, ("the planted absence did not reach the manifest, so this test "
                              "is no longer exercising the ABSENT branch")
    for k in absent:
        sec = manifest["sections"][k]
        assert sec["reason"], "%s is absent without saying why" % k
        assert sec["owner"], "%s is absent without naming who owes it" % k
        assert "is_not" in sec, "%s does not distinguish absence from a measured zero" % k
        assert k in readme and "not here because" in readme


def test_every_declared_section_is_either_present_or_absent_never_silently_dropped(tmp_path):
    manifest, _, _ = _build(tmp_path)
    m = _mod()
    assert set(manifest["sections"]) == set(m.SECTIONS), (
        "a declared section vanished from the manifest -- the one outcome the roster exists "
        "to make impossible")
    counts = manifest["section_counts"]
    assert counts["present"] + counts["absent"] == len(m.SECTIONS)


def test_coverage_is_computed_from_the_shipped_numbers_not_restated(tmp_path):
    """The 43% must be derived here, so it cannot disagree with the file it came from."""
    manifest, _, _ = _build(tmp_path)
    arms = manifest["sections"]["exposure_replay"]["arms"]
    assert arms["M2"]["coverage_pct"] == pytest.approx(100 * 1564 / 3650, abs=0.05)
    assert arms["M2"]["distinct_tuples_eligible"] == 3650


def test_an_arm_with_no_tuple_measure_reports_None_coverage_not_zero(tmp_path):
    """M3-R has no product target, so its tuple count is unobserved -- not nought."""
    manifest, _, _ = _build(tmp_path)
    r = manifest["sections"]["exposure_replay"]["arms"]["M3-R"]
    assert r["distinct_tuples_seen"] is None
    assert r["coverage_pct"] is None, "an unobserved coverage reported as 0.0 would read as "
    "total failure to cover, which is the opposite of what it means"


def test_every_shipped_file_carries_its_sha256(tmp_path):
    manifest, _, names = _build(tmp_path)
    shipped = [n for n in names if n not in ("MANIFEST.json", "README.md")]
    assert shipped, ("nothing shipped at all. In a clean checkout the run results and panel "
                     "artifacts are absent, but the source roots are tracked, so an empty "
                     "payload means git ls-files returned nothing -- a packaging failure, "
                     "not a sparse checkout")
    EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    for n in shipped:
        f = manifest["files"][n]
        assert f["sha256"], "%s shipped without a hash" % n
        assert f["bytes"] >= 0
        # A zero-byte file is legitimate -- an empty __init__.py is a real package marker --
        # so size is not the integrity check. What must hold is that the hash AGREES with the
        # size: an empty file must carry the empty digest and a non-empty one must not.
        # Today that digest wrecked a component analysis, where 744 papers "shared" a molecule
        # that was absent. Here it is the correct answer, and the point is the same either
        # way: sha256("") means "nothing was there", and a check has to know which it wants.
        assert (f["sha256"] == EMPTY) == (f["bytes"] == 0), (
            "%s: hash and size disagree about whether the file is empty" % n)


def test_the_manifest_records_whether_the_checkout_was_dirty(tmp_path):
    """Passing tests on an uncommitted checkout are insufficient -- so say which it was."""
    manifest, _, _ = _build(tmp_path)
    sec = manifest["sections"]["commit_and_tests"]
    assert "uncommitted_is_blocking" in sec and isinstance(sec["uncommitted_is_blocking"], bool)
    assert len(sec["commit"]) == 40
    assert len(sec["tree"]) == 40
