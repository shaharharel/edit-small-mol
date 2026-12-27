"""A dependency gate that cannot fail is not a gate.

Test 4C (BIU job 41794407) gated two generation arrays through ``afterok:``. Its
batch script had no ``set -e`` and ended in ``echo``, so the job's exit status was
the echo's. Every scientific assertion in its payload could fail while the job
reported ``COMPLETED 0:0``. 4C did in fact pass -- established by reading its log,
not its status -- so nothing was lost, but the gate could not have reported failure.

``test_the_old_4c_shape_exits_zero_on_failure`` reproduces the defect, so the
regression is pinned by a RUNNING demonstration rather than by a comment. The rest
exercise each refusal path: a guard whose failing branch is never executed is
indistinguishable from one that cannot fire.
"""
import subprocess
import sys
from pathlib import Path

import pytest

GATE = Path(__file__).resolve().parents[1] / "scripts" / "ops" / "slurm_gate.sh"

PASS = 'print("gpu ok"); print("T4C_ALL_PASS")\n'
ASSERT_FAIL = 'print("gpu ok")\nassert 1 == 2, "bf16 relative error implausible"\n'
SILENT_ZERO = 'print("gpu ok")\n'
ZERO_WITH_TB = (
    "import sys, traceback\n"
    "try:\n"
    '    assert False, "frozen params moved"\n'
    "except AssertionError:\n"
    "    traceback.print_exc(file=sys.stdout)\n"
    'print("done")\n'
)


def _payload(tmp_path, body, name="payload.py"):
    p = tmp_path / name
    p.write_text(body)
    return p


def _gate(tmp_path, payload, marker="T4C_ALL_PASS"):
    return subprocess.run(
        [str(GATE), "--marker", marker, "--log", str(tmp_path / "gate.log"),
         "--payload", sys.executable, "-I", str(payload)],
        capture_output=True, text=True,
    )


def test_the_old_4c_shape_exits_zero_on_failure(tmp_path):
    """The defect itself. If this ever stops holding, the motivation is gone."""
    payload = _payload(tmp_path, ASSERT_FAIL)
    script = tmp_path / "old_4c_shape.sh"
    script.write_text('set -uo pipefail\n%s -I "$1"\necho "== rc_t4c=$? =="\n' % sys.executable)
    r = subprocess.run(["bash", str(script), str(payload)], capture_output=True, text=True)
    assert r.returncode == 0, "the 4C shape is supposed to mask failure as success"
    assert "rc_t4c=1" in r.stdout, r.stdout  # the payload really did fail
    # non-vacuity: the payload must genuinely fail on its own
    direct = subprocess.run([sys.executable, "-I", str(payload)], capture_output=True, text=True)
    assert direct.returncode != 0


def test_passing_payload_passes(tmp_path):
    r = _gate(tmp_path, _payload(tmp_path, PASS))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "slurm_gate: PASS" in r.stdout


def test_nonzero_payload_is_refused(tmp_path):
    r = _gate(tmp_path, _payload(tmp_path, ASSERT_FAIL))
    assert r.returncode == 70, r.stdout + r.stderr


def test_zero_exit_without_marker_is_refused(tmp_path):
    """The payload succeeds by exit status and never claims success."""
    r = _gate(tmp_path, _payload(tmp_path, SILENT_ZERO))
    assert r.returncode == 71, r.stdout + r.stderr


def test_zero_exit_with_swallowed_traceback_is_refused(tmp_path):
    """A payload that catches its own failure and exits 0 must not pass."""
    r = _gate(tmp_path, _payload(tmp_path, ZERO_WITH_TB))
    assert r.returncode == 72, r.stdout + r.stderr


def test_unwritable_log_is_refused(tmp_path):
    """A verdict with no evidence is not a verdict."""
    r = subprocess.run(
        [str(GATE), "--marker", "X", "--log", "/nonexistent_dir_xyz/a.log", "--payload", "true"],
        capture_output=True, text=True,
    )
    assert r.returncode == 74, r.stdout + r.stderr


def test_missing_payload_is_refused(tmp_path):
    r = subprocess.run([str(GATE), "--marker", "X"], capture_output=True, text=True)
    assert r.returncode == 64, r.stdout + r.stderr


def test_evidence_is_printed_beside_the_verdict(tmp_path):
    """Print the evidence next to the conclusion, and the instrument audits itself."""
    r = _gate(tmp_path, _payload(tmp_path, PASS))
    assert "slurm_gate: EVIDENCE" in r.stdout
    assert "payload_rc=0" in r.stdout
    assert "marker_hits=1" in r.stdout
    assert "traceback_or_assert=0" in r.stdout
