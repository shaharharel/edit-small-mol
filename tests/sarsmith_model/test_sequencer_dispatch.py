"""Queue invariants for the two-worker sequencer, exercised as shell.

The arms are dependency-parallel and we have TWO interchangeable A100s, so they run
concurrently on whichever worker is free. An earlier version of the sequencer said "this
box has ONE A100" and serialised them -- a stale hardware constraint that cost real wall
time. These tests pin the properties that make concurrent dispatch safe.
"""
import os
import subprocess
import sys
import tempfile

import pytest

SEQ = 'experiments/covalentformer/v9_3_launch/run_e1_sequencer.sh'


def _harness(body, claims):
    """Run a snippet against the sequencer's claim primitives with a stubbed worker probe.

    Overrides are appended in the order the standalone repro proved works: paths, then
    the stubbed probe, then the injectable retry budget, then the body.
    """
    src = open(SEQ).read().replace('main "$@"', ':')
    with tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False) as f:
        f.write(src)
        f.write('\n\n# --- test overrides ---\n')
        f.write('CLAIMS=%s\n' % claims)
        f.write('WORKERS="hostA hostB"\n')
        f.write('CLAIM_TRIES=2\nCLAIM_SLEEP=0\n')
        f.write('worker_free() { [ -e "$CLAIMS/$1.claim" ] && return 1; return 0; }\n')
        f.write(body)
        path = f.name
    env = dict(os.environ, RUNS=claims, ROOT=claims)
    r = subprocess.run(['bash', path], capture_output=True, text=True, env=env)
    os.unlink(path)
    if not r.stdout.strip():
        raise AssertionError('harness produced no output; stderr=%r' % r.stderr[-400:])
    return r


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_two_arms_never_claim_the_same_gpu(tmp_path):
    """Two concurrent trainers on one card silently halve each other's throughput and
    neither run's timing means anything afterwards. The claim must be exclusive."""
    claims = str(tmp_path / 'claims')
    os.makedirs(claims)
    r = _harness(
        'a=$(claim_worker arm1); b=$(claim_worker arm2)\n'
        # `|| rc=$?` is required: the sequencer runs under `set -e`, so an intentional
        # refusal would abort the harness before it could report the refusal.
        'rc=0; c=$(claim_worker arm3 2>/dev/null) || rc=$?\n'
        'echo "A=$a B=$b C=[$c] rc=$rc"\n', claims)
    out = r.stdout.strip()
    assert 'A=hostA' in out and 'B=hostB' in out, out
    # Only two workers exist. The third arm must be REFUSED, not handed a busy card.
    assert 'rc=74' in out, 'exhaustion did not refuse: %r' % out
    third = out.split('C=[')[1].split(']')[0]
    assert third == '', (
        'the refused claim returned %r on stdout. claim_worker\'s stdout IS its return '
        'value, so anything but an empty string here is handed to the dispatcher as a '
        'hostname -- including, as this test first caught, the refusal message itself.'
        % third)
    assert 'hostA' not in third and 'hostB' not in third


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_a_released_worker_can_be_claimed_again(tmp_path):
    claims = str(tmp_path / 'claims')
    os.makedirs(claims)
    r = _harness('a=$(claim_worker arm1); release_worker "$a"; b=$(claim_worker arm2)\n'
                 'echo "A=$a B=$b"\n', claims)
    assert 'A=hostA B=hostA' in r.stdout, r.stdout


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_a_claim_is_a_directory_so_a_crash_cannot_leave_a_permanent_lock_ambiguity(tmp_path):
    """mkdir is the atomic primitive: two sequencers racing cannot both succeed.

    A plain lock FILE created with `>` would let both racers 'succeed', and a stale one
    left by a crash is indistinguishable from a live claim. The directory form makes the
    race safe; staleness is still an operational concern and is why the claim records
    which arm holds it.
    """
    claims = str(tmp_path / 'claims')
    os.makedirs(claims)
    _harness('claim_worker armX >/dev/null; echo claimed\n', claims)
    d = os.path.join(claims, 'hostA.claim')
    assert os.path.isdir(d), 'claim is not a directory, so the race is not atomic'
    assert open(os.path.join(d, 'arm')).read().strip() == 'armX', (
        'the claim does not record which arm holds it, so a stale claim cannot be '
        'attributed to anything')


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_the_sequencer_refuses_rather_than_running_a_dependent_stage_on_a_failed_arm():
    """A failed arm must not unlock its dependent generation.

    Stage C decodes from stage B's checkpoints. Letting it run after an arm failed would
    score a model that never finished training and report the number as a result --
    'an incomplete run is never reported as scored'.
    """
    src = open(SEQ).read()
    assert 'dependent stages do not run' in src
    assert 'exit 78' in src
    # And the refusal must be reached from a nonzero exit of EITHER arm, not just the first.
    assert 'rc1 -eq 0' in src and 'rc2 -eq 0' in src


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_no_named_host_is_hardcoded_for_an_arm():
    """Arms go to whichever worker is free. Pinning M1 to a host would reserve an idle
    GPU for a future dependency, which the order forbids explicitly."""
    src = open(SEQ).read()
    for bad in ('M1.*ai-gpu-a100-a', 'ai-gpu-a100-a.*M1'):
        import re
        assert not re.search(bad, src), 'an arm is pinned to a named host: %s' % bad
