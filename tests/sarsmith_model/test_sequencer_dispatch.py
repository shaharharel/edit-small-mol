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


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_a_failed_worker_does_not_strand_its_sibling_claim(tmp_path):
    """`wait $pid; rc=$?` under set -e exits on the FIRST failing worker.

    The second wait never runs, the sibling is never reconciled, and NEITHER claim is
    released -- so the dispatcher leaves two stranded claims and a remote job that may
    still be running. A stranded claim is indistinguishable from a busy GPU and blocks
    every later run on that host.

    This reproduces the shape directly: worker 1 fails, worker 2 succeeds, and both
    claims must still be released.
    """
    claims = str(tmp_path / 'claims')
    os.makedirs(claims)
    r = _harness(
        'a=$(claim_worker arm1); b=$(claim_worker arm2)\n'
        '( exit 3 ) & pid1=$!\n'
        '( exit 0 ) & pid2=$!\n'
        'rc1=0; rc2=0\n'
        'wait "$pid1" || rc1=$?\n'
        'wait "$pid2" || rc2=$?\n'
        'release_worker "$a"; release_worker "$b"\n'
        # count CLAIMS specifically. Counting every entry under $CLAIMS counted the
        # sequencer's own runs directory and reported a stranded claim that was not one
        # -- a measurement that moves with something other than the thing measured.
        'n=0; for c in "$CLAIMS"/*.claim; do [ -e "$c" ] && n=$((n+1)); done\n'
        'echo "rc1=$rc1 rc2=$rc2 left=$n"\n', claims)
    out = r.stdout.strip()
    assert 'rc1=3' in out, 'the failing worker status was lost: %r' % out
    assert 'rc2=0' in out, 'the sibling was never reconciled: %r' % out
    assert 'left=0' in out, 'claims were stranded after a failure: %r' % out


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_the_sequencer_uses_the_value_form_of_wait_not_the_exiting_form():
    """Pin the fix in the script itself, not only in a harness that mimics it."""
    src = open(SEQ).read()
    assert 'wait "$pid1" || rc1=$?' in src, 'wait is still in the set -e exiting form'
    assert 'wait "$pid2" || rc2=$?' in src
    # release must come after BOTH waits
    i_w2 = src.index('wait "$pid2"')
    # the release that follows the waits, NOT the one in the acquisition-failure path
    # (which legitimately releases h1 before any pid2 exists).
    i_rel = src.index('release_worker "$h1"', i_w2)
    assert i_rel > i_w2, (
        'a claim is released before its sibling wait returns; the remote job may still '
        'be running and the next arm could be dispatched onto an occupied GPU')


@pytest.mark.skipif(not os.path.exists(SEQ), reason='sequencer not present')
def test_an_interrupted_dispatcher_reconciles_its_claims():
    src = open(SEQ).read()
    assert '_reconcile_claims' in src and 'trap' in src, (
        'an interrupted dispatcher leaves claims behind, and a stranded claim is '
        'indistinguishable from a busy GPU')


@pytest.mark.skipif(not os.path.exists('experiments/covalentformer/v9_3_launch/run_one_arm.sh'),
                    reason='run_one_arm.sh not present')
def test_run_one_arm_reads_the_trainer_status_not_the_pipe_status():
    """The training call pipes into grep/tee, so `$?` is tee's status.

    tee returns 0 even when training aborted, so a failed arm would report success and
    its dependent decode would run on a half-trained adapter.
    """
    src = open('experiments/covalentformer/v9_3_launch/run_one_arm.sh').read()
    assert 'PIPESTATUS[0]' in src, 'arm status is read from the end of the pipe'
    assert '--monitor "$MONITOR"' in src, 'arm trains without a monitor panel'
    assert 'matched_core_train_' in src, 'arm does not refuse the pre-split panel'
