"""A process exiting 0 is not evidence that a backend generated anything."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.backend_health import (BackendNotOperational, assess_backend,
                                           require_operational)


def _ok(i):
    return {'status': 'untagged_valid_smiles', 'raw_text': 'CCO%d' % i,
            'product_canonical': 'CCO'}


def _err(i):
    return {'status': 'backend_error:RuntimeError: index is on cpu', 'raw_text': '',
            'product_canonical': None}


def test_the_nineteen_second_benchmark_is_refused():
    """The motivating case: 64 attempts, all backend_error, 19 s, exit 0.

    19 s over 64 attempts reads as 0.3 s/product -- a spectacular rate for a run that
    produced zero tokens. The exit status said nothing and the evidence file looked
    complete.
    """
    v = assess_backend([_err(i) for i in range(64)], elapsed_s=19.0)
    assert v['OPERATIONAL'] is False
    assert v['attempts_with_nonempty_text'] == 0
    assert 'seconds_per_generating_attempt' not in v, (
        'a throughput figure was computed for a run that generated nothing')
    with pytest.raises(BackendNotOperational, match='19-second benchmark'):
        require_operational([_err(i) for i in range(64)], 19.0, what='decode')


def test_a_working_backend_passes():
    """THE POSITIVE CASE. Without it the gate could refuse everything and still pass
    every test above -- which is how a forced-failure check once returned 127 for its
    PASS arm too, and read as "the gate blocks" when it had not run at all."""
    v = require_operational([_ok(i) for i in range(8)], elapsed_s=24.0, what='decode')
    assert v['OPERATIONAL'] is True
    assert v['attempts_yielding_a_usable_result'] == 8
    assert v['seconds_per_generating_attempt'] == pytest.approx(3.0)


def test_text_that_never_parses_is_a_separate_fault_from_silence():
    """Generated-but-unparseable and generated-nothing are different failures.

    Collapsing them would hide whichever arrives second: a backend that starts emitting
    unparseable text would look exactly like one that stopped emitting at all.
    """
    rows = [{'status': 'unparseable_output', 'raw_text': 'blah', 'product_canonical': None}
            for _ in range(10)]
    v = assess_backend(rows, elapsed_s=30.0)
    assert v['OPERATIONAL'] is False
    assert v['attempts_with_nonempty_text'] == 10
    assert v['attempts_yielding_a_usable_result'] == 0
    assert any('NOTHING parsed' in r for r in v['reasons'])
    assert not any('no attempt produced any text' in r for r in v['reasons'])


def test_zero_attempts_is_unmeasured_not_healthy():
    v = assess_backend([], elapsed_s=0.1)
    assert v['OPERATIONAL'] is False
    assert any('nothing was measured' in r for r in v['reasons'])


def test_a_partial_failure_is_still_operational():
    """Some failures are normal. The gate is for a backend that produced NOTHING, not
    for one with a nonzero error rate -- otherwise it would block real runs."""
    v = assess_backend([_ok(1), _ok(2), _err(3)], elapsed_s=9.0)
    assert v['OPERATIONAL'] is True
    assert v['backend_errors'] == 1


def test_untagged_but_valid_smiles_is_an_operational_backend_not_a_broken_one():
    """110 valid SMILES with product_canonical=None must not read as a dead backend.

    Measured on the real M0-Y decode run: 128 attempts, 128 with text, 110
    `untagged_valid_smiles` and 18 `unparseable_output`. `product_canonical` is None on
    every one of them, because under `strict_tags` untagged output does not parse -- the
    frozen arms' prompt forbids the tag their parser requires.

    My first version keyed on `product_canonical` and scored that run 0 usable, i.e.
    backend broken. **The backend was fine and the parser policy was the story.**
    Conflating a policy mismatch with a hardware fault sends someone to debug CUDA for a
    prompt-contract problem, which is the opposite of what this gate is for.
    """
    rows = ([{'status': 'untagged_valid_smiles', 'raw_text': 'CCO',
              'product_canonical': None} for _ in range(110)] +
            [{'status': 'unparseable_output', 'raw_text': 'nonsense',
              'product_canonical': None} for _ in range(18)])
    v = assess_backend(rows, elapsed_s=418.0)
    assert v['OPERATIONAL'] is True, v['reasons']
    assert v['attempts_with_nonempty_text'] == 128
    assert v['attempts_yielding_a_usable_result'] == 110
    assert v['backend_errors'] == 0


def test_the_gate_still_fires_when_every_attempt_is_unparseable():
    """The complement: text, but none of it usable. Operational must go False."""
    rows = [{'status': 'unparseable_output', 'raw_text': 'x', 'product_canonical': None}
            for _ in range(20)]
    v = assess_backend(rows, elapsed_s=60.0)
    assert v['OPERATIONAL'] is False
    assert v['attempts_yielding_a_usable_result'] == 0
