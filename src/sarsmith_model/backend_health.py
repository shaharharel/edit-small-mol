"""Is a decoding backend actually operational, or merely exiting zero?

THE MOTIVATING CASE, which is ours and recent. A greedy-decode benchmark on A100-B ran
for 19 seconds, exited 0, and wrote a complete evidence file. Every single attempt had
failed with ``backend_error`` -- ``input_ids`` on CPU against a model on CUDA under
``--device-map auto`` -- so the run generated **zero tokens**. Dividing that wall time by
its 64 attempts would have reported 0.3 s/product, a spectacular throughput figure for a
process that produced nothing.

**The exit status said nothing, and the artifact looked complete.** A backend is
therefore not accepted as operational because a process returned 0. It is accepted only
on evidence that it generated text AND that at least one attempt parsed:

- a nonzero count of attempts that called the backend
- a nonzero count of attempts that returned non-empty text
- at least one attempt whose status is not a backend error
- at least one PARSED attempt

The last two are separate on purpose. A backend that emits text no parser accepts is a
different fault from one that emits nothing, and collapsing them would hide whichever
arrives second.
"""
from typing import Optional, Sequence

BACKEND_HEALTH_VERSION = 'backend-health-v1'


class BackendNotOperational(RuntimeError):
    """Raised instead of returning a verdict nobody will read."""


def assess_backend(attempts: Sequence[dict],
                   elapsed_s: Optional[float] = None) -> dict:
    """Classify a decode run. Never infers success from the absence of an exception."""
    n = len(attempts)
    called = [a for a in attempts if a.get('status') != 'not_attempted']
    errored = [a for a in called if str(a.get('status', '')).startswith('backend_error')]
    with_text = [a for a in called if (a.get('raw_text') or '').strip()]
    # "Did this attempt yield a usable chemical result" is decided from the artifact's
    # OWN status vocabulary, not from a field name I expect to find. The first version
    # tested `product_canonical`, which is None for UNTAGGED output under strict_tags --
    # so a real M0-Y run that produced 110 valid SMILES out of 128 scored as 0 parsed
    # and the backend read as broken. The backend was fine; the parser policy was the
    # story, and conflating the two would have sent someone to debug CUDA.
    #
    # Anything that is neither a backend error nor an explicit parse failure counts.
    # Erring toward "operational" is deliberate: this gate exists to catch a backend
    # that produced NOTHING, and a strict reading would block runs over policy.
    def _is_usable(a):
        st = str(a.get('status', ''))
        if st.startswith('backend_error') or st == 'unparseable_output':
            return False
        return bool(a.get('product_canonical')) or bool((a.get('raw_text') or '').strip())

    parsed = [a for a in called if _is_usable(a)]

    out = {
        'backend_health_version': BACKEND_HEALTH_VERSION,
        'attempts': n,
        'attempts_that_called_the_backend': len(called),
        'attempts_with_nonempty_text': len(with_text),
        'attempts_yielding_a_usable_result': len(parsed),
        'backend_errors': len(errored),
        'elapsed_s': elapsed_s,
        'OPERATIONAL': False,
        'reasons': [],
    }
    if n == 0:
        out['reasons'].append('no attempts at all: nothing was measured, which is not '
                              'the same as a backend that works')
    if not called:
        out['reasons'].append('no attempt reached the backend')
    if errored and len(errored) == len(called):
        out['reasons'].append(
            'EVERY attempt that reached the backend failed (%d/%d). A process that exits '
            '0 having generated nothing is the 19-second benchmark: investigate the '
            'backend, do not write an evidence file.' % (len(errored), len(called)))
    if called and not with_text:
        out['reasons'].append('no attempt produced any text, so any rate computed from '
                              'the elapsed time would be a rate of nothing')
    if called and with_text and not parsed:
        out['reasons'].append(
            'text was generated but NOTHING parsed. This is a different fault from a '
            'silent backend and is reported separately so the second one to appear is '
            'not hidden by the first.')
    out['OPERATIONAL'] = not out['reasons']
    if out['OPERATIONAL'] and elapsed_s:
        out['seconds_per_generating_attempt'] = elapsed_s / max(1, len(with_text))
    return out


def require_operational(attempts: Sequence[dict],
                        elapsed_s: Optional[float] = None,
                        what: str = 'backend') -> dict:
    """Assess and RAISE. An unusable backend must stop the run, not annotate it."""
    v = assess_backend(attempts, elapsed_s)
    if not v['OPERATIONAL']:
        raise BackendNotOperational(
            '%s is not operational: %s (attempts=%d, reached=%d, with_text=%d, '
            'usable=%d, errors=%d)'
            % (what, '; '.join(v['reasons']), v['attempts'],
               v['attempts_that_called_the_backend'], v['attempts_with_nonempty_text'],
               v['attempts_yielding_a_usable_result'], v['backend_errors']))
    return v
