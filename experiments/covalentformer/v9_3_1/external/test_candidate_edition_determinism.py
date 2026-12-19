#!/usr/bin/env python3
"""The candidate edition must be a pure function of its source: regenerate twice, get the same bytes.

WHY THIS TEST EXISTS. The edition's four content guarantees -- no banned pattern, enum block
byte-identical, every rule heading retained, no substitution scars -- all verify WHAT the
transformation produced. None of them asked whether the derivation is REPRODUCIBLE, and it was not:
the generator stamped the generation time into the hashed artifact, so regenerating from an unchanged
source produced a different hash whenever the second ticked over. Four runs agreed and the fifth did
not, and `diff` showed nothing, because the difference was one digit of a timestamp on line 3.

That defeats the two jobs the edition's hash exists to do:

  1. confirming a contractor holds the document we think they hold -- two parties with byte-identical
     editions would compute different hashes, so the check would always fail and would be ignored;
  2. detecting a hand-patched edition -- any mismatch would be indistinguishable from "regenerated a
     second later", which removes the only tamper-evidence the design has.

So reproducibility is a guarantee in its own right and this is where it is asserted. The test runs the
generator as TWO SEPARATE PROCESSES with a deliberate gap across a second boundary, which is exactly
the condition that exposed the original defect; an in-process double build cannot see it reliably,
because both builds usually land in the same second.

Run directly, or under pytest:
    python3 experiments/covalentformer/v9_3_1/external/test_candidate_edition_determinism.py
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
GENERATOR = os.path.join(HERE, 'make_candidate_edition.py')
EDITION = os.path.join(HERE, 'CONTRACT.candidate.md')
SOURCE = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/CONTRACT.md')

# Anything that varies between runs must not reach the hashed artifact. A timestamp is the one that
# already happened; the rest are the usual suspects, listed so a future edit trips the test instead
# of the dispatch.
NONDETERMINISM = [
    (r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z?', 'an ISO timestamp'),
    (r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}', 'a date and time'),
    (r'/(?:Users|home|tmp|var)/', 'an absolute filesystem path'),
    (r'\bpid[ =:]\d+', 'a process id'),
]


def _run_generator() -> None:
    proc = subprocess.run([sys.executable, GENERATOR], capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise AssertionError(
            'the generator refused to write:\n' + (proc.stderr or proc.stdout or '(no output)'))


def _sha(path: str) -> str:
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def test_regeneration_is_byte_identical() -> None:
    """Two separate invocations, across a second boundary, must produce identical bytes."""
    _run_generator()
    first_bytes = open(EDITION, 'rb').read()
    first_sha = _sha(EDITION)

    # Cross a second boundary on purpose: this is the condition the original defect needed.
    time.sleep(1.2)

    _run_generator()
    second_bytes = open(EDITION, 'rb').read()
    second_sha = _sha(EDITION)

    if first_bytes != second_bytes:
        # Locate it, because `diff` will not: the original defect was one digit on line 3.
        n = min(len(first_bytes), len(second_bytes))
        at = next((i for i in range(n) if first_bytes[i] != second_bytes[i]), n)
        line = first_bytes[:at].count(b'\n') + 1
        a = first_bytes[max(0, at - 40):at + 40].decode('utf-8', 'replace')
        b = second_bytes[max(0, at - 40):at + 40].decode('utf-8', 'replace')
        raise AssertionError(
            f'regeneration is NOT byte-identical on an unchanged source.\n'
            f'  first  sha256 {first_sha}\n'
            f'  second sha256 {second_sha}\n'
            f'  first difference at char {at}, line {line}\n'
            f'    run 1: ...{a}...\n'
            f'    run 2: ...{b}...\n'
            'The edition must be a pure function of its source. Move whatever varies into the '
            'provenance sidecar.')
    assert first_sha == second_sha


def test_no_nondeterministic_content_in_the_artifact() -> None:
    """A direct scan, so the cause is named even when a run happens to land in the same second."""
    text = open(EDITION, encoding='utf-8').read()
    found = [(what, re.findall(pat, text)[:3]) for pat, what in NONDETERMINISM if re.search(pat, text)]
    if found:
        raise AssertionError(
            'content that varies between runs is inside the hashed artifact: '
            + '; '.join(f'{what} {ex}' for what, ex in found))


def test_edition_records_the_source_hash_it_was_built_from() -> None:
    """The header's content-identity claim must be present and must match the live source.

    This is the claim the version manifest's staleness check reads, so if it is missing or wrong, a
    stale edition stops being detectable as stale.
    """
    head = open(EDITION, encoding='utf-8').read(2048)
    m = re.search(r'sha256\s+([0-9a-f]{64})', head)
    assert m, 'the edition carries no source hash in its header'
    live = hashlib.sha256(open(SOURCE, 'rb').read()).hexdigest()
    assert m.group(1) == live, (
        f'the edition records source {m.group(1)[:16]} but the live source is {live[:16]} -- '
        'regenerate before dispatch')


def main() -> int:
    tests = [
        test_regeneration_is_byte_identical,
        test_no_nondeterministic_content_in_the_artifact,
        test_edition_records_the_source_hash_it_was_built_from,
    ]
    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as exc:
            failures += 1
            print(f'FAIL  {t.__name__}\n      {exc}', file=sys.stderr)
        else:
            print(f'pass  {t.__name__}')
    if not failures:
        print(f'\nedition sha256 {_sha(EDITION)}  (stable across two invocations)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
