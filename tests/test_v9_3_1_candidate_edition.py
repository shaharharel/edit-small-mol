"""Register workstream H's candidate-edition determinism test in the main suite.

The test itself lives beside the generator it exercises, in
`experiments/covalentformer/v9_3_1/external/test_candidate_edition_determinism.py`,
because `tests/` was outside that workstream's exclusive files. That was the right
call on scope, but a test nobody runs is not a guarantee -- so this shim pulls it
into the suite that actually gates the release.

WHY THIS TEST EXISTS, since it is easy to mistake for housekeeping:

The candidate edition is the rules document stripped of our revision history and
internal identifiers, generated for paid external extractors. Its sha256 is quoted
at dispatch so a contractor's copy can be verified against ours, and so a
hand-patched edition is detectable -- the README forbids patching it.

Both of those properties depend on regeneration being byte-stable, and it was not.
The generator wrote its own generation timestamp INSIDE the hashed artifact, so two
runs a second apart produced different hashes from an identical source. `diff`
showed nothing; the difference was one digit at char 208. That defeats the hash
entirely: two parties holding byte-identical documents compute different hashes, so
the check always fails and gets ignored, and any real tamper becomes
indistinguishable from "regenerated a second later".

The timestamp now lives in the provenance JSON, where metadata about a derivation
belongs. This test is the guarantee that it stays out: it spawns the generator as
two separate processes with a deliberate sleep across a second boundary, which is
the exact condition that exposed the defect -- an in-process double build usually
lands in the same second and would pass while broken.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(HERE, 'experiments', 'covalentformer', 'v9_3_1', 'external',
                      'test_candidate_edition_determinism.py')


def test_candidate_edition_determinism_suite_runs():
    """Run the owning workstream's determinism tests as part of this suite.

    Delegated rather than reimplemented: a second copy of these assertions is a
    second place for them to drift, which is the defect class this whole patch
    exists to fix.
    """
    assert os.path.exists(TARGET), (
        'the candidate-edition determinism test is missing from %s -- it is the only '
        'thing asserting that the edition\'s hash is a stable identity' % TARGET)
    proc = subprocess.run([sys.executable, '-m', 'pytest', TARGET, '-q',
                           '-p', 'no:cacheprovider'],
                          capture_output=True, text=True, cwd=HERE)
    assert proc.returncode == 0, (
        'candidate-edition determinism FAILED. The edition\'s sha256 is quoted at '
        'dispatch to verify an external extractor holds our document; if regeneration '
        'is not byte-stable that check is meaningless and tampering is undetectable.\n'
        '--- stdout ---\n%s\n--- stderr ---\n%s' % (proc.stdout[-4000:], proc.stderr[-2000:]))
