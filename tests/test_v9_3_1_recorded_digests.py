"""Every RECORDED digest must equal the LIVE artifact it claims to describe.

This closes a gap that was found by reading, not by testing, and it corrects a claim I had been
repeating: that the enumerated-vocabulary block was "asserted in two independent places". It was
not. It was RECORDED in two places and asserted in neither:

    VERSION_MANIFEST.json      artifacts.rules_enum_block.sha256  = 3232026cf7dfd340...
    CANDIDATE_EDITION.provenance.json  enum_block_sha256          = fe6685c98bbab42c...

Those two disagree WITH EACH OTHER, and at the time of writing neither matched the live block. The
provenance file was already a revision behind before the vocabulary legitimately changed, and
nothing noticed, because no test in this suite referenced either digest.

What WAS genuinely asserted is a different and narrower property: `make_candidate_edition.py`
refuses to write unless the enum block in its OUTPUT is byte-identical to the block in its SOURCE.
That is real and it caught bugs. But it compares the edition against the contract; it never
compares a stored digest against anything. A recorded hash that nothing verifies is not evidence,
it is a comment that looks like evidence -- which is worse, because it is quoted in reports as
though a machine had checked it. I quoted it that way.

The hash exists so that a vocabulary change is VISIBLE. A change is only visible if something
compares. This file is that something.

The hashing function is imported from the generator rather than reimplemented. A second copy of a
hash rule is a second place for it to drift, which is the defect class this whole patch exists to
close -- the same reason the checker imports `outcome_semantics` instead of restating it, and the
reason `identity_policy.check_values_before_provenance` was reused rather than rewritten.
"""
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(HERE, 'experiments', 'covalentformer', 'v9_3_1', 'external')
CONTRACT = os.path.join(HERE, 'experiments', 'covalentformer', 'v9_3_1', 'CONTRACT.md')
MANIFEST = os.path.join(HERE, 'data', 'v9_3_1_external', 'VERSION_MANIFEST.json')
PROVENANCE = os.path.join(HERE, 'data', 'v9_3_1_external', 'CANDIDATE_EDITION.provenance.json')


def _gen():
    """Import the generator, so its ENUM_BLOCK pattern and sha256_text are the ones used here."""
    path = os.path.join(EXT, 'make_candidate_edition.py')
    spec = importlib.util.spec_from_file_location('mce_for_tests', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _live_enum_sha():
    g = _gen()
    src = open(CONTRACT, encoding='utf-8').read()
    m = g.ENUM_BLOCK.search(src)
    assert m, 'the contract has no ENUMS:BEGIN/END block -- the digest describes nothing'
    return g.sha256_text(m.group(1)), m.group(1)


def test_the_contract_has_a_findable_enum_block():
    sha, body = _live_enum_sha()
    assert len(sha) == 64
    assert 'observed_direction_basis' in body, 'the block is findable but does not hold the vocabulary'


@pytest.mark.parametrize('path,key', [
    (MANIFEST, 'rules_enum_block'),
    (PROVENANCE, 'enum_block_sha256'),
])
def test_every_recorded_enum_digest_equals_the_live_block(path, key):
    """A stored digest that nothing compares is a comment that looks like evidence."""
    if not os.path.exists(path):
        pytest.skip('%s is not built in this tree; it is regenerated at freeze' % os.path.basename(path))
    live, _ = _live_enum_sha()
    blob = json.load(open(path, encoding='utf-8'))

    found = []

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == key:
                    found.append(v)
                walk(v)
        elif isinstance(d, list):
            for v in d:
                walk(v)

    walk(blob)
    assert found, 'no %r recorded in %s' % (key, os.path.basename(path))
    for entry in found:
        recorded = entry['sha256'] if isinstance(entry, dict) else entry
        assert recorded == live, (
            'STALE RECORDED DIGEST in %s.\n  %s records %s\n  the live contract block is %s\n'
            'Regenerate it. A recorded hash that disagrees with the artifact it names is worse '
            'than no hash: it is quoted in reports as though a machine had verified it.'
            % (os.path.basename(path), key, recorded[:16], live[:16]))


def test_the_recorded_field_count_matches_the_block():
    """The manifest also records n_fields; a count that drifts from the block is the same defect."""
    if not os.path.exists(MANIFEST):
        pytest.skip('manifest is regenerated at freeze')
    _, body = _live_enum_sha()
    n_live = len([l for l in body.splitlines() if ':' in l and not l.strip().startswith('#')])
    blob = json.load(open(MANIFEST, encoding='utf-8'))

    rec = []

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == 'rules_enum_block' and isinstance(v, dict) and 'n_fields' in v:
                    rec.append(v['n_fields'])
                walk(v)
        elif isinstance(d, list):
            for v in d:
                walk(v)

    walk(blob)
    for n in rec:
        assert n == n_live, (
            'the manifest records n_fields=%d; the live block declares %d fields' % (n, n_live))
