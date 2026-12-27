"""The source fingerprint's SCOPE is part of its result, so it is tested.

`code_sha256` used to walk `os.listdir(here)` -- NON-RECURSIVE -- covering 18 files and
silently excluding the 11 under `sarsmith_model/data/`, `preflight.py` among them. A change
to the peptide backbone rule left the fingerprint UNMOVED, so it would have reported "same
code" truthfully about a tree that had changed. Found by a second party counting 18 against
29 on a deployed revision and asking which scope the hash covered.

These tests exist because the defect is INVISIBLE from the hash itself: a fingerprint that
omits a file returns a perfectly well-formed value.
"""
import os

from sarsmith_model.cli import _source_fingerprint


class _Args:
    records = monitor = queries = connectivity_json = None


def test_fingerprint_covers_the_data_SUBPACKAGE_not_just_the_top_level():
    fp = _source_fingerprint(_Args())
    files = fp['code_files_sha256']
    top = [k for k in files if '/' not in k and os.sep not in k]
    nested = [k for k in files if '/' in k or os.sep in k]
    assert top, 'no top-level modules in the fingerprint at all'
    # THE REGRESSION THIS FILE EXISTS FOR
    assert nested, ('the fingerprint covers only the top level -- a change under data/ would '
                    'leave code_sha256 unmoved and report "same code" about a changed tree')
    assert any(k.replace(os.sep, '/').startswith('data/') for k in nested), sorted(nested)[:5]
    # preflight.py carries the peptide backbone rule and MUST be inside the fingerprint
    assert any(k.replace(os.sep, '/') == 'data/preflight.py' for k in files), \
        'preflight.py, which carries the peptide rule, is outside the fingerprint'


def test_a_change_under_data_MOVES_the_hash():
    """Non-vacuity: the scope assertion above is worthless if the hash ignores the bytes."""
    import hashlib

    fp = _source_fingerprint(_Args())
    files = dict(fp['code_files_sha256'])
    baseline = fp['code_sha256']

    def rollup(d):
        dg = hashlib.sha256()
        for k in sorted(d):
            dg.update(('%s=%s;' % (k.replace(os.sep, '/'), d[k])).encode())
        return dg.hexdigest()[:16]

    assert rollup(files) == baseline, 'the published recipe does not reproduce code_sha256'
    key = [k for k in files if k.replace(os.sep, '/') == 'data/preflight.py'][0]
    files[key] = '0' * 16                       # perturb ONE nested file
    assert rollup(files) != baseline, \
        'perturbing data/preflight.py did not move the rollup -- the scope test is vacuous'


def test_the_recipe_and_scope_are_PUBLISHED_so_a_second_party_can_reproduce_it():
    """A rollup computed a different way is not a comparable instrument.

    Two owners computed 8d2b995e4a73b57f and 3f38daf6893deee1 over identical files; the
    disagreement was entirely in the joining method. Publishing the recipe is what makes the
    rollup cross-checkable instead of something to discard in favour of a per-file join.
    """
    fp = _source_fingerprint(_Args())
    assert 'code_sha256_recipe' in fp and fp['code_sha256_recipe']
    assert 'code_sha256_scope' in fp
    assert 'recursive' in fp['code_sha256_scope'].lower()
    assert 'sorted' in fp['code_sha256_recipe']


def test_AppleDouble_sidecars_cannot_enter_the_fingerprint():
    """`._trainer.py` ends with '.py'. On a macOS-deployed tree it would be hashed IN."""
    fp = _source_fingerprint(_Args())
    bad = [k for k in fp['code_files_sha256'] if os.path.basename(k).startswith('._')]
    assert not bad, bad
