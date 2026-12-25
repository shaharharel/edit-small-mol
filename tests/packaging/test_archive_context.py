"""The three cases the declaration-keyed skip has to get right, plus the two it must not.

The construction is only worth one implementation if that implementation is pinned on
the case that distinguishes it: a skip keyed on the filesystem looks identical to this
one until the input is present-but-empty, at which point the first swallows a real
defect and this one does not.
"""
import importlib.util
import json
import os

# Loaded BY PATH, not as packaging.archive_context: `packaging` is also an installed
# PyPI distribution (setuptools vendors it), and it wins the import. Our directory has
# no __init__.py, so the dotted form resolves to that library and raises
# ModuleNotFoundError naming OUR module -- an error message that points at the file
# that exists rather than at the name collision that caused it.
_SPEC = importlib.util.spec_from_file_location(
    '_sarsmith_archive_context',
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.realpath(__file__)))), 'packaging', 'archive_context.py'))
_AC = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AC)
excluded_dirs, skip_reason, unverified_here = (
    _AC.excluded_dirs, _AC.skip_reason, _AC.unverified_here)


def _archive(tmp_path, excluded):
    (tmp_path / 'PROVENANCE.json').write_text(
        json.dumps({'archive': 'x', 'excluded_top_level_dirs': excluded}),
        encoding='utf-8')
    (tmp_path / 'tests').mkdir()
    return tmp_path


def test_absent_under_a_declared_exclusion_is_skippable(tmp_path):
    _archive(tmp_path, ['data'])
    why = skip_reason(str(tmp_path / 'data' / 'panels' / 'inputs.jsonl'))
    assert why is not None
    assert 'declares data/ excluded' in why
    assert 'NOT that the file is empty' in why


def test_absent_without_a_declaration_is_a_failure_not_a_skip(tmp_path):
    """The archive does not say it dropped this, so its absence is the archive's bug."""
    _archive(tmp_path, ['experiments'])
    assert skip_reason(str(tmp_path / 'data' / 'panels' / 'inputs.jsonl')) is None


def test_a_present_file_under_a_declared_exclusion_is_still_evaluated(tmp_path):
    """The declaration buys a skip for an absence, never a pass for content.

    This is the case that separates the construction from a filesystem-keyed skip. A
    present-but-empty input returns None here, so the caller proceeds to its assertions
    and fails on the content -- which is the defect that makes a leakage canary vacuous
    rather than merely unrun.
    """
    p = _archive(tmp_path, ['data'])
    (p / 'data').mkdir()
    (p / 'data' / 'inputs.jsonl').write_text('', encoding='utf-8')   # present, empty
    assert skip_reason(str(p / 'data' / 'inputs.jsonl')) is None


def test_no_provenance_at_all_means_no_skip(tmp_path):
    """A live checkout declares nothing, so nothing is excused."""
    (tmp_path / 'data').mkdir()
    assert excluded_dirs(str(tmp_path)) is None
    assert skip_reason(str(tmp_path / 'data' / 'x.jsonl')) is None


def test_an_archive_missing_the_field_is_not_an_archive_excluding_nothing(tmp_path):
    """None, not (): otherwise every absent input becomes a FAIL with a confident reason.

    That is the accusation-from-a-file-I-did-not-find shape, which this verifier
    committed against two named methods earlier today.
    """
    (tmp_path / 'PROVENANCE.json').write_text(json.dumps({'archive': 'x'}),
                                              encoding='utf-8')
    assert excluded_dirs(str(tmp_path)) is None


def test_a_disclosure_must_name_where_it_was_verified(tmp_path):
    assert 'verified in build-7' in unverified_here('paper-id leakage', 'build-7')
    try:
        unverified_here('paper-id leakage', '')
    except ValueError as exc:
        assert 'absence, not a disclosure' in str(exc)
    else:                                                  # pragma: no cover
        raise AssertionError('a disclosure with no pointer was accepted')


def test_the_root_is_found_by_looking_not_by_counting(tmp_path):
    """Counting levels is what put a test root at <archive>/tests when tests moved."""
    p = _archive(tmp_path, ['data'])
    deep = p / 'tests' / 'optional' / 'nested'
    deep.mkdir(parents=True)
    why = skip_reason(str(p / 'data' / 'x.jsonl'), start=str(deep))
    assert why is not None and 'declares data/ excluded' in why
