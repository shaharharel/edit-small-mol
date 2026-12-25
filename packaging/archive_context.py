"""One implementation of the declaration-keyed skip, so two owners do not write two.

The baselines owner's ruling, as a function rather than as a paragraph each of us
implements separately. Seven tests in the clean-extraction run read files under
directories the archive deliberately excludes, so the gate could not go green by
construction; the ruling is that such a test SKIPS -- but only against a positive
declaration from the archive, and never against the filesystem.

Why not the filesystem: at most assertion sites an absent file and a present-but-empty
file fail identically, measured. A skip keyed on the read result therefore swallows a
present-but-empty input, which is a real defect and precisely the one that makes a
leakage canary vacuous rather than passing. So: gate on declaration, evaluate on
content.

    declared excluded + absent      -> SKIP, with the declaration as the reason
    not declared + absent           -> FAIL, it should have been here
    present and wrong, either way   -> FAIL, the skip never reached the read

This lives in one place because two owners implementing the same construction is how
``_prd`` and ``preds_p`` came to be two spellings of one path that disagreed in exactly
the substitution case, and how a hand-written exclusion list becomes wrong one build
later. The declaration itself is measured by ``declare_exclusions`` in
``stage_archives.sh`` -- the repository's own top level diffed against the staged tree,
never retyped.
"""
import json
import os

# IMPORT THIS BY PATH, not as packaging.archive_context. packaging is also an
# installed PyPI distribution and it wins the import; this directory has no
# __init__.py, so the dotted form raises ModuleNotFoundError NAMING THIS MODULE -- an
# error that points at the file that exists rather than at the collision that caused
# it. See tests/packaging/test_archive_context.py for the four-line loader.

PROVENANCE = 'PROVENANCE.json'


def _find_provenance(start):
    """Walk up from a path looking for the archive's own PROVENANCE.json.

    Walking up rather than counting levels: counting two directories up is what put the
    baselines owner's root at <archive>/tests when the archive relocated their tests one
    level deeper, and it is the same arithmetic as a gate sentinel that stopped one level
    short of a planted path. Both were the same day. Look for the thing, do not count.
    """
    here = os.path.abspath(start)
    if os.path.isfile(here):
        here = os.path.dirname(here)
    while True:
        cand = os.path.join(here, PROVENANCE)
        if os.path.isfile(cand):
            return cand
        parent = os.path.dirname(here)
        if parent == here:
            return None
        here = parent


def excluded_dirs(start):
    """The archive's declared top-level exclusions, or None when there is no archive.

    None and () are different answers and the caller must not conflate them: None means
    'this is not an extracted archive, so nothing is declared' -- the live checkout --
    while () means 'an archive that declares it excludes nothing'. In the first case a
    missing file is a plain failure; in the second it is also a failure, but for a
    reason worth a different sentence.
    """
    prov = _find_provenance(start)
    if prov is None:
        return None
    try:
        with open(prov, encoding='utf-8') as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    got = data.get('excluded_top_level_dirs')
    if not isinstance(got, list):
        # An archive without the field is not an archive that excludes nothing. Saying
        # () here would turn every absent input into a FAIL with a confident reason,
        # which is the accusation-from-a-file-I-did-not-find shape.
        return None
    return tuple(str(g) for g in got)


def skip_reason(path, start=None):
    """Why `path` may be absent, or None when its absence is a real failure.

    `path` is interpreted relative to the archive or repository root that holds
    PROVENANCE.json. Returns a string to hand to pytest.skip, or None.
    """
    root_file = _find_provenance(start or path)
    if root_file is None:
        return None
    root = os.path.dirname(root_file)
    rel = os.path.relpath(os.path.abspath(path), root)
    if rel.startswith(os.pardir):
        return None
    top = rel.split(os.sep)[0]
    declared = excluded_dirs(root)
    if declared is None or top not in declared:
        return None
    if os.path.exists(path):
        # Declared excluded and present anyway: evaluate it. The declaration buys a
        # skip for an absence, never a pass for content.
        return None
    return ('%s is absent because this archive declares %s/ excluded '
            '(PROVENANCE.json: excluded_top_level_dirs). That is a statement about '
            'packaging, NOT that the file is empty, unused, or that the guarantee it '
            'supports does not hold.' % (rel, top))


def unverified_here(guarantee, verified_in):
    """For a guarantee a data-free archive cannot measure: a disclosure, not a skip.

    A leakage check that skips when its input is missing is indistinguishable from one
    that passes, to the same reader who has been skipping a printed SKIPPED line for
    however long it has been printing. So the guarantee records that it is unverified
    HERE and points at the build where it was verified, carrying that build's identity.
    A skip that points at its own evidence elsewhere is a disclosure; a skip that points
    nowhere is an absence with better manners.
    """
    if not verified_in:
        raise ValueError('unverified_here requires the build where it WAS verified; '
                         'without it this is an absence, not a disclosure')
    return ('%s is NOT VERIFIED IN THIS ARCHIVE: the input it reads is excluded here. '
            'It was verified in %s.' % (guarantee, verified_in))
