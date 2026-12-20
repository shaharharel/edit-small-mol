#!/usr/bin/env python3
"""The shipped tools must be the SAME PROGRAM as the repo source, and the sanitiser must not touch
chemistry.

This is the companion to `test_v9_3_1_shipped_tool_sanitisation.py`, which asserts that the shipped
tools carry no internal identifier. That direction is necessary and not sufficient: a sanitiser that
removed every identifier by also rewriting the checker's logic would pass it and would be far worse
than the leak, because it would change the measurement we grade submissions with, invisibly, in a
file nobody re-reads 1,500 lines of after a de-identification pass.

So this file asserts the other direction, for the comment-and-docstring sanitiser that the bundle
build is wired to (`sanitise_shipped_tool.py`):

  1. PROGRAM IDENTITY. Repo source and shipped copy are parsed, every docstring is normalised to one
     placeholder, and `ast.dump` of the two trees must be equal -- then their compiled code objects
     must agree on bytecode AND constants. A comment is not in the AST at all, so this asserts what
     byte-identity was a proxy for (the candidate runs the program we grade with) without shipping
     our provenance to get it.
  2. CALIBRATION. Every chemical spelling below passes through untouched. A first-draft finding-id
     pattern `A-\\d+` matched `A-198401`, a genuine Abbott compound code printed in one of the
     papers; and a whole-file approach rewrote the live regex `r'[\\x01-\\x08]'` into something that
     does not compile. Renaming a molecule, or editing a live pattern, is the exact fault this
     release exists to eliminate.
  3. THE PINNED RESIDUE. A reference inside a live string literal is part of the program and cannot
     be rewritten without breaking (1), so each one is pinned with a reason. A NEW one has had no
     ruling and fails here rather than arriving by default.

Run directly, or under pytest:
    python3 tests/test_v9_3_1_shipped_tool_program_identity.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
EXTERNAL = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/external')
BUILDER = os.path.join(EXTERNAL, 'make_candidate_bundle.py')
BUNDLE = os.path.join(REPO, 'data/v9_3_1_external/candidate_bundle')

sys.path.insert(0, EXTERNAL)
from sanitise_shipped_tool import (  # noqa: E402
    DETECTORS, assert_functional_identity, code_only, prose_only, sanitise_source,
    sanitise_text, scan)
import make_candidate_bundle as mcb  # noqa: E402

TOOLS = [(rel, os.path.join(REPO, src))
         for rel, src, _role, kind in mcb.SHIPPABLE if kind == 'tool']


def _text(path: str) -> str:
    with open(path, encoding='utf-8') as fh:
        return fh.read()


# ---- 1. program identity -----------------------------------------------------------------------

@pytest.mark.parametrize('rel,src', TOOLS)
def test_sanitising_does_not_change_the_program(rel, src):
    repo_src = _text(src)
    exceptions = mcb.TOOL_STRING_EXCEPTIONS.get(rel, ())
    shipped, _ = sanitise_source(repo_src, current_version=mcb.CURRENT_VERSION,
                                string_exceptions=exceptions)
    assert_functional_identity(repo_src, shipped, rel, exceptions)


@pytest.mark.parametrize('rel,_src', TOOLS)
def test_the_bundle_on_disk_is_the_same_program(rel, _src):
    path = os.path.join(BUNDLE, rel)
    if not os.path.isfile(path):
        pytest.skip('no bundle built at %s' % os.path.relpath(BUNDLE, REPO))
    src = dict((r, s) for r, s, _role, _k in mcb.SHIPPABLE)[rel]
    assert_functional_identity(_text(os.path.join(REPO, src)), _text(path), rel,
                              mcb.TOOL_STRING_EXCEPTIONS.get(rel, ()))


@pytest.mark.parametrize('rel,src', TOOLS)
def test_the_sanitised_tool_still_imports(rel, src):
    """Compiling is not running: a docstring rewrite that broke a quote would compile, then die."""
    with tempfile.TemporaryDirectory() as tmp:
        for r, s, _role, kind in mcb.SHIPPABLE:
            if kind == 'tool':
                text, _ = sanitise_source(
                    _text(os.path.join(REPO, s)), current_version=mcb.CURRENT_VERSION,
                    string_exceptions=mcb.TOOL_STRING_EXCEPTIONS.get(r, ()))
                with open(os.path.join(tmp, os.path.basename(r)), 'w', encoding='utf-8') as fh:
                    fh.write(text)
        r = subprocess.run(
            [sys.executable, '-c',
             'import importlib.util,sys;'
             'spec=importlib.util.spec_from_file_location("m",%r);'
             'm=importlib.util.module_from_spec(spec);sys.modules["m"]=m;spec.loader.exec_module(m)'
             % os.path.join(tmp, os.path.basename(rel))],
            capture_output=True, text=True, cwd=tmp)
        assert r.returncode == 0, 'the sanitised %s does not import: %s' % (rel, r.stderr[-600:])


def test_an_altered_program_is_caught():
    """The proof that the proof works."""
    good = 'def f(x):\n    """Doc."""\n    return x + 1\n'
    bad = 'def f(x):\n    """Doc."""\n    return x + 2\n'
    assert_functional_identity(good, good, 'control')
    with pytest.raises(AssertionError, match='DIVERGENCE'):
        assert_functional_identity(good, bad, 'mutant')


def test_a_rewritten_live_string_is_caught():
    """The specific mistake this design could make: reaching into a message the checker PRINTS."""
    good = 'def f():\n    """D."""\n    return "doc_57816 carries both cases"\n'
    bad = 'def f():\n    """D."""\n    return "one audited paper carries both cases"\n'
    with pytest.raises(AssertionError, match='DIVERGENCE'):
        assert_functional_identity(good, bad, 'mutant')


def test_the_code_signature_itself_is_not_vacuous():
    """The bytecode check is defence in depth behind the AST dump, so nothing else would notice if
    it silently compared nothing. A mutation that made `_code_signature` return a constant passed
    every other test in this file -- so it is asserted here directly."""
    import ast as _ast
    from sanitise_shipped_tool import _code_signature

    def sig(src):
        return _code_signature(compile(_ast.parse(src), '<t>', 'exec'))

    assert sig('def f(x):\n    return x + 1\n') == sig('def f(x):\n    return x + 1\n')
    # A different constant, a different operator, a different name, a different arity: each must
    # change the signature, or the comparison is not comparing the program.
    base = 'def f(x):\n    return x + 1\n'
    for other in ('def f(x):\n    return x + 2\n',
                  'def f(x):\n    return x - 1\n',
                  'def g(x):\n    return x + 1\n',
                  'def f(x, y):\n    return x + 1\n',
                  'def f(x):\n    return bar(x) + 1\n'):
        assert sig(base) != sig(other), 'the code signature does not distinguish %r' % other
    # And it must see INSIDE a nested function, which is why it recurses through co_consts.
    n1 = 'def outer():\n    def inner():\n        return 1\n    return inner\n'
    n2 = 'def outer():\n    def inner():\n        return 2\n    return inner\n'
    assert sig(n1) != sig(n2), 'the code signature does not recurse into a nested function'
    # But a pure position shift must NOT change it, which is the whole reason it is not `==`.
    p1 = 'def f():\n    return "a"\n'
    p2 = '# a comment that shifts every line below it\ndef f():\n    return "a"\n'
    assert sig(p1) == sig(p2), 'the code signature is sensitive to position; comments move lines'


def test_a_docstring_rewrite_is_permitted():
    a = 'def f():\n    """Found on doc_17246."""\n    return 1\n'
    b = 'def f():\n    """Found on one audited paper."""\n    return 1\n'
    assert_functional_identity(a, b, 'docstring')


# ---- 2. calibration ------------------------------------------------------------------------------

MUST_PASS_THROUGH = [
    ('A-198401',                      'genuine Abbott compound code; a first-draft `A-\\d+` bit it'),
    ('A-192621',                      'another compound code of that shape'),
    ('compound A-7 in the series',     'short compound code, indistinguishable from a finding id'),
    ('4.1e-4 is 4.1x10^-4',            'scientific notation; `x10` is reader-id shaped'),
    ('ranges 7-11, 16-23, (5m-5p)',    'compound ranges'),
    ('see the 18m -> 18p pair',        'compound pair'),
    ('pair 5 -> 6 had to be dropped',  'bare compound numbers'),
    ('IC50 = 0.34 mM',                 'a potency value'),
    ('GI50 and pIC50 at 1e-9 M',       'endpoint names'),
    ('U+2212 MINUS SIGN, U+223C',      'unicode codepoints'),
    ('Putrescine alpha-CH2F',          'substituent name'),
    ('the `a-CH2F` row stub',          'substituent adjacent to the reader-id shape'),
    ('Phe-Leu-Phe-NHOH',               'peptide name'),
    (r"r'[\x01-\x08\x0b]' pattern",    'LIVE control-character regex: the whole-file failure case'),
    (r'`[\x00-\x08\x0b\x0c]` class',   'the checker\'s own escape class'),
    ('Table 1 gives 17c and 15c',      'compound labels'),
    ('the D1, D2 and D3 receptors',     'dopamine receptor subtypes -- single digit, so the '
                                        'two-digit defect-code bound cannot reach them'),
    ('a D4 antagonist',                 'receptor subtype'),
    ('the C1-C4 alkyl range',           'an alkyl range: the case-code bound rejects a trailing '
                                        'alphanumeric'),
    ('substituents C1-H2 and C2-H3',    'positions with counts, not case codes'),
    ('the C3-A fragment',               'C3 is not an internal case-code prefix (only C1/C2 are)'),
    ('doc_12345 is the schema example', 'the schema placeholder external packets use'),
    ("(`norm` is main()'s `_norm`.)",  'a real empty paren pair in a code reference'),
]


@pytest.mark.parametrize('text,why', MUST_PASS_THROUGH)
def test_calibration_lets_chemistry_and_live_patterns_through(text, why):
    assert sanitise_text(text, mcb.CURRENT_VERSION) == text, (
        'the sanitiser rewrote %r, which is %s.' % (text, why))


MUST_BE_REWRITTEN = [
    ('doc_17246 recorded it unchanged',    'doc_17246'),
    ('524 hard errors on x12/doc_13344',   'doc_13344'),
    ('in doc_76255/e3/p7 the extractor',   '/e3/p7'),
    ("x03's doc_113700 range",             'doc_113700'),
    ('F-R47 (v9.3.1): the placement',      'F-R47'),
    ('tests/test_v9_3_1_checker.py fires', 'tests/test'),
    ('workstream B owns it',               'workstream'),
    ('fault group (a06, 15 records)',      'a06'),
    ('a08 found the same instability',     'a08'),
    ('F-R46 (C2-F, v9.3.1) did not hold',  'C2-F'),
    ('the C1-H honest form',               'C1-H'),
    ('D47 assays 10+11 together',          'D47'),
    ('D42.1a removed only a hyphen',       'D42.1a'),
]


@pytest.mark.parametrize('text,token', MUST_BE_REWRITTEN)
def test_calibration_catches_internal_references(text, token):
    out = sanitise_text(text, mcb.CURRENT_VERSION)
    assert token not in out and out != text, 'left %r in %r -> %r' % (token, text, out)


def test_detectors_are_not_vacuous():
    assert len(DETECTORS) >= 8
    found = scan('doc_17246 /e3/p7 F-R47 a06 workstream data/v9_3_run v9.3.1 A-39')
    for want in ('internal paper identifier', 'internal record coordinate',
                 'internal finding identifier', 'internal reader identifier',
                 'workstream name', 'repository path', 'internal version number'):
        assert want in found, 'the detector for %r no longer fires' % want


@pytest.mark.parametrize('rel,src', TOOLS)
def test_the_repo_source_still_carries_its_provenance(rel, src):
    """The control: if the repo source were clean, every assertion here would pass vacuously."""
    assert scan(prose_only(_text(src))), (
        '%s carries no internal reference, so these tests prove nothing. The provenance must stay '
        'in the repo source -- it is how a finding is traced to the record it was found on.'
        % os.path.relpath(src, REPO))


# ---- 3. the pinned live-string residue ------------------------------------------------------------

@pytest.mark.parametrize('rel,src', TOOLS)
def test_live_code_residue_does_not_grow(rel, src):
    shipped, _ = sanitise_source(_text(src), current_version=mcb.CURRENT_VERSION,
                                string_exceptions=mcb.TOOL_STRING_EXCEPTIONS.get(rel, ()))
    pinned = mcb.TOOL_CODE_RESIDUE.get(rel, {})
    for what, hits in sorted(scan(code_only(shipped)).items()):
        unpinned = sorted(set(hits) - set(pinned.get(what, ())))
        assert not unpinned, (
            '%s carries %s inside a live string literal not pinned in TOOL_CODE_RESIDUE: %r. Either '
            'fix it in the repo source or have it pinned with a reason.' % (rel, what, unpinned))


def test_the_cohort_paper_in_live_code_stays_flagged():
    rel = 'tools/check_my_submission.py'
    if 'doc_57816' not in mcb.TOOL_CODE_RESIDUE.get(rel, {}).get('internal paper identifier', ()):
        return  # fixed in the repo source: the right outcome, nothing left to flag
    assert rel in mcb.RESIDUE_NEEDS_RULING, (
        'doc_57816 is pinned but not in RESIDUE_NEEDS_RULING. It names a confirmation-cohort paper '
        'and the checker prints it to the extractor; it must not become silent.')


def test_clause_10_reads_the_whole_confirmation_cohort():
    """It used to read COHORT_FRESH_25.json alone -- 25 of 50 -- and every cohort paper the tools
    named sat in the other half, so the clause saw none of them."""
    ids, _dois, problem = mcb.holdout_identifiers()
    assert problem is None, problem
    assert len(ids) >= 50, ('clause 10 asserts against %d cohort papers; a guard that reads half the '
                            'holdout list asserts half the property.' % len(ids))


# ---- 4. the guard fires on the real build path -----------------------------------------------------

def test_the_build_refuses_a_tool_whose_comment_carries_an_internal_id():
    with tempfile.TemporaryDirectory() as tmp:
        leaky = os.path.join(tmp, 'leaky.py')
        with open(leaky, 'w', encoding='utf-8') as fh:
            fh.write('# doc_99999/e1/p1 was wrong, x07 found it\n'
                     + _text(os.path.join(REPO,
                                          'experiments/covalentformer/v9_3_1/check_my_submission.py')))
        out = os.path.join(tmp, 'bundle')
        r = subprocess.run([sys.executable, BUILDER, '--out', out,
                            '--plant', 'tools/check_my_submission.py=%s' % leaky],
                           capture_output=True, text=True, cwd=REPO)
        assert r.returncode != 0, 'the build accepted a tool carrying an internal paper id'
        assert not os.path.isdir(out), 'a refused build still wrote a bundle'
        assert not os.path.isdir(out + '.staging'), 'a refused build left its staging area'


def test_the_build_refuses_a_tool_whose_program_was_altered():
    """A plant that changes the CODE and carries no internal reference at all."""
    with tempfile.TemporaryDirectory() as tmp:
        text = _text(os.path.join(REPO, 'experiments/covalentformer/v9_3_1/outcome_semantics.py'))
        mutated, _ = sanitise_source(
            text, current_version=mcb.CURRENT_VERSION,
            string_exceptions=mcb.TOOL_STRING_EXCEPTIONS.get('tools/outcome_semantics.py', ()))
        mutated = mutated.replace('from __future__ import annotations',
                                  'from __future__ import annotations\n_INJECTED = 1', 1)
        plant = os.path.join(tmp, 'mutated.py')
        with open(plant, 'w', encoding='utf-8') as fh:
            fh.write(mutated)
        out = os.path.join(tmp, 'bundle')
        r = subprocess.run([sys.executable, BUILDER, '--out', out,
                            '--plant', 'tools/outcome_semantics.py=%s' % plant],
                           capture_output=True, text=True, cwd=REPO)
        assert r.returncode != 0, 'the build accepted a tool that is not the same program'
        assert 'DIVERGENCE' in r.stderr, r.stderr[-600:]
        assert not os.path.isdir(out)


def test_a_clean_build_still_succeeds():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'bundle')
        r = subprocess.run([sys.executable, BUILDER, '--out', out],
                           capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stderr[-800:]
        for rel, _src in TOOLS:
            assert os.path.isfile(os.path.join(out, rel))
            assert not scan(prose_only(_text(os.path.join(out, rel))))


def test_no_shipped_tool_cites_a_confirmation_cohort_paper():
    """The defect, at its worst point. `doc_57816` was printed to the extractor by the
    assignment_by_order warning AND is a cohort paper; it is now rewritten by a declared exception."""
    cohort, _dois, problem = mcb.holdout_identifiers()
    assert problem is None, problem
    for rel, src in TOOLS:
        shipped, _ = sanitise_source(_text(src), current_version=mcb.CURRENT_VERSION,
                                     string_exceptions=mcb.TOOL_STRING_EXCEPTIONS.get(rel, ()))
        import re as _re
        cited = sorted(set(_re.findall(r'doc_\d+', shipped)) & cohort)
        assert not cited, '%s still cites confirmation-cohort papers: %r' % (rel, cited)


def test_nothing_is_pinned_that_names_a_cohort_paper():
    cohort, _dois, _p = mcb.holdout_identifiers()
    for rel, refs in mcb.TOOL_CODE_RESIDUE.items():
        pinned = set(refs.get('internal paper identifier', ()))
        assert not (pinned & cohort), (
            '%s pins a confirmation-cohort paper in live code: %r. That is the defect class, not an '
            'exemption.' % (rel, sorted(pinned & cohort)))


# ---- 5. the declared string exception ---------------------------------------------------------

def test_the_declared_exception_actually_applies():
    """A silent no-op would report success and ship the identifier."""
    for rel, excs in mcb.TOOL_STRING_EXCEPTIONS.items():
        src = dict((r, s) for r, s, _role, _k in mcb.SHIPPABLE)[rel]
        repo_src = _text(os.path.join(REPO, src))
        for old_frag, new_frag in excs:
            assert repo_src.count(old_frag) == 1, (
                'the declared exception for %s does not match its repo source exactly once; it would '
                'silently do nothing.' % rel)
            assert new_frag not in repo_src


def test_an_undeclared_string_change_is_still_caught():
    """The exception must buy a hole exactly the shape of the string it names, and no wider."""
    good = ('def f():\n    """D."""\n'
            '    a = "doc_57816 carries both cases"\n'
            '    b = "doc_99999 is a different message"\n'
            '    return a, b\n')
    bad = good.replace('"doc_99999 is a different message"', '"one audited paper is different"')
    exc = (("'doc_57816 carries both cases'", "'one audited paper carries both cases'"),)
    rewritten = good.replace('doc_57816 carries both cases', 'one audited paper carries both cases')
    assert_functional_identity(good, rewritten, 'declared', exc)      # the declared one passes
    with pytest.raises(AssertionError, match='DIVERGENCE'):
        assert_functional_identity(good, bad, 'undeclared', exc)      # a second one does not


def test_a_mismatched_exception_is_a_refusal():
    src = ('def f():\n    """D."""\n'
           '    return "nothing to replace here"\n')
    with pytest.raises(AssertionError, match='expected exactly 1'):
        sanitise_source(src, '9.3.1', string_exceptions=(("'absent fragment'", "'x'"),))


def test_the_findings_replay_is_wired_and_agrees():
    """The second, independent check: same codes, severities and locations over every submission."""
    with tempfile.TemporaryDirectory() as tmp:
        tools = os.path.join(tmp, 'tools')
        os.makedirs(tools)
        for rel, s_rel, _role, kind in mcb.SHIPPABLE:
            if kind == 'tool':
                text, _ = sanitise_source(
                    _text(os.path.join(REPO, s_rel)), current_version=mcb.CURRENT_VERSION,
                    string_exceptions=mcb.TOOL_STRING_EXCEPTIONS.get(rel, ()))
                with open(os.path.join(tools, os.path.basename(rel)), 'w', encoding='utf-8') as fh:
                    fh.write(text)
        passed, detail = mcb.findings_replay(tools)
        if passed is None:
            pytest.skip('submission corpus unavailable: %s' % detail)
        assert passed, 'the findings replay disagrees: %s' % detail


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
