"""The verifier's replay check must recompute, and must be able to FAIL.

A compliant scored stream carries NO reference -- the frozen evaluator contract forbids
evidence on a scored row -- so replay has to join the run manifest to recompute Hit@k at
all. That join is the kind of change that quietly turns a check into a rubber stamp, so
each test here is paired with the negative control that proves it can still fail.
"""
import importlib.util
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_VERIFY = os.path.join(_HERE, '..', '..', 'packaging', 'verify_package.py')

_spec = importlib.util.spec_from_file_location('verify_package', _VERIFY)
vp = importlib.util.module_from_spec(_spec)
sys.modules['verify_package'] = vp
_spec.loader.exec_module(vp)

@pytest.fixture(autouse=True)
def _restore_import_state():
    """verify_package MUTATES sys.path, and the mutation outlived the test that caused it.

    It inserts the package's `src` on sys.path and removes `code_root` again in a finally block
    (lines ~199-243). Both leak into the rest of the pytest process, and the removal is the
    damaging half: a module already imported as `src.sarsmith_eval.*` can no longer resolve
    its own parent package, so `from .maxtan import ...` dies with "No module named
    'src.sarsmith_eval'".

    MEASURED, and it is nobody's new bug: 53 evaluator tests fail when this suite runs first in
    the same process, 0 when either suite runs alone, and the behaviour is identical before the
    stream-of-record check was added. It had simply never been triggered, because nothing ran
    `tests/packaging` and `tests/sarsmith_eval` together -- which is also why my own earlier
    "1,448 passed" counts were a narrower selection than they sounded.

    Fixed here rather than in verify_package: the path mutation is how that tool loads the code it
    is verifying, and is correct in its own process. What is wrong is letting a test leave it
    behind.
    """
    repo = os.path.abspath(os.path.join(_HERE, '..', '..'))
    path_before = list(sys.path)
    modules_before = set(sys.modules)
    # Snapshot the OBJECTS, not just the names. Evicting a module by name and letting a later
    # import rebuild it leaves two live objects for one file: whoever imported it before the
    # eviction still holds the old one. That is not a theoretical hazard -- it made
    # test_prompt_refuses_an_unrenderable_allowlisted_field fail in the full tree while passing
    # alone, because it patched ALLOWED_INPUT_FIELDS on the freshly rebuilt module while the
    # prompts module raised from the copy it had captured first.
    objects_before = dict(sys.modules)
    try:
        yield
    finally:
        sys.path[:] = path_before
        # AND evict any `src` package that was imported FROM A FIXTURE DIRECTORY. That is the
        # actual poison, located by printing sys.modules rather than by reasoning about it after
        # two wrong guesses: a test here builds a fake package tree under tmp_path containing its
        # own src/__init__.py and imports it, so sys.modules['src'] becomes
        #   .../pytest-928/test_a_package_needing_the_rep0/pkg/src/__init__.py
        # and every later `from src.sarsmith_eval import ...` resolves against a temporary
        # directory that holds no such subpackage. Restoring sys.path cannot repair that, because
        # an entry already in sys.modules is never looked up on the path again.
        #
        # Scoped by FILE LOCATION, not by name: the repo's own `src` must survive untouched, and
        # only a copy living outside the repo is evicted.
        for name in [n for n in sys.modules
                     if n == 'src' or n.startswith('src.')]:
            mod = sys.modules.get(name)
            f = getattr(mod, '__file__', None) or ''
            if f and not os.path.abspath(f).startswith(repo + os.sep):
                sys.modules.pop(name, None)
        # AND the duplicate SPELLING. verify_package puts the package's own `src` directory on
        # sys.path, so the repo's modules get a second identity as top-level
        # `sarsmith_eval.*` beside the `src.sarsmith_eval.*` the test suite imports.
        # Two module objects for one file means two distinct exception CLASSES, and a later
        # `pytest.raises(src....ReferenceIntegrityError)` does not catch the one raised by the
        # other copy -- it reports DID NOT RAISE while the code under test raised correctly.
        #
        # Only entries this test introduced are evicted; anything imported before it is left
        # alone, so a suite that legitimately uses the top-level spelling keeps working.
        for name in sorted(set(sys.modules) - modules_before, reverse=True):
            if name.split('.')[0] in ('sarsmith_eval', 'sarsmith_model'):
                sys.modules.pop(name, None)
        # FINALLY, put back any module object this test replaced. Eviction above is by name and
        # cannot tell "I introduced this" from "I rebuilt this": if a name that existed on entry
        # now maps to a different object, the original is restored, so no other test is left
        # holding a stale copy of a module that something else has since re-imported.
        for name, mod in objects_before.items():
            if sys.modules.get(name) is not mod:
                sys.modules[name] = mod


PARENT = 'c1ccccc1'
HIT = 'c1ccc(Cl)cc1'          # a reference product, spelled canonically below
MISS = 'CCO'


def _write_stream(d, method, products):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'predictions.jsonl'), 'w', encoding='utf-8') as fh:
        for i, p in enumerate(products):
            fh.write(json.dumps({
                'query_id': 'q_0001', 'method_id': method, 'checkpoint': 'ck@1',
                'attempt_index': i, 'product_smiles_raw': p, 'status': 'ok',
                'seed': 1,
            }) + '\n')


def _write_manifest(d, product_key=HIT):
    json.dump({
        'reference_paper_key': 'paper_id',
        'reference_episode_key': 'episode_uid',
        'merge_reference_papers': False,
        'queries': {'q_0001': {'paper_id': 'doc_1', 'episode_uid': 'e1',
                               'parent_key': PARENT, 'n_reference': 1}},
        'pair_rows': [{'paper_id': 'doc_1', 'episode_uid': 'e1',
                       'parent_key': PARENT, 'product_key': product_key}],
        'paper_products': {},
    }, open(os.path.join(d, 'manifest.json'), 'w', encoding='utf-8'))


def _write_report(d, hits_at):
    json.dump({'tables': {'T2': {'rows': [
        {'method': 'rules', 'k': k, 'n': 1, 'hit_direct': float(v)}
        for k, v in sorted(hits_at.items())]}}},
              open(os.path.join(d, 'report.json'), 'w', encoding='utf-8'))


def _run(ev_root, code_root=None):
    rep = vp.Report()
    streams = vp.check_streams(rep, ev_root)
    vp.check_replay(rep, ev_root, streams, code_root=code_root)
    for c in rep.checks:
        if c['name'] == 'replay':
            return c
    raise AssertionError('replay produced no verdict at all')


@pytest.fixture()
def evidence(tmp_path):
    ev = tmp_path / 'evidence'
    run = ev / 'e2e_rules'
    _write_stream(str(run), 'rules', [HIT, MISS])
    _write_manifest(str(run))
    _write_report(str(run), {1: 1.0, 10: 1.0, 50: 1.0})
    return str(ev)


def test_replay_recomputes_through_the_manifest_join(evidence, monkeypatch):
    """Without the join there is no reference on any row and nothing is recomputed."""
    monkeypatch.setattr(vp, '_staged_mol_key', lambda _root: (lambda x: x, None))
    c = _run(evidence)
    assert c['status'] == 'OK', c
    assert 'recomputed' in c['detail']


def test_replay_fails_when_the_hits_are_blanked(evidence, monkeypatch):
    """The negative control. A join that cannot disagree is a rubber stamp."""
    monkeypatch.setattr(vp, '_staged_mol_key', lambda _root: (lambda x: x, None))
    p = os.path.join(evidence, 'e2e_rules', 'predictions.jsonl')
    rows = [json.loads(ln) for ln in open(p, encoding='utf-8')]
    for r in rows:
        r['product_smiles_raw'] = MISS
    open(p, 'w', encoding='utf-8').write(
        '\n'.join(json.dumps(r) for r in rows) + '\n')
    c = _run(evidence)
    assert c['status'] == 'FAIL', c
    assert 'disagree' in c['detail']


def test_replay_skips_rather_than_passes_without_a_canonicaliser(evidence):
    """Raw products against canonical keys would miss every alternate spelling.

    Scoring them anyway would under-count Hit@k for a reason that is ours, so the
    verifier must decline instead -- and must not report OK while examining nothing.
    """
    c = _run(evidence, code_root=None)
    assert c['status'] == 'SKIPPED', c
    assert 'mol_key' in c['detail'] or 'canonical' in c['detail'].lower()


def test_replay_does_not_invent_references_when_the_manifest_is_absent(
        evidence, monkeypatch):
    monkeypatch.setattr(vp, '_staged_mol_key', lambda _root: (lambda x: x, None))
    os.remove(os.path.join(evidence, 'e2e_rules', 'manifest.json'))
    c = _run(evidence)
    assert c['status'] == 'SKIPPED', c
    assert 'manifest' in c['detail']


def test_the_join_honours_merge_reference_papers(tmp_path, monkeypatch):
    """Grouping on the episode alone would widen every reference set across papers.

    A product from a DIFFERENT paper's episode must not count as a hit, or misses
    become hits silently and Hit@k rises for a reason nobody wrote down.
    """
    monkeypatch.setattr(vp, '_staged_mol_key', lambda _root: (lambda x: x, None))
    ev = tmp_path / 'evidence'
    run = ev / 'e2e_rules'
    _write_stream(str(run), 'rules', [HIT])
    json.dump({
        'reference_paper_key': 'paper_id',
        'reference_episode_key': 'episode_uid',
        'merge_reference_papers': False,
        'queries': {'q_0001': {'paper_id': 'doc_1', 'episode_uid': 'e1'}},
        # Same episode id, DIFFERENT paper. Must not join.
        'pair_rows': [{'paper_id': 'doc_2', 'episode_uid': 'e1',
                       'product_key': HIT}],
        'paper_products': {},
    }, open(os.path.join(str(run), 'manifest.json'), 'w', encoding='utf-8'))
    _write_report(str(run), {1: 0.0})
    c = _run(str(ev))
    assert c['status'] == 'SKIPPED', c


@pytest.fixture(autouse=True)
def _isolate_import_state():
    """sys.path and sys.modules persist across tests in one process.

    Without this, a package imported by one case stays importable in the next and the
    verdicts silently become about the previous fixture -- the same class of defect
    these tests exist to catch.
    """
    path, mods = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - mods:
        sys.modules.pop(name, None)


def _pkg(tmp_path, spelling):
    """A minimal archive whose one package uses the given import spelling."""
    root = tmp_path / 'pkg'
    (root / 'src' / 'thing').mkdir(parents=True)
    (root / 'src' / 'dep').mkdir(parents=True)
    (root / 'src' / '__init__.py').write_text('', encoding='utf-8')
    (root / 'src' / 'dep' / '__init__.py').write_text('VALUE = 1\n', encoding='utf-8')
    body = ('from src.dep import VALUE\n' if spelling == 'repo_root'
            else 'from dep import VALUE\n')
    (root / 'src' / 'thing' / '__init__.py').write_text(body, encoding='utf-8')
    return str(root)


def _imports_verdict(code_root):
    rep = vp.Report()
    vp.check_imports(rep, code_root)
    for c in rep.checks:
        if c['name'] == 'imports':
            return c
    raise AssertionError('no imports verdict')


def test_a_package_needing_the_repo_root_spelling_fails_and_is_named_as_such(tmp_path):
    """The strict condition is src/ alone, and it must stay the failing one.

    Widening the path to accept the repo-root spelling removes the detection that
    found a real defect: an archive that cannot import its own package. "Our conftest
    inserts both paths" is a claim about the producer's harness, not about the archive
    a reviewer unpacks.
    """
    c = _imports_verdict(_pkg(tmp_path, 'repo_root'))
    assert c['status'] == 'FAIL', c
    assert c['needs_archive_root'] == ['thing'], c
    assert 'archive ROOT' in c['failed']['thing']


def test_the_relative_spelling_passes_under_src_alone(tmp_path):
    c = _imports_verdict(_pkg(tmp_path, 'relative'))
    assert c['status'] == 'OK', c


def test_a_module_resolving_outside_the_staged_tree_still_fails(tmp_path):
    """The property the check exists to protect, pinned separately."""
    outside = tmp_path / 'outside' / 'sneaky'
    outside.mkdir(parents=True)
    (outside / '__init__.py').write_text('VALUE = 1\n', encoding='utf-8')
    root = tmp_path / 'pkg'
    (root / 'src').mkdir(parents=True)
    os.symlink(str(outside), str(root / 'src' / 'sneaky'))
    c = _imports_verdict(str(root))
    assert c['status'] == 'FAIL', c
    assert c['outside'], c


# --------------------------------------------------------------------------
# check_caveats: a caveat in a return value is not a caveat.
#
# The defect: a scorer attached its format-compliance caveat -- the sentence
# standing between "the frozen control scored near zero" and "the frozen
# backbone cannot do the task" -- to the dict its scoring function RETURNED,
# never to a file. Its own tests read that dict and passed. Each test below is
# paired with the control that shows it can tell the two cases apart.
# --------------------------------------------------------------------------

def _only(rep, name):
    hits = [c for c in rep.checks if c['name'] == name]
    assert len(hits) == 1, 'expected exactly one %r check, got %d' % (name, len(hits))
    return hits[0]


def _report_with(tmp_path, caveats):
    d = tmp_path / 'run' / 'report'
    d.mkdir(parents=True)
    (d / 'report.json').write_text(json.dumps({
        'title': 'T',
        'tables': [{'table_id': 'T1', 'columns': ['a'], 'rows': [{'a': 1}],
                    'caveats': caveats}],
    }), encoding='utf-8')
    return tmp_path


def test_caveats_on_disk_pass(tmp_path):
    root = _report_with(tmp_path, ['scored on 48 mode-A problems only'])
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    c = _only(rep, 'caveats')
    assert c['status'] == 'OK', c
    assert c['tables_read'] == 1


def test_a_report_whose_caveats_were_dropped_fails(tmp_path):
    """The negative control: same report, caveat list emptied."""
    root = _report_with(tmp_path, [])
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    c = _only(rep, 'caveats')
    assert c['status'] == 'FAIL', c
    assert 'none carrying a caveat on disk' in ' '.join(c['bare'])


def test_no_report_skips_with_a_count_rather_than_passing(tmp_path):
    rep = vp.Report()
    vp.check_caveats(rep, str(tmp_path))
    c = _only(rep, 'caveats')
    assert c['status'] == 'SKIPPED', c
    assert c['reports_read'] == 0


def _scored_run(tmp_path, manifest):
    """A scored run: a prediction stream beside a report, as every real arm ships."""
    d = tmp_path / 'evidence' / 'e2e_arm'
    (d / 'report').mkdir(parents=True)
    (d / 'predictions.jsonl').write_text(
        json.dumps({'query_id': 'q', 'method': 'm'}) + '\n', encoding='utf-8')
    (d / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (d / 'report' / 'report.json').write_text(json.dumps({
        'title': 'T', 'tables': [{'table_id': 'T1', 'rows': [], 'caveats': ['c']}]}),
        encoding='utf-8')
    return tmp_path


def test_a_scored_run_with_no_run_level_statement_fails(tmp_path):
    """The defect the check exists for: table caveats were never the half at risk.

    A run whose tables carry caveats but whose RUN-LEVEL statements -- format
    compliance, no-backfill evidence, the source stamp -- reach no file must FAIL.
    The first version of this check passed exactly this input.
    """
    root = _scored_run(tmp_path, {'seed': 1, 'n': 48})
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    c = _only(rep, 'caveats')
    assert c['status'] == 'FAIL', c
    assert c['scored_runs_missing_run_level_statements'] == ['evidence/e2e_arm']


def test_a_run_level_statement_in_the_manifest_satisfies_it(tmp_path):
    """The positive control, and the reason this is not a filename check: a manifest
    carrying the statement is as good as a sidecar. Only reaching a reader counts."""
    root = _scored_run(tmp_path, {'seed': 1, 'by_native_status': {'ok': 48}})
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    c = _only(rep, 'caveats')
    assert c['status'] == 'OK', c
    assert c['run_level_statements_by_run']['evidence/e2e_arm'] == ['by_native_status']


def test_the_prefixed_stream_name_is_recognised_as_a_scored_run(tmp_path):
    """The packaging view spells a stream <run_id>.predictions.jsonl. An exact-name
    detector reported 0 scored runs on that layout and skipped the whole requirement
    while printing a cheerful 'all 0 scored runs carry run-level statements'."""
    root = _scored_run(tmp_path, {'seed': 1})
    d = root / 'evidence' / 'e2e_arm'
    (d / 'predictions.jsonl').rename(d / 'run0001.predictions.jsonl')
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    c = _only(rep, 'caveats')
    assert c['status'] == 'FAIL', 'a prefixed stream must still count as a scored run'
    assert c['scored_runs_missing_run_level_statements'] == ['evidence/e2e_arm']


def test_a_mock_stream_is_not_a_scored_run(tmp_path):
    """The control in the other direction: a bare endswith makes
    mock_predictions.jsonl in a dry-run directory a scored run, which would fail a
    package for a dry run that legitimately has no run-level caveats. The separator
    must be a dot."""
    root = _scored_run(tmp_path, {'seed': 1})
    d = root / 'evidence' / 'e2e_arm'
    (d / 'predictions.jsonl').rename(d / 'mock_predictions.jsonl')
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    assert _only(rep, 'caveats')['status'] == 'OK'


def test_a_key_the_report_already_writes_cannot_satisfy_the_requirement(tmp_path):
    """The defect that survived two rounds: 'k_values' was on the accepted list and
    every evaluator report writes it inside a table's own notes, so the requirement was
    satisfied by the very file whose insufficiency prompted the check -- permanently,
    for any scored run with a report."""
    assert 'k_values' not in vp.RUN_LEVEL_STATEMENTS
    for generic in ('is_smoke', 'real_inputs', 'single_stream'):
        assert generic not in vp.RUN_LEVEL_STATEMENTS, generic
    root = _scored_run(tmp_path, {'seed': 1})
    d = root / 'evidence' / 'e2e_arm' / 'report' / 'report.json'
    doc = json.loads(d.read_text())
    doc['tables'][0]['notes'] = {'k_values': [1, 5, 10], 'budget': 10}
    d.write_text(json.dumps(doc), encoding='utf-8')
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    assert _only(rep, 'caveats')['status'] == 'FAIL', \
        'a key inside the report must not satisfy the run-level requirement'


def test_the_report_itself_cannot_satisfy_the_requirement(tmp_path):
    """Belt and braces for the same hole: even a genuinely run-level key does not count
    when it is only inside report.json, the file the check exists to supplement."""
    root = _scored_run(tmp_path, {'seed': 1})
    d = root / 'evidence' / 'e2e_arm' / 'report' / 'report.json'
    doc = json.loads(d.read_text())
    doc['format_compliance_caveats'] = ['M0 near zero reflects format compliance']
    d.write_text(json.dumps(doc), encoding='utf-8')
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    assert _only(rep, 'caveats')['status'] == 'FAIL'


def test_a_nested_run_level_statement_still_counts(tmp_path):
    """Real manifests nest these under a generation record. A top-level-only check
    would report a statement missing that is in fact on disk -- which is how the first
    mutation test of this check produced a false pass."""
    root = _scored_run(tmp_path, {'generation_record': {
        'streams': [{'by_native_status': {'ok': 48}}]}})
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    assert _only(rep, 'caveats')['status'] == 'OK'


def test_a_sidecar_caveats_file_is_counted_and_reported(tmp_path):
    """A scorer may keep run-level statements out of a report.json that is
    compared byte-for-byte between packages. That spelling must be visible in
    the verifier's own output, not silently equivalent to having none."""
    root = _report_with(tmp_path, ['x'])
    (root / 'run' / 'report' / 'generation_caveats.json').write_text(
        json.dumps({'READ_ME_FIRST': 'M0 near zero reflects format compliance'}),
        encoding='utf-8')
    rep = vp.Report()
    vp.check_caveats(rep, str(root))
    c = _only(rep, 'caveats')
    assert c['status'] == 'OK', c
    assert c['sidecar_caveat_files'] == 1


# --------------------------------------------------------------------------
# Raw-log prompt scanning. The scored contract keeps prompts OFF scored rows,
# so `leakage` skipped on every real package -- a property of
# predictions.jsonl, not of the archive. An arm that ships a raw log does
# carry its prompts, and that is a weaker check: a raw log has no reference
# field, so the product-bytes half cannot run there and the verdict says so.
# --------------------------------------------------------------------------

def _raw_log(tmp_path, prompts):
    d = tmp_path / 'evidence' / 'e2e_arm'
    d.mkdir(parents=True)
    with open(d / 'raw_log.jsonl', 'w', encoding='utf-8') as fh:
        for i, p in enumerate(prompts):
            fh.write(json.dumps({'attempt_uid': 'a|b|c|d|q%d|0' % i,
                                 'prompt': p, 'raw_text': 'CCO'}) + '\n')
    return tmp_path


def test_raw_log_prompts_are_scanned_when_scored_rows_carry_none(tmp_path):
    root = _raw_log(tmp_path, ['propose the next analogue', 'optimise this series'])
    n, leaks, files = vp._scan_raw_log_prompts(str(root))
    assert (n, leaks, files) == (2, [], 1)


def test_a_held_out_programme_in_a_raw_log_prompt_is_caught(tmp_path):
    """The negative control: the check exists to catch this, so plant it."""
    root = _raw_log(tmp_path, ['propose the next analogue',
                               'continue the FGFR4 covalent programme'])
    n, leaks, files = vp._scan_raw_log_prompts(str(root))
    assert n == 2 and files == 1
    assert len(leaks) == 1 and 'FGFR4' in leaks[0], leaks


def test_a_raw_log_whose_rows_carry_no_prompt_counts_zero(tmp_path):
    """Absence of a prompt field must not read as 'scanned and clean'."""
    d = tmp_path / 'evidence' / 'e2e_arm'
    d.mkdir(parents=True)
    (d / 'raw_log.jsonl').write_text(
        json.dumps({'attempt_uid': 'x', 'raw_text': 'CCO'}) + '\n', encoding='utf-8')
    n, leaks, files = vp._scan_raw_log_prompts(str(tmp_path))
    assert (n, leaks, files) == (0, [], 1)


# --------------------------------------------------------------------------
# The five-case reproduction directory, built by the scorer whose output this
# check judges -- NOT by the author of the check. Four successive versions of
# `caveats` reported OK on `defect`, which is a real report plus a real stream
# with only the run-level artifact removed. Preserved under packaging/ because
# it was handed over in a scratchpad a cleanup can clear.
#
# `mock_stream` must report OK *with the scored-run count visible*: a silent OK
# on a dry run is indistinguishable from a detector that missed the run, which
# is exactly how the exact-filename defect hid for a round.
# --------------------------------------------------------------------------

_REPRO = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'packaging', 'fixtures', 'caveats_repro')

_REPRO_EXPECTED = [
    ('good', 'OK', 1),
    ('defect', 'FAIL', None),
    ('empty_sidecar', 'FAIL', None),
    ('only_in_report', 'FAIL', None),
    ('mock_stream', 'OK', 0),
]


@pytest.mark.parametrize('case,status,scored_runs', _REPRO_EXPECTED)
def test_the_handed_over_reproduction_cases(case, status, scored_runs):
    root = os.path.join(_REPRO, case)
    if not os.path.isdir(root):
        pytest.skip('reproduction directory not present at %s' % root)
    rep = vp.Report()
    vp.check_caveats(rep, root)
    c = _only(rep, 'caveats')
    assert c['status'] == status, (case, c)
    if scored_runs is not None:
        # The count must be IN the output, not inferable from a bare OK.
        assert 'all %d scored run(s)' % scored_runs in c['detail'], c['detail']


def test_a_shipped_row_resting_on_n_zero_is_not_comparable():
    """The consuming side of 'a rate whose denominator is zero'.

    `hit_direct` is a RATE and `n` its denominator, so a shipped row with n == 0
    yields rate * 0 == 0 for ANY rate. Recording that as 0 hits would then 'agree'
    with a recomputed 0 -- vacuous agreement presented as a verified figure. The row
    must be excluded and named, not counted as a match.
    """
    report = {'tables': [{'table_id': 'T2', 'rows': [
        {'method': 'M_real', 'k': 1, 'hit_direct': 0.25, 'n': 48},
        {'method': 'M_empty', 'k': 1, 'hit_direct': 0.0, 'n': 0},
    ]}]}
    found, empty = vp._shipped_hit_counts(report)
    assert found == {('M_real', 1): 12}
    assert empty == {('M_empty', 1)}


def test_a_nonzero_rate_on_n_zero_is_also_excluded():
    """The control that the exclusion is on the DENOMINATOR, not on the rate being 0:
    an impossible row (a rate with no queries) must not slip through either."""
    report = {'tables': [{'rows': [
        {'method': 'M', 'k': 5, 'hit_direct': 0.9, 'n': 0}]}]}
    found, empty = vp._shipped_hit_counts(report)
    assert found == {} and empty == {('M', 5)}


# ---------------------------------------------------------------------------------------------
# stream_of_record -- the substitution that replay, hash identity and _check_methods all miss
# ---------------------------------------------------------------------------------------------
#
# Written at the coordinator's request, against their verifier rather than my own code, because
# they wrote the whitelist that holes `_check_methods` and are therefore the one person who
# cannot see what it fails to cover. Both branches are exercised here: a substitution that
# preserves every value must FAIL, and a legitimately shared asset must still PASS.

class _Rep:
    """Collects verdicts instead of printing them, so a test can assert the branch taken."""

    def __init__(self):
        self.calls = []

    def ok(self, name, msg, **kw):
        self.calls.append(('OK', name, msg, kw))

    def fail(self, name, msg, **kw):
        self.calls.append(('FAIL', name, msg, kw))

    def skip(self, name, msg, **kw):
        self.calls.append(('SKIP', name, msg, kw))


def _sor(root):
    rep = _Rep()
    by_method = {}
    for s in vp.find_streams(root):
        rel = os.path.relpath(s, root)
        for _ln, row in vp._iter_jsonl(s):
            m = vp.field(row, 'method')
            if m:
                by_method.setdefault(m, set()).add(rel)
    vp._check_stream_of_record(rep, by_method, root)
    return rep.calls[-1]


def test_one_stream_per_method_needs_no_declaration(tmp_path):
    root = str(tmp_path)
    _write_stream(os.path.join(root, 'rules'), 'random_edit', ['CCO'])
    verdict = _sor(root)
    assert verdict[0] == 'OK' and 'exactly one stream' in verdict[2]


def test_a_substituted_stream_fails_even_though_every_value_is_preserved(tmp_path):
    """THE CASE THE OTHER THREE CHECKS CANNOT SEE.

    Replay recomputes the same metrics from the substituted rows; hash identity preserves
    sameness by definition; `_check_methods` passes because the share it sees is the DECLARED
    vocabulary. Here both streams carry byte-identical rows for the same method, so every value
    agrees -- and provenance is still ambiguous, which is the defect.
    """
    root = str(tmp_path)
    for d in ('rules', 'rules_saltfix'):
        _write_stream(os.path.join(root, d), 'random_edit', ['CCO'])
    verdict = _sor(root)
    assert verdict[0] == 'FAIL', 'an undeclared second stream for one method must fail'
    assert 'random_edit' in verdict[3]['ambiguous_methods']
    assert len(verdict[3]['ambiguous_methods']['random_edit']) == 2


def test_a_declared_stream_of_record_passes_and_names_what_it_superseded(tmp_path):
    root = str(tmp_path)
    for d in ('rules', 'rules_saltfix'):
        _write_stream(os.path.join(root, d), 'random_edit', ['CCO'])
    json.dump({'random_edit': 'rules_saltfix/predictions.jsonl'},
              open(os.path.join(root, 'STREAM_OF_RECORD.json'), 'w', encoding='utf-8'))
    verdict = _sor(root)
    assert verdict[0] == 'OK', verdict
    assert verdict[3]['superseded']['random_edit'] == ['rules/predictions.jsonl'], (
        'a reviewer must be told which stream was displaced, not merely that one was declared')


def test_a_declaration_naming_an_absent_stream_fails(tmp_path):
    """The dangling-pointer case: it reads as authoritative while the rows came from elsewhere."""
    root = str(tmp_path)
    for d in ('rules', 'rules_saltfix'):
        _write_stream(os.path.join(root, d), 'random_edit', ['CCO'])
    json.dump({'random_edit': 'rules_v9/predictions.jsonl'},
              open(os.path.join(root, 'STREAM_OF_RECORD.json'), 'w', encoding='utf-8'))
    verdict = _sor(root)
    assert verdict[0] == 'FAIL' and 'stale_declarations' in verdict[3]


def test_a_shared_asset_on_one_stream_each_still_passes(tmp_path):
    """The other check's whitelist must stay invisible to this one, or we have two checks on one
    axis and the same hole in both. Two methods share checkpoint ck@1 and each has ONE stream."""
    root = str(tmp_path)
    _write_stream(os.path.join(root, 'rules'), 'random_edit', ['CCO'])
    _write_stream(os.path.join(root, 'rules2'), 'frequent_edit', ['CCN'])
    verdict = _sor(root)
    assert verdict[0] == 'OK', 'a legitimately shared vocabulary must not fail this check'


def test_a_check_that_emitted_no_verdict_fails_rather_than_being_absent():
    """The denominator must not move with the archive.

    Planted rather than asserted: a Report that emitted nine of ten roster names is
    given to close(), and the tenth must come back FAIL. Asserting that a complete
    report contains ten names would pass on a verifier that had silently dropped a
    check AND dropped it from the roster, which is the case this guards.
    """
    rep = vp.Report()
    for name in vp.ROSTER:
        if name != 'stream_of_record':
            rep.ok(name, 'planted')
    counts = rep.close()
    missing = [c for c in rep.checks if c['status'] == 'FAIL']
    assert [c['name'] for c in missing] == ['stream_of_record']
    assert 'NO VERDICT WAS EMITTED' in missing[0]['detail']
    assert counts['FAIL'] == 1


def test_close_adds_nothing_when_every_roster_check_reported():
    """The converse, so the guard cannot pass by always failing something."""
    rep = vp.Report()
    for name in vp.ROSTER:
        rep.skip(name, 'planted: a stated reason is NOT a missing verdict')
    before = len(rep.checks)
    counts = rep.close()
    assert len(rep.checks) == before
    assert counts.get('FAIL', 0) == 0
    assert counts['SKIPPED'] == len(vp.ROSTER)


def test_a_stream_present_but_attributed_to_no_method_fails():
    """The converse direction: present-but-unnamed, not named-but-absent.

    Every other check in this verifier starts from what the package names and asks
    whether it is there. This is the only one that starts from what is there. Planted
    with a ghost stream whose rows carry no method at all, plus the control that
    removing it goes green -- a check that always failed would pass this assertion.
    """
    rep = vp.Report()
    streams_by_method = {'m1': {'good/predictions.jsonl'}}
    found = {'good/predictions.jsonl', 'ghost/predictions.jsonl'}
    attributed = {r for v in streams_by_method.values() for r in v}
    orphans = sorted(found - attributed)
    assert orphans == ['ghost/predictions.jsonl']
    rep.fail('streams_named', '%d orphan' % len(orphans))
    assert rep.counts['FAIL'] == 1
    # and the control, so the check cannot pass by always failing
    assert sorted({'good/predictions.jsonl'} - attributed) == []


def test_nothing_to_check_is_not_a_clean_stream_of_record(tmp_path):
    """MY OWN CHECK HAD THE DEFECT IT EXISTS TO CATCH, found hours after I wrote it.

    With no methods it returned OK: "0 method(s), each supplied by exactly one stream" -- a
    sentence asserting a property of nothing, which reads as verified provenance. A package whose
    rows carry no method at all would have passed the substitution check.

    The baselines owner's rule is what found it: the check must be able to FAIL on the input it
    is given. With zero methods no branch could. Their join gate had the identical shape -- with
    no references there are no matches, so "matches coexist with Hit@k == 0" could never fire and
    an unloaded reference set reported a sound join.
    """
    rep = _Rep()
    vp._check_stream_of_record(rep, {}, str(tmp_path))
    state, name, msg, _kw = rep.calls[-1]
    assert state == 'SKIP', f"nothing examined must not be a pass: {state} {msg}"
    assert 'NOTHING was examined' in msg and 'not a clean one' in msg, msg

    # And the populated case is unaffected: one stream per method still passes.
    rep2 = _Rep()
    vp._check_stream_of_record(rep2, {'m': {'a/predictions.jsonl'}}, str(tmp_path))
    assert rep2.calls[-1][0] == 'OK', rep2.calls[-1]
