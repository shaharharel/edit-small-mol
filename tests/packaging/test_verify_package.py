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
