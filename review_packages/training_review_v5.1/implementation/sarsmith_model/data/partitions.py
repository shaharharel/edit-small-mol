"""Materialize the fit and monitor partitions as EXPLICIT, HASHABLE artifacts.

WHY FILES AND NOT A FILTER. The split was computed in analysis and never reached the run:
the launcher read the raw panel and trained on all 240 monitor rows while every exposure
figure we reported described a population it would not have trained on. A filter applied at
read time leaves "which rows did this run train on?" answerable only by reconstructing a
code path. An artifact answers it by identity: hash the file, pin the hash.

THE TWO CLAIMS THAT ARE NOT THE SAME CLAIM. "No monitor paper is in the fit artifact" is a
property of a file. "No monitor paper reached optimization" is a property of a RUN. The
first is necessary and worthless alone -- a launcher that ignores the artifact satisfies it
perfectly. ``assert_no_monitor_in_consumed`` therefore checks what the trainer actually
consumed, read back from its own log, and refuses when the log cannot establish it.

A SEPARATION CHECK THAT HAS NEVER REFUSED ANYTHING IS INDISTINGUISHABLE FROM ONE THAT
CANNOT. ``positive_control`` injects one monitor record and requires a raise.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Set

from .loader import LoadError


class PartitionError(LoadError):
    """The partition could not be materialized or verified as specified."""


class MonitorLeak(PartitionError):
    """Monitor material reached something that must not see it."""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def describe(rows: Sequence[dict]) -> dict:
    """The population figures, computed the way the order's own script computes them.

    ``queries`` is the count of distinct (parent_smiles, objective) pairs -- the X/G
    prompts -- not the row count.
    """
    xg = {(r.get('parent_smiles'), r.get('objective')) for r in rows}
    return {'rows': len(rows),
            'papers': len({r.get('paper_id') for r in rows}),
            'episodes': len({r.get('episode_uid') for r in rows}),
            'queries_xg': len(xg)}


def materialize(panel_rows: Sequence[dict], monitor_papers: Sequence[str],
                out_dir: str, *,
                expect_fit: Optional[dict] = None,
                expect_monitor: Optional[dict] = None,
                fit_name: str = 'fit_only_v3.jsonl',
                monitor_name: str = 'monitor_only_v3.jsonl') -> dict:
    """Write the fit-only and monitor-only artifacts, or raise.

    Reconciliation is a GATE, not a report: when expected figures are supplied and the
    artifact disagrees, nothing is written. A file that exists but misreconciles is worse
    than no file, because its hash can be pinned and quoted.
    """
    mon = set(monitor_papers)
    if not mon:
        raise PartitionError(
            'no monitor papers supplied: an empty monitor set would write the whole panel '
            'as fit and report a clean separation')
    fit = [r for r in panel_rows if r.get('paper_id') not in mon]
    monitor = [r for r in panel_rows if r.get('paper_id') in mon]
    if len(fit) + len(monitor) != len(panel_rows):
        raise PartitionError('partition does not cover the panel: %d + %d != %d'
                             % (len(fit), len(monitor), len(panel_rows)))
    d_fit, d_mon = describe(fit), describe(monitor)
    for label, got, want in (('fit', d_fit, expect_fit),
                             ('monitor', d_mon, expect_monitor)):
        if not want:
            continue
        bad = {k: {'expected': v, 'measured': got.get(k)}
               for k, v in want.items() if got.get(k) != v}
        if bad:
            raise PartitionError(
                '%s artifact does not reconcile and was NOT written: %s'
                % (label, json.dumps(bad, sort_keys=True)))
    # Cross-check before writing: the two artifacts must share no paper at all.
    shared = {r.get('paper_id') for r in fit} & {r.get('paper_id') for r in monitor}
    if shared:
        raise PartitionError('papers appear in BOTH partitions: %s' % sorted(shared))
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for name, rows in ((fit_name, fit), (monitor_name, monitor)):
        path = os.path.join(out_dir, name)
        with open(path, 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + '\n')
        with open(path) as fh:
            written = sum(1 for line in fh if line.strip())
        if written != len(rows):
            raise PartitionError('%s wrote %d rows but holds %d' % (name, len(rows),
                                                                    written))
        out[name] = {'path': path, 'rows': written, 'sha256': _sha256_file(path)}
    return {'fit': {**d_fit, **out[fit_name]},
            'monitor': {**d_mon, **out[monitor_name]},
            'monitor_papers': sorted(mon),
            'reconciled_against': {'fit': expect_fit, 'monitor': expect_monitor},
            'why_files_not_a_filter': (
                'the launcher must consume an artifact whose identity can be hashed and '
                'pinned, so "which rows did this run train on" is answerable from the '
                'artifact rather than reconstructed from a code path')}


#: The prompt key, stated because a count is not a measurement until you know what it
#: counted. Two independent counts of the same artifact read 849 and 861; neither was
#: wrong, they keyed differently -- adding ``episode_uid`` splits exactly the 12
#: multi-plan queries. The canonical X/G prompt key is (paper, parent, objective).
XG_KEY_FIELDS = ('paper_id', 'parent_smiles', 'objective')


def xg_key_variants(rows: Sequence[dict]) -> dict:
    """Every spelling of the prompt count, so a reader can place a figure they were given.

    Publishing one number invites the next person to recompute it a slightly different way
    and report a discrepancy that is not one.
    """
    return {
        'canonical_paper_parent_objective': len(
            {(r.get('paper_id'), r.get('parent_smiles'), r.get('objective'))
             for r in rows}),
        'parent_objective_only': len(
            {(r.get('parent_smiles'), r.get('objective')) for r in rows}),
        'with_episode_uid': len(
            {(r.get('paper_id'), r.get('parent_smiles'), r.get('objective'),
              r.get('episode_uid')) for r in rows}),
        'note': ('canonical and parent_objective_only agree, so no two papers share a '
                 '(parent, objective); with_episode_uid is larger by exactly the '
                 'multi-plan queries, which the episode splits'),
    }


def emit_manifest(panel_dir: str, monitor_papers: Sequence[str],
                  *, expect_fit: dict, expect_monitor: dict,
                  consumed_log: Optional[str] = None,
                  fit_name: str = 'fit_only_v3.jsonl',
                  monitor_name: str = 'monitor_only_v3.jsonl') -> dict:
    """The evidence file for the fit/monitor section. Measures; does not copy.

    Every figure here is recomputed from the artifacts on disk rather than carried over
    from the call that wrote them, so a file edited after materialization is caught.
    """
    fit_path = os.path.join(panel_dir, fit_name)
    mon_path = os.path.join(panel_dir, monitor_name)
    for pth in (fit_path, mon_path):
        if not os.path.exists(pth):
            raise PartitionError('%s does not exist: the manifest would describe an '
                                 'artifact that is not there' % pth)
    fit = [json.loads(l) for l in open(fit_path) if l.strip()]
    mon = [json.loads(l) for l in open(mon_path) if l.strip()]
    out: dict = {'what': 'fit/monitor partition evidence',
                 'measured_from': 'the artifacts on disk, not the call that wrote them'}
    for label, rows, path, want in (('fit', fit, fit_path, expect_fit),
                                    ('monitor', mon, mon_path, expect_monitor)):
        got = describe(rows)
        got['queries_xg_variants'] = xg_key_variants(rows)
        comparison = {k: {'expected': v, 'measured': got.get(k),
                          'reconciles': got.get(k) == v} for k, v in want.items()}
        out[label] = {
            'artifact': os.path.basename(path),
            'sha256': _sha256_file(path),
            'bytes': os.path.getsize(path),
            'measured': got,
            'against_expectation': comparison,
            'all_reconcile': all(c['reconciles'] for c in comparison.values()),
        }
        if not out[label]['all_reconcile']:
            raise PartitionError(
                '%s does not reconcile on re-measurement: %s'
                % (label, json.dumps({k: v for k, v in comparison.items()
                                      if not v['reconciles']}, sort_keys=True)))
    fp = {r.get('paper_id') for r in fit}
    mp = {r.get('paper_id') for r in mon}
    out['separation'] = {
        'papers_shared_between_partitions': sorted(fp & mp),
        'count': len(fp & mp),
        'monitor_artifact_papers_equal_the_monitor_list': mp == set(monitor_papers),
        'fit_rows_plus_monitor_rows': len(fit) + len(mon),
    }
    out['artifact_gate'] = assert_no_monitor_in_artifact(fit_path, monitor_papers)
    out['positive_control'] = positive_control(fit, mon, monitor_papers)
    if consumed_log:
        out['consumed_check'] = assert_no_monitor_in_consumed(consumed_log,
                                                              monitor_papers)
    else:
        out['consumed_check'] = {
            'status': 'unobserved',
            'explicitly_not': ('no training log supplied. The consumed population is '
                               'UNMEASURED, not clean -- this is the claim that matters '
                               'and it is open until a run is certified'),
        }
    out['the_two_claims'] = {
        'artifact': 'no monitor paper is IN the fit file -- a property of a file',
        'consumed': ('no monitor paper reached optimization -- a property of a RUN, and '
                     'the one the reviewer caught us failing'),
        'why_both': ('a launcher that ignores the artifact satisfies the first perfectly. '
                     'The split existed in the analysis and not in the run'),
    }
    return out


def assert_no_monitor_in_artifact(path: str, monitor_papers: Sequence[str]) -> dict:
    """Necessary, and worthless alone: a launcher that ignores the file satisfies it."""
    mon = set(monitor_papers)
    if not mon:
        raise PartitionError('empty monitor set: the check would pass vacuously')
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if not rows:
        raise PartitionError('%s holds no rows: a scan with nothing to scan reports clean'
                             % path)
    hits = [r.get('pair_uid') for r in rows if r.get('paper_id') in mon]
    if hits:
        raise MonitorLeak('%d monitor row(s) in %s' % (len(hits), path))
    return {'artifact': path, 'rows': len(rows), 'monitor_papers_checked': len(mon),
            'clean': True,
            'what_this_does_NOT_establish': (
                'that the training run consumed this artifact. A launcher reading a '
                'different file satisfies this check perfectly')}


#: ``example_ids`` are written as ``TASK|paper_id|episode_uid|hash|rowN``. The paper is
#: carried IN the id, so the consumed population can be read without trusting a side map.
#: The format is validated rather than assumed: if the id layout ever changes, this must
#: raise, because a parser that silently returns nothing reports a clean separation.
EXAMPLE_ID_FIELDS = 5
EXAMPLE_ID_PAPER_INDEX = 1


def paper_from_example_id(example_id: str) -> str:
    """Extract the paper id, or raise. Never returns a guess."""
    parts = str(example_id).split('|')
    if len(parts) != EXAMPLE_ID_FIELDS:
        raise PartitionError(
            'example_id %r has %d fields, expected %d: the id format changed and this '
            'parser can no longer establish which paper was consumed. Refusing to report '
            'a separation it cannot verify.' % (example_id, len(parts),
                                                EXAMPLE_ID_FIELDS))
    paper = parts[EXAMPLE_ID_PAPER_INDEX]
    if not paper.startswith('doc_'):
        raise PartitionError(
            'example_id %r field %d is %r, which is not a doc_ paper id: the layout '
            'changed.' % (example_id, EXAMPLE_ID_PAPER_INDEX, paper))
    return paper


def assert_no_monitor_in_consumed(train_log: str,
                                  monitor_papers: Sequence[str],
                                  id_to_paper: Optional[Dict[str, str]] = None) -> dict:
    """The claim that matters: no monitor paper reached optimization.

    Read back from the trainer's own ``train_log.jsonl`` ``example_ids``, so it describes
    what was CONSUMED rather than what was available. Refuses when the log cannot establish
    the claim -- an unresolvable id is not an absent one.
    """
    mon = set(monitor_papers)
    if not mon:
        # Guarded in assert_no_monitor_in_artifact and omitted here -- the same vacuity
        # hole, one function over, in the file whose subject is vacuous clean results.
        raise PartitionError(
            'empty monitor set: every run trivially consumes zero monitor papers, so the '
            'check would certify separation without testing anything')
    if not os.path.exists(train_log):
        raise PartitionError(
            'no train_log.jsonl at %s: what the run consumed is UNMEASURED, not clean'
            % train_log)
    consumed: List[str] = []
    steps = 0
    for line in open(train_log):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        ids = rec.get('example_ids')
        if ids:
            steps += 1
            consumed.extend(ids)
    if not consumed:
        raise PartitionError(
            '%s carries no example_ids: the consumed population is UNMEASURED. A run '
            'whose examples were never logged cannot be certified separate.' % train_log)
    if id_to_paper:
        unresolved = [i for i in set(consumed) if i not in id_to_paper]
        if unresolved:
            raise PartitionError(
                '%d of %d distinct consumed ids do not resolve to a paper (e.g. %s): an '
                'unresolvable id is not an absent one, so the separation is UNVERIFIED'
                % (len(unresolved), len(set(consumed)), sorted(unresolved)[:3]))
        papers = {id_to_paper[i] for i in consumed}
        resolution = 'supplied id_to_paper map'
    else:
        # parse_from_id raises on an unexpected layout rather than returning nothing
        papers = {paper_from_example_id(i) for i in consumed}
        resolution = 'paper id parsed from example_id, format validated'
    leaked = sorted(papers & mon)
    if leaked:
        raise MonitorLeak(
            'monitor paper(s) reached optimization: %s' % leaked)
    return {'train_log': train_log, 'optimizer_steps_with_ids': steps,
            'examples_consumed': len(consumed),
            'distinct_examples': len(set(consumed)),
            'distinct_papers_consumed': len(papers),
            'monitor_papers_consumed': 0,
            'paper_resolution': resolution,
            'clean': True,
            'claim': 'ZERO monitor papers appear in the examples this run consumed'}


def positive_control(fit_rows: Sequence[dict], monitor_rows: Sequence[dict],
                     monitor_papers: Sequence[str]) -> dict:
    """Inject one monitor record and require refusal.

    A separation check that has never refused anything is indistinguishable from one that
    cannot refuse. This runs the real gate against a deliberately contaminated population
    and fails loudly if it passes.
    """
    if not monitor_rows:
        raise PartitionError('no monitor row available to inject: the control cannot run, '
                             'and a control that cannot run is not a control')
    import tempfile
    contaminated = list(fit_rows) + [monitor_rows[0]]
    refused = False
    detail = None
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'contaminated.jsonl')
        with open(path, 'w') as fh:
            for r in contaminated:
                fh.write(json.dumps(r, sort_keys=True) + '\n')
        try:
            assert_no_monitor_in_artifact(path, monitor_papers)
        except MonitorLeak as exc:
            refused, detail = True, str(exc)
    if not refused:
        raise PartitionError(
            'POSITIVE CONTROL FAILED: one monitor record was injected into the fit '
            'population and the separation check did not refuse. The check cannot detect '
            'the thing it certifies absent.')
    return {'injected': 1, 'refused': True, 'refusal': detail,
            'injected_paper': monitor_rows[0].get('paper_id'),
            'why': ('a check that has never refused anything is indistinguishable from '
                    'one that cannot')}
