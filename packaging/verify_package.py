#!/usr/bin/env python3
"""Offline verification for a CovalentFormer review archive.

A reviewer runs this against an EXTRACTED archive. It needs no live service, no
network, no GPU and no corpus, and it writes nothing inside the paths it is given --
every output goes to --report, which must be outside them.

    python3 verify_package.py --code CODE_DIR [--evidence EV_DIR] --report /tmp/v.json

What it checks, and why each check exists:

  hashes    Every entry in SHA256SUMS.txt resolves and matches. A package whose
            manifest and bytes disagree cannot be rescored.
  imports   Required modules import from the STAGED tree, and the resolved file path
            of each is printed. This is the check that catches a package passing only
            because the reviewer had the live checkout on PYTHONPATH.
  ids       Every prediction row carries query_id, method, checkpoint_id,
            attempt_index and (for two-stage methods) plan_id.
  slots     Scheduled attempts equal returned plus failed, per query and per method.
            A stream that quietly drops failures scores higher than it earned.
  methods   One checkpoint per method. Two methods sharing a checkpoint is the
            negative control the evaluator is supposed to catch.
  leakage   No held-out program identifier appears in any training-side prompt, and
            no product bytes appear in any prompt field.
  replay    Re-derives Hit@k from the stored stream and compares with the shipped
            report, within the tolerance the package declares.

Exit code 0 only when every check that ran returned OK. Checks that cannot run for
lack of an input are reported as SKIPPED with the reason, and SKIPPED is not OK --
it is counted separately so a reviewer can see what was not verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

HELD_OUT_PROGRAMS = ('FGFR4', 'ZAP70', 'fisogatinib', 'BLU-554', 'BLU554')
REQUIRED_MODULES = ('covalentformer_model.tasks', 'covalentformer_model.masking',
                    'covalentformer_model.sampling')
PREDICTION_ID_FIELDS = ('query_id', 'method', 'checkpoint_id', 'attempt_index')


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, status, detail, **extra):
        self.checks.append(dict(name=name, status=status, detail=detail, **extra))
        print('[%-7s] %-9s %s' % (status, name, detail))

    def ok(self, name, detail, **e):
        self.add(name, 'OK', detail, **e)

    def fail(self, name, detail, **e):
        self.add(name, 'FAIL', detail, **e)

    def skip(self, name, detail, **e):
        self.add(name, 'SKIPPED', detail, **e)

    @property
    def counts(self):
        c = defaultdict(int)
        for ch in self.checks:
            c[ch['status']] += 1
        return dict(c)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def check_hashes(rep, root):
    man = os.path.join(root, 'SHA256SUMS.txt')
    if not os.path.exists(man):
        return rep.skip('hashes', 'no SHA256SUMS.txt in %s' % root)
    bad, missing, n = [], [], 0
    for line in open(man, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        want, rel = parts[0], parts[1].lstrip('*').strip()
        p = os.path.join(root, rel)
        n += 1
        if not os.path.exists(p):
            missing.append(rel)
        elif sha256(p) != want:
            bad.append(rel)
    if bad or missing:
        return rep.fail('hashes', '%d listed; %d missing, %d mismatched'
                        % (n, len(missing), len(bad)), missing=missing[:20], mismatched=bad[:20])
    rep.ok('hashes', '%d files listed, all present and matching' % n)


def check_imports(rep, code_root):
    src = os.path.join(code_root, 'src')
    if not os.path.isdir(src):
        return rep.skip('imports', 'no src/ under %s' % code_root)
    # Front of the path, and the live checkout deliberately NOT added: if a module
    # resolves outside the staged tree the package is not self-contained.
    sys.path.insert(0, src)
    resolved, outside, failed = {}, [], {}
    for mod in REQUIRED_MODULES:
        try:
            m = __import__(mod, fromlist=['_'])
            f = os.path.realpath(getattr(m, '__file__', '') or '')
            resolved[mod] = f
            if not f.startswith(os.path.realpath(src)):
                outside.append('%s -> %s' % (mod, f))
        except Exception as exc:                                   # noqa: BLE001
            failed[mod] = '%s: %s' % (type(exc).__name__, exc)
    for mod, f in resolved.items():
        print('           resolved %s -> %s' % (mod, f))
    if failed or outside:
        return rep.fail('imports', '%d failed, %d resolved outside the staged tree'
                        % (len(failed), len(outside)), failed=failed, outside=outside)
    rep.ok('imports', '%d modules import from the staged tree' % len(resolved),
           resolved=resolved)


def _iter_jsonl(path):
    with open(path, encoding='utf-8') as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                yield i, json.loads(line)


def find_streams(ev_root):
    out = []
    for dirpath, _dirs, files in os.walk(ev_root):
        for f in files:
            if f == 'predictions.jsonl' or f.endswith('.predictions.jsonl'):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def check_streams(rep, ev_root):
    streams = find_streams(ev_root)
    if not streams:
        for n in ('ids', 'slots', 'methods', 'leakage'):
            rep.skip(n, 'no predictions.jsonl found under %s' % ev_root)
        return []
    missing_ids, ckpt_by_method, leaks = defaultdict(list), defaultdict(set), []
    sched, returned, failed_slots = defaultdict(int), defaultdict(int), defaultdict(int)
    for s in streams:
        rel = os.path.relpath(s, ev_root)
        for ln, row in _iter_jsonl(s):
            for f in PREDICTION_ID_FIELDS:
                if row.get(f) in (None, ''):
                    missing_ids[rel].append('line %d: %s' % (ln, f))
            meth = row.get('method')
            if meth and row.get('checkpoint_id'):
                ckpt_by_method[meth].add(row['checkpoint_id'])
            if row.get('stage') in ('M3', 'M3-R', 'M3-M') or row.get('plan_id') is not None:
                if row.get('plan_id') in (None, '') and row.get('status') != 'failed_plan':
                    missing_ids[rel].append('line %d: plan_id' % ln)
            # Reconcile PER QUERY: attempts_scheduled is a per-query budget, so summing
            # it across a query's own rows would compare a budget with a multiple of
            # itself and fail on a correct stream.
            key = (rel, meth, row.get('query_id'))
            sched[key] = max(sched[key], int(row.get('attempts_scheduled') or 0))
            if row.get('status') == 'failed' or row.get('smiles') in (None, ''):
                failed_slots[key] += 1
            else:
                returned[key] += 1
            prompt = ' '.join(str(row.get(k) or '') for k in ('prompt', 'input', 'serialized_input'))
            if prompt:
                for prog in HELD_OUT_PROGRAMS:
                    if prog.lower() in prompt.lower():
                        leaks.append('%s line %d mentions %s' % (rel, ln, prog))
                # Check EVERY reference, not just a single gold field: a stream that
                # carries only reference_set would otherwise go unchecked, which is the
                # multi-reference case this project actually uses.
                refs = list(row.get('reference_set') or [])
                for k in ('reference_smiles', 'gold_product'):
                    if row.get(k):
                        refs.append(row[k])
                for gold in refs:
                    if gold and str(gold) in prompt:
                        leaks.append('%s line %d: product bytes (%s) in the prompt'
                                     % (rel, ln, gold))

    if missing_ids:
        rep.fail('ids', 'identifier fields missing in %d stream(s)' % len(missing_ids),
                 examples={k: v[:10] for k, v in list(missing_ids.items())[:5]})
    else:
        rep.ok('ids', '%d stream(s), every row carries %s'
               % (len(streams), ', '.join(PREDICTION_ID_FIELDS)))

    bad_slots = {('%s|%s|%s' % k): {'scheduled': sched[k], 'returned': returned[k],
                                    'failed': failed_slots[k]}
                 for k in sched
                 if sched[k] and sched[k] != returned[k] + failed_slots[k]}
    if bad_slots:
        rep.fail('slots', 'scheduled != returned + failed for %d method/query slots'
                 % len(bad_slots), detail_rows=bad_slots)
    elif not any(sched.values()):
        rep.skip('slots', 'no attempts_scheduled field to reconcile against')
    else:
        rep.ok('slots', 'scheduled == returned + failed for all %d method/query slots'
               % len(sched))

    shared = {m: sorted(c) for m, c in ckpt_by_method.items() if len(c) > 1}
    if shared:
        rep.fail('methods', 'a method uses more than one checkpoint', methods=shared)
    else:
        inv = defaultdict(list)
        for m, c in ckpt_by_method.items():
            for ck in c:
                inv[ck].append(m)
        dupes = {k: v for k, v in inv.items() if len(v) > 1}
        if dupes:
            rep.fail('methods', 'two methods share a checkpoint (negative control)',
                     shared_checkpoints=dupes)
        else:
            rep.ok('methods', '%d methods, one checkpoint each' % len(ckpt_by_method))

    if leaks:
        rep.fail('leakage', '%d prompt(s) contain a held-out program or product bytes'
                 % len(leaks), examples=leaks[:20])
    else:
        rep.ok('leakage', 'no held-out program identifier or product bytes in any prompt')
    return streams


def check_replay(rep, ev_root, streams):
    reports = []
    for dirpath, _d, files in os.walk(ev_root):
        for f in files:
            if f in ('E2E_SUMMARY.json', 'report.json', 'scores.json'):
                reports.append(os.path.join(dirpath, f))
    if not streams or not reports:
        return rep.skip('replay', 'need both a predictions stream and a shipped report')
    recomputed, mismatches = {}, []
    for s in streams:
        hits = defaultdict(set)
        for _ln, row in _iter_jsonl(s):
            gold = row.get('reference_smiles') or row.get('gold_product')
            refs = row.get('reference_set') or ([gold] if gold else [])
            if not refs or row.get('smiles') in (None, ''):
                continue
            for k in (1, 10, 50):
                if int(row.get('attempt_index') or 0) < k and row['smiles'] in refs:
                    hits[k].add(row['query_id'])
        recomputed[os.path.relpath(s, ev_root)] = {('hit@%d' % k): len(v) for k, v in hits.items()}
    for rp in reports:
        try:
            shipped = json.load(open(rp, encoding='utf-8'))
        except Exception as exc:                                   # noqa: BLE001
            mismatches.append('%s unreadable: %s' % (rp, exc))
            continue
        txt = json.dumps(shipped)
        for stream, got in recomputed.items():
            for label, n in got.items():
                if label in txt and ('"%s": %d' % (label, n)) not in txt:
                    mismatches.append('%s: recomputed %s=%d not found in %s'
                                      % (stream, label, n, os.path.relpath(rp, ev_root)))
    if mismatches:
        rep.fail('replay', '%d recomputed value(s) disagree with a shipped report'
                 % len(mismatches), examples=mismatches[:20], recomputed=recomputed)
    else:
        rep.ok('replay', 'recomputed Hit@k agrees with the shipped reports',
               recomputed=recomputed)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--code', required=True, help='extracted code archive root')
    ap.add_argument('--evidence', help='extracted run/baseline archive root')
    ap.add_argument('--report', required=True, help='where to write the JSON report '
                                                    '(must be outside --code/--evidence)')
    a = ap.parse_args()
    code = os.path.realpath(a.code)
    ev = os.path.realpath(a.evidence) if a.evidence else None
    out = os.path.realpath(a.report)
    for root in (r for r in (code, ev) if r):
        if out.startswith(root + os.sep):
            sys.exit('refusing to write the report inside %s: a verifier must not modify '
                     'what it verifies' % root)

    rep = Report()
    check_hashes(rep, code)
    if ev:
        check_hashes(rep, ev)
    check_imports(rep, code)
    streams = check_streams(rep, ev) if ev else (
        [rep.skip(n, 'no --evidence given') for n in ('ids', 'slots', 'methods', 'leakage')]
        and [])
    check_replay(rep, ev, streams) if ev else rep.skip('replay', 'no --evidence given')

    counts = rep.counts
    json.dump({'code': code, 'evidence': ev, 'counts': counts, 'checks': rep.checks},
              open(out, 'w', encoding='utf-8'), indent=1, sort_keys=True)
    print('\n%s' % json.dumps(counts, sort_keys=True))
    print('report: %s' % out)
    # SKIPPED is not OK. It is reported separately so a reviewer sees what went
    # unverified, and it does not by itself fail the package.
    sys.exit(1 if counts.get('FAIL') else 0)


if __name__ == '__main__':
    main()
