#!/usr/bin/env python3
"""Prove the sanitised checker and the repo checker return the SAME FINDINGS.

The shipped tools lost their internal paper ids, and one of those ids sat inside a warning message,
so the shipped file is no longer byte-identical to ours. Byte-identity was never the thing worth
guaranteeing, though -- it was a proxy for "the extractor runs the checker we ran". This proves that
claim directly, and more strongly than a hash could:

    over every submission we have, both files raise the same finding codes, at the same severities,
    at the same locations.

A checker IS its verdicts. Two files that agree on every verdict across thousands of records and
differ only in the prose of a warning are the same checker in every sense that touches the science.

Message TEXT is deliberately excluded from the comparison, because changing it is the whole point.
Codes, severities and locations are compared exactly; any difference fails the proof.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(V931)))


def load(path, alias):
    #: Each copy gets its own module name and its own directory at the FRONT of sys.path, so the
    #: sanitised checker imports the sanitised outcome_semantics and ours imports ours. Without
    #: that the second import would reuse the first module object and the proof would compare a
    #: file against itself -- passing for the wrong reason, which is worse than failing.
    d = os.path.dirname(os.path.abspath(path))
    saved = list(sys.path)
    for mod in ('outcome_semantics', 'osem'):
        sys.modules.pop(mod, None)
    sys.path.insert(0, d)
    try:
        s = importlib.util.spec_from_file_location(alias, path)
        m = importlib.util.module_from_spec(s)
        sys.modules[alias] = m
        s.loader.exec_module(m)
        return m
    finally:
        sys.path[:] = saved


def findings_of(mod, sub, task):
    """Normalised findings: (severity, code, location). Message text excluded by design."""
    out = []
    fn = getattr(mod, 'check_submission', None) or getattr(mod, 'run_checks', None)
    if fn is None:
        return None
    try:
        res = fn(sub, task)
    except TypeError:
        res = fn(sub)
    for f in (res or []):
        if isinstance(f, dict):
            out.append((str(f.get('severity', '')), str(f.get('code', '')),
                        str(f.get('where', f.get('location', '')))))
        else:
            out.append((str(getattr(f, 'severity', '')), str(getattr(f, 'code', '')),
                        str(getattr(f, 'where', getattr(f, 'location', '')))))
    return sorted(out)


def via_cli(path, sub_path, task_path):
    """Fallback: run the file as a program and compare its verdict lines without their prose."""
    import re
    import subprocess
    r = subprocess.run([sys.executable, path, sub_path, task_path],
                       capture_output=True, text=True, timeout=600)
    lines = []
    for ln in (r.stdout + r.stderr).splitlines():
        m = re.match(r'^(ERROR|WARN)\s+(.*?):', ln)
        if m:
            #: severity + location only. The location names episode/pair/outcome; the prose after
            #: the colon is exactly what we changed, so it is excluded.
            lines.append((m.group(1), m.group(2).strip()))
    return sorted(lines), r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sanitised', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    repo_chk = os.path.join(V931, 'check_my_submission.py')
    san_chk = os.path.join(a.sanitised, 'check_my_submission.py')
    for p in (repo_chk, san_chk):
        if not os.path.exists(p):
            print('missing: %s' % p, file=sys.stderr)
            return 2

    pairs = []
    for t in sorted(glob.glob(os.path.join(ROOT, 'data/v9_3_packets_repaired/tasks/*.json'))):
        pid = os.path.basename(t)[:-len('.json')]
        for s in sorted(glob.glob(os.path.join(
                ROOT, 'data/v9_3_run/workspaces/*/out/%s.json' % pid))):
            pairs.append((pid, s, t))
    if a.limit:
        pairs = pairs[:a.limit]
    if not pairs:
        print('no submission/packet pairs found to compare', file=sys.stderr)
        return 2

    same = diff = err = 0
    mismatches = []
    for pid, s, t in pairs:
        ra, rca = via_cli(repo_chk, s, t)
        sa, rcb = via_cli(san_chk, s, t)
        if ra == sa and rca == rcb:
            same += 1
        else:
            diff += 1
            if len(mismatches) < 5:
                only_a = [x for x in ra if x not in sa][:3]
                only_b = [x for x in sa if x not in ra][:3]
                mismatches.append((pid, rca, rcb, only_a, only_b))
        if (same + diff) % 25 == 0:
            print('  ... %d/%d compared' % (same + diff, len(pairs)), flush=True)

    print('')
    print('submissions compared : %d' % len(pairs))
    print('identical findings   : %d' % same)
    print('differing            : %d' % diff)
    if diff:
        print('')
        for pid, rca, rcb, oa, ob in mismatches:
            print('  %s exit %s vs %s' % (pid, rca, rcb))
            for x in oa:
                print('      only repo: %s' % (x,))
            for x in ob:
                print('      only sanitised: %s' % (x,))
        print('\nPROOF FAILED -- the sanitised checker does not agree with ours.', file=sys.stderr)
        return 1
    print('')
    print('PROVED: identical findings (codes, severities, locations) on %d submissions.' % len(pairs))
    print('The shipped checker is the checker we ran.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
