#!/usr/bin/env python3
"""Executable gates for the SARsmith migration. Brand-agnostic by construction.

packaging/MIGRATION_MAPPING.md states the exclusions in prose. Prose is not a gate: the
training owner pointed out that the mapping was 82 lines with nothing executable behind
it, and gated the part affecting their files before I gated mine. This is the repo-wide
form, built on their design decision, which is the load-bearing one:

    a test asserting the string 'covf' would have to be edited by the very substitution
    it exists to police, and a test the migration rewrites cannot police the migration.

So no gate here spells either brand. Each asserts a property that holds before and after
a correct rename and breaks under an incorrect one, in either direction.

BOTH GATES ARE DIFFERENTIAL, and the first version of this file was not. Run absolute,
`evidence_untouched` fired on two files already modified in the working tree before the
migration began, and `path_literals_resolve` reported 165 of 1,303 literals as broken --
historical experiment scripts naming data that was never committed or has since been
cleaned, plus string-concatenation prefixes like 'data/lingo3dmol_L1_v5_' that are not
paths at all. That is 165 confident false accusations from a check whose scope was wrong,
which is the defect this project spent the day removing, committed by me inside the gate
written to enforce the lesson.

So each gate measures CHANGE across the migration, never absolute cleanliness:
pre-existing breakage is not the migration's doing and is not this gate's business.

    python packaging/migration_gate.py --snapshot    # before the migration commit
    python packaging/migration_gate.py               # after; fails on any new breakage
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

ROSTER = ('evidence_untouched', 'path_literals_resolve')


SNAP = None


def _baseline(name):
    """The snapshot's entry for a gate, or None in snapshot mode."""
    return None if SNAP is None else SNAP.get(name, [])


def _run(*args):
    return subprocess.run(args, capture_output=True, text=True, cwd=REPO).stdout


def gate_evidence_untouched(report):
    """No file under data/ may be modified by the migration.

    This is the gate behind 'data/ is evidence'. It also catches the covft hazard without
    naming it: the corrupted result columns live in stored artifacts under data/, and a
    rename there shows up as a modified file. The execution gates cannot see that damage,
    because renamed columns are renamed consistently on both sides of a before/after
    comparison -- so this is the only gate that reaches it.
    """
    out = _run('git', 'status', '--porcelain', '--', 'data/')
    touched = sorted(l[3:] for l in out.splitlines() if l[:2] not in ('??', '!!'))
    base = _baseline('evidence_untouched')
    if base is None:
        return report('evidence_untouched', 'OK',
                      'snapshot: %d tracked file(s) under data/ already modified before '
                      'the migration; these are NOT its doing' % len(touched),
                      snapshot=touched)
    new = [f for f in touched if f not in base]
    if new:
        return report('evidence_untouched', 'FAIL',
                      '%d file(s) under data/ modified by the migration; evidence must be '
                      'byte-identical across it' % len(new), examples=new[:10])
    return report('evidence_untouched', 'OK',
                  'no file under data/ changed by the migration (%d were already modified '
                  'beforehand and still are)' % len(base))


def gate_path_literals_resolve(report):
    """Every data/ path literal in tracked code must name something that exists.

    Scoped per language, which is the training owner's correction to their own first
    version: a quoted-only scan found 19 of 47 references and passed cleanly over the
    launchers, the files the hazard is actually about, since a shell path carries no
    quotes. Widening to bare literals everywhere then matched ENGLISH -- a docstring's
    own 'data/...' ellipsis and the phrase 'the v9.3 data/sampling panels'. That is the
    opposite failure and worse in practice: a check that fires on prose gets switched
    off, taking its real coverage with it.
    """
    files = [f for f in _run('git', 'ls-files').splitlines()
             if f.endswith(('.py', '.sh', '.md', '.json')) and not f.startswith('data/')
             and f != 'packaging/migration_gate_baseline.json']
    pat_py = re.compile(r'''['"`](data/[A-Za-z0-9_./-]+)['"`]''')
    pat_sh = re.compile(r'(?<![\w/"\'-])(data/[A-Za-z0-9_./-]+)')
    # Prose files: BARE, but only with two or more segments after data/. The citation a
    # reviewer actually follows is bare -- READINESS.md writes "Record:
    # data/covf_adapters/real_inference/drugassist_v100_2026-12-24.json." with no quotes
    # or backticks at all -- so the quoted form missed it, which a plant proved before
    # this comment was written. Requiring two segments is what separates that from the
    # prose the training owner's widened scan tripped on: 'the v9.3 data/sampling panels'
    # has one segment and is rejected, the citation has three and is caught.
    pat_doc = re.compile(r'(?<![\w/"\'`-])(data/[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+)')
    missing, n = [], 0
    for f in files:
        try:
            text = open(os.path.join(REPO, f), encoding='utf-8').read()
        except (OSError, UnicodeDecodeError):
            continue
        # .md and .json are scanned in the QUOTED/BACKTICKED form only, never bare.
        # They carry the citations a human follows -- READINESS.md cites
        # data/covf_adapters/... as the provenance for a measured V100 record -- and
        # that one was outside this gate until the baseline owner's question sent me to
        # check instead of asserting that the mapping's prose covered it. Bare matching
        # here would reproduce the training owner's prose-matching failure at much
        # higher density, since these files are mostly prose.
        if f.endswith('.sh'):
            text = '\n'.join(re.sub(r'(?<!\\)#.*$', '', l) for l in text.splitlines())
            hits = pat_sh.findall(text)
        elif f.endswith(('.md', '.json')):
            hits = pat_py.findall(text) + pat_doc.findall(text)
        else:
            hits = pat_py.findall(text)
        for h in hits:
            n += 1
            root = h.split('${')[0].split('*')[0].rstrip('/.')
            if not root or root == 'data':
                continue
            probe = root
            while probe and probe != 'data' and not os.path.exists(os.path.join(REPO, probe)):
                probe = os.path.dirname(probe)
            if probe in ('', 'data'):
                missing.append('%s -> %s' % (f, h))
    missing = sorted(missing)
    base = _baseline('path_literals_resolve')
    if base is None:
        return report('path_literals_resolve', 'OK',
                      'snapshot: %d of %d data/ literal(s) already name nothing on disk '
                      '(historical scripts and concatenation prefixes); the migration must '
                      'not ADD to this set' % (len(missing), n), snapshot=missing)
    new = [m for m in missing if m not in base]
    if new:
        return report('path_literals_resolve', 'FAIL',
                      '%d data/ path literal(s) stopped resolving across the migration'
                      % len(new), examples=new[:10])
    return report('path_literals_resolve', 'OK',
                  '%d of %d data/ literal(s) unresolved, unchanged from the pre-migration '
                  'snapshot' % (len(missing), n))


def main():
    global REPO, SNAP
    REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    snap_path = os.path.join(REPO, 'packaging', 'migration_gate_baseline.json')
    taking = '--snapshot' in sys.argv
    if not taking:
        if not os.path.exists(snap_path):
            sys.exit('no baseline at %s; run --snapshot BEFORE the migration commit. '
                     'Without one these gates can only measure absolute cleanliness, '
                     'which is what made the first version of this file report 165 false '
                     'accusations.' % snap_path)
        SNAP = json.load(open(snap_path, encoding='utf-8'))
    results = []

    def report(name, status, detail, **extra):
        results.append(dict(name=name, status=status, detail=detail, **extra))
        print('[%-4s] %-22s %s' % (status, name, detail))
        for ex in extra.get('examples', []):
            print('       %s' % ex)

    gate_evidence_untouched(report)
    gate_path_literals_resolve(report)

    # Same discipline as the packaging verifier: a roster name with no verdict is a hole
    # in this gate, not a statement about the migration, so it fails rather than vanishes.
    emitted = {r['name'] for r in results}
    for name in ROSTER:
        if name not in emitted:
            report(name, 'FAIL', 'NO VERDICT WAS EMITTED')
    if taking:
        json.dump({r['name']: r.get('snapshot', []) for r in results},
                  open(snap_path, 'w', encoding='utf-8'), indent=1, sort_keys=True)
        print('baseline written: %s' % snap_path)
    bad = sum(1 for r in results if r['status'] == 'FAIL')
    print('\n%d gate(s), %d failed' % (len(results), bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
