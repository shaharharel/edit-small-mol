#!/usr/bin/env python3
"""Executable gates for the SARsmith migration. Brand-agnostic by construction.

packaging/MIGRATION_MAPPING.md states the exclusions in prose. Prose is not a gate: the
training owner pointed out that the mapping was 82 lines with nothing executable behind
it, and gated the part affecting their files before I gated mine. This is the repo-wide
form, built on their design decision, which is the load-bearing one:

    a test asserting the string 'sars' would have to be edited by the very substitution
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

ROSTER = ('evidence_untouched', 'path_literals_resolve', 'assembled_paths_resolve', 'no_orphan_heredocs')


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


# Directory roots the migration must leave alone, so a literal naming one must still
# resolve afterwards. `experiments/` is here because scoping this gate to data/ is what
# let the rename break 499 references across 309 files while all three gates reported
# clean: experiments/covalentformer/ was a preserved directory by decision, written into
# the mapping, and the gate never looked at it. A test caught it. The rule existed and
# its scope did not, which is the same defect as a check whose scope moves with the thing
# it checks, one level up.
PRESERVED_ROOTS = ('data/', 'experiments/')
_ROOT_NAMES = frozenset(r.rstrip('/') for r in PRESERVED_ROOTS)
_ROOTS = '(?:' + '|'.join(r.replace('/', '/') for r in PRESERVED_ROOTS) + ')'


def gate_path_literals_resolve(report):
    """Every path literal under a PRESERVED_ROOTS directory must name something real.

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
    pat_py = re.compile(r'''['"`](''' + _ROOTS + r'''[A-Za-z0-9_./-]+)['"`]''')
    pat_sh = re.compile(r'(?<![\w/"\'-])(' + _ROOTS + r'[A-Za-z0-9_./-]+)')
    # Prose files: BARE, but only with two or more segments after data/. The citation a
    # reviewer actually follows is bare -- READINESS.md writes "Record:
    # data/covf_adapters/real_inference/drugassist_v100_2026-12-24.json." with no quotes
    # or backticks at all -- so the quoted form missed it, which a plant proved before
    # this comment was written. Requiring two segments is what separates that from the
    # prose the training owner's widened scan tripped on: 'the v9.3 data/sampling panels'
    # has one segment and is rejected, the citation has three and is caught.
    pat_doc = re.compile(r'(?<![\w/"\'`-])(' + _ROOTS + r'[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+)')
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
            # The sentinel is every preserved root, not the literal string 'data'. With
            # 'data' hardcoded here, widening the three regexes above was INERT: a
            # planted experiments/sarsmith/... path walked up to 'experiments', which
            # exists, so the loop stopped one level short of the sentinel and the hit
            # was dropped. The gate then reported 2184 literals scanned against 1686
            # before -- a number that rises and means nothing, which is this project's
            # standing failure mode wearing the fix's clothes. Caught by re-planting
            # the exact defect the widening was for.
            if not root or root in _ROOT_NAMES:
                continue
            probe = root
            while probe and probe not in _ROOT_NAMES and not os.path.exists(
                    os.path.join(REPO, probe)):
                probe = os.path.dirname(probe)
            if probe == '' or probe in _ROOT_NAMES:
                missing.append('%s -> %s' % (f, h))
    missing = sorted(missing)
    base = _baseline('path_literals_resolve')
    if base is None:
        return report('path_literals_resolve', 'OK',
                      'snapshot: %d of %d preserved-root literal(s) already name nothing on disk '
                      '(historical scripts and concatenation prefixes); the migration must '
                      'not ADD to this set' % (len(missing), n), snapshot=missing)
    new = [m for m in missing if m not in base]
    if new:
        return report('path_literals_resolve', 'FAIL',
                      '%d preserved-root path literal(s) stopped resolving across the migration'
                      % len(new), examples=new[:10])
    return report('path_literals_resolve', 'OK',
                  '%d of %d preserved-root literal(s) unresolved, unchanged from the pre-migration '
                  'snapshot' % (len(missing), n))


def gate_assembled_paths_resolve(report):
    """A path built from segments never contains the path, so no literal scan can see it.

    The baselines owner's finding, and a sibling class to the 499: the migration rewrote
    the bare string 'covalentformer' inside

        os.path.join(repo, 'experiments', 'covalentformer', 'v9_3_1', ...)

    producing experiments/sarsmith/v9_3_1/..., which does not exist because experiments/
    is preserved evidence. The string 'experiments/sarsmith' appears NOWHERE in that
    source, so path_literals_resolve cannot reach it at any regex width -- it counts
    literals and this is not a literal. Ten sites repo-wide; eight were still broken
    after the migration and passed every gate, including the one widened that afternoon
    for exactly this defect class.

    Reconstructs each run of consecutive quoted segments inside a join( call and checks
    the runs that begin at a preserved root: the same resolve question, asked of a shape
    the other gate is structurally blind to.
    """
    files = [f for f in _run('git', 'ls-files').splitlines() if f.endswith('.py')
             and not f.startswith('data/')]
    seg_run = re.compile(r'join\(([^()]*)\)', re.S)
    quoted = re.compile('[\'"]([A-Za-z0-9_.-]+)[\'"]')
    missing, n = [], 0
    for f in files:
        try:
            text = open(os.path.join(REPO, f), encoding='utf-8').read()
        except (OSError, UnicodeDecodeError):
            continue
        for call in seg_run.findall(text):
            segs = quoted.findall(call)
            # Keep only a run that STARTS at a preserved root. Anything else is a
            # relative fragment whose base cannot be known without executing the file,
            # and guessing it is how a checker starts reporting on prose.
            while segs and segs[0] not in _ROOT_NAMES:
                segs = segs[1:]
            if len(segs) < 2:
                continue
            n += 1
            rel = '/'.join(segs)
            probe = rel
            while probe and probe not in _ROOT_NAMES and not os.path.exists(
                    os.path.join(REPO, probe)):
                probe = os.path.dirname(probe)
            if probe == '' or probe in _ROOT_NAMES:
                missing.append('%s -> %s' % (f, rel))
    missing = sorted(set(missing))
    base = _baseline('assembled_paths_resolve')
    if base is None:
        return report('assembled_paths_resolve', 'OK',
                      'snapshot: %d of %d assembled path(s) from a preserved root already '
                      'name nothing on disk' % (len(missing), n), snapshot=missing)
    fresh = [m for m in missing if m not in base]
    if fresh:
        return report('assembled_paths_resolve', 'FAIL',
                      '%d assembled path(s) stopped resolving across the migration'
                      % len(fresh), examples=fresh[:10])
    return report('assembled_paths_resolve', 'OK',
                  '%d of %d assembled path(s) unresolved, unchanged from the snapshot'
                  % (len(missing), n))


def gate_no_orphan_heredocs(report):
    """No shell file may contain a line that is only a heredoc terminator.

    The training owner's discriminator, and it is theirs because their first form was
    wrong in the instructive way: `grep -c "PYEOF'$"` also counts the LEGITIMATE opener,
    since `python - <<'PYEOF'` ends in exactly those characters, so it reported two stray
    terminators in a file they had just repaired. A detector that counts the healthy case
    alongside the sick one is the drifted-scope family arriving inside the tool built to
    catch it. The discriminator is a line that is ONLY a terminator.

    This gate exists because the migration is a 481-file text substitution and that is the
    edit that leaves debris. `bash -n` passes over it -- the stray quote opens a shell
    string that swallows the orphaned block -- so a parse check cannot stand in. Treating
    it as a class rather than an instance is what found the second one: stage 2 carried
    the same defect, with an old single-step report block the two-point rewrite had
    replaced and never deleted.

    LIMIT OF WHAT I VERIFIED, stated because the first version of this message claimed
    more. It said 'bash -n cannot see these'. I planted two forms of the debris and
    `bash -n` caught BOTH -- the stray quote left something unbalanced at EOF each time,
    and I could not construct a case it passes over. So the added coverage over `bash -n`
    rests on the training owner's measurement of their own file, where the quote opened a
    string that downstream content closed, and NOT on any plant of mine. The gate is
    worth having either way: it names the debris directly instead of reporting a syntax
    error two lines later, and it still fires when a future edit does balance the quote.
    But a gate asserting a comparison its own tests never made is the thing this file
    exists to prevent.

    COMMENT AND HEREDOC-BODY AWARENESS. I first measured this blindness and ACCEPTED it,
    reasoning that a token rename cannot introduce a quoted block whose continuation is a
    heredoc tag. The baseline owner's argument beat that one, and it is about cost rather
    than reachability: **a false positive in a damage report costs more than a false
    negative in a style check**, because this gate's whole purpose is telling someone
    their file is damaged, and a gate that cries debris at an intact file teaches its
    reader to stop believing it.

    So I wrote the test instead of the note, and the test found a real false positive the
    manual probes had missed. The original implementation COUNTED openers against
    terminator-looking lines; with one opener and the tag appearing twice -- once inside
    the heredoc body, once as the real terminator -- the body occurrence consumed the
    budget and THE REAL TERMINATOR was reported as debris. Replaced by tracking heredoc
    state, so a line is only a terminator when a heredoc with that tag is open.

    Their mechanism is what made it reachable after all: their own blindness had not
    bitten either, until they wrote the comment that bit it -- written while explaining
    the fix, which is exactly when a person reaches for the literal they just removed.
    """
    files = [f for f in _run('git', 'ls-files').splitlines() if f.endswith('.sh')]
    pat_open = re.compile(r"<<-?\s*'?([A-Za-z_][A-Za-z0-9_]*)'?")
    orphans = []
    for f in files:
        try:
            lines = open(os.path.join(REPO, f), encoding='utf-8').read().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        # Track heredoc state instead of counting. Counting was wrong and a test caught
        # it: with one opener and the tag appearing twice -- once inside the body, once
        # as the real terminator -- the body occurrence consumed the budget and THE REAL
        # TERMINATOR was reported as debris. A false accusation against an intact file,
        # which is the direction that costs the most in a damage report.
        pending = []          # tags opened on this line, not yet closed
        inside = None         # tag currently being closed
        for i, l in enumerate(lines, 1):
            bare = l.strip()
            if inside is not None:
                if bare == inside or bare == inside + "'":
                    # The real terminator. A trailing quote here is still debris.
                    if bare.endswith("'"):
                        orphans.append('%s:%d  %s' % (f, i, bare))
                    inside = None
                continue
            if pending:
                inside = pending.pop(0)
            opened = pat_open.findall(l)
            if opened:
                pending.extend(opened)
                if inside is None:
                    inside = pending.pop(0)
                continue
            m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)'", bare)
            if m and bare.rstrip("'").isupper():
                # A terminator-with-stray-quote outside any heredoc: debris.
                orphans.append('%s:%d  %s' % (f, i, bare))
    base = _baseline('no_orphan_heredocs')
    if base is None:
        return report('no_orphan_heredocs', 'OK',
                      'snapshot: %d orphan terminator(s) across %d shell file(s)'
                      % (len(orphans), len(files)), snapshot=sorted(orphans))
    new = [o for o in orphans if o not in base]
    if new:
        return report('no_orphan_heredocs', 'FAIL',
                      '%d orphan heredoc terminator(s) introduced' % len(new),
                      examples=new[:10])
    return report('no_orphan_heredocs', 'OK',
                  '%d shell file(s), no orphan terminator introduced' % len(files))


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
    gate_assembled_paths_resolve(report)
    gate_no_orphan_heredocs(report)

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
