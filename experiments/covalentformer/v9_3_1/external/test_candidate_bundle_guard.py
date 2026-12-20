#!/usr/bin/env python3
"""The bundle guard must FIRE. Plant contraband in the staging area and prove the build refuses.

WHY THIS TEST EXISTS. A guard that has never been seen to fail is indistinguishable from a guard that
cannot fail. `make_candidate_bundle.py` refuses to write a bundle that contains anything internal --
but every assertion in it is a regex, a hash comparison or a set difference, and every one of those
can be silently wrong: a pattern that never matches, a hash list that is empty because a path moved,
a closed-set check that compares the wrong two sets. The build would then print `wrote ...` and ship
the answer key.

So each plant below is a REAL failure mode, and the test asserts three things for each: the build
exits non-zero, it names the offending file, and **it writes no bundle** -- the staging area is gone
and any previous bundle is untouched. The last one matters most: a guard that detects contraband
after writing the output has not protected anything.

The plants, and the mechanism each one proves:

  1. the answer key itself          -> withheld by hash. The catastrophic case: by our own rule a
                                       candidate who has seen it must be re-qualified on a fresh
                                       item set, so shipping it voids the whole round.
  2. the answer key RENAMED         -> withheld by hash again, proving the check is on bytes and not
                                       on the filename -- which is how it would actually arrive.
  3. an excerpt of the answer key   -> withheld by CONTENT. Different bytes, different name, so the
                                       hash check cannot see it. This is the paste.
  4. the production estimate        -> the second withheld artifact: our cost and blocker analysis.
  5. an adjudication table          -> the verdict-row clause, in the exact shape that kept the
                                       page-rendering module out of this bundle.
  6. an internal path / paper id    -> the internal-reference clause on a document.
  7. a stray CSV                    -> the closed set and the extension allowlist. Nothing arrives in
                                       a bundle because a path matched.
  8. a verdict row INSIDE the       -> the verdict-row clause applies to EVERY file with no
     shipped checker                    exception. The two tools no longer have a blanket exemption
                                        from the internal-reference clause at all: their comments and
                                        docstrings are SANITISED on the way in and then checked with
                                        no exemption, and only a pinned list of references inside
                                        live string literals survives (TOOL_CODE_RESIDUE). This plant
                                        pins that the verdict-row clause was never part of any of
                                        that. An adjudication pasted into a checker comment is a
                                        plausible future edit, and it is the shape a contractor could
                                        game -- note that the sanitiser would NOT save us here, since
                                        it rewrites identifiers and not verdicts.
  9. a holdout paper's DOI          -> the holdout clause. A worked example built on a confirmation
                                       -cohort paper would train a candidate on the cohort the pilot
                                       measures against, and the contamination would be invisible
                                       afterwards.

Run directly, or under pytest:
    python3 experiments/covalentformer/v9_3_1/external/test_candidate_bundle_guard.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
BUILDER = os.path.join(HERE, 'make_candidate_bundle.py')
ANSWER_KEY = os.path.join(HERE, 'internal', 'QUALIFICATION_ANSWER_KEY.INTERNAL.md')
PROD_EST = os.path.join(HERE, 'internal', 'PRODUCTION_ESTIMATE.md')
PAGE_RENDER = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/page_render.py')


def run(out_dir: str, plant: list[str] | None = None) -> subprocess.CompletedProcess:
    # --pin-tool-code-residue accepts the references pinned in TOOL_CODE_RESIDUE, which sit inside a
    # shipped tool's LIVE STRING LITERALS and cannot be rewritten without breaking the clause-6b
    # program-identity proof. One of them names a confirmation-cohort paper, so the build refuses
    # without the flag -- correctly, it is a pending ruling. This test is about whether the PLANTS
    # are caught, so it opts in to the baseline rather than adjudicating that question here: a plant
    # that is caught only because an unrelated clause refuses first would prove nothing.
    cmd = [sys.executable, BUILDER, '--out', out_dir, '--pin-tool-code-residue']
    for p in plant or []:
        cmd += ['--plant', p]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def write(path: str, text: str) -> str:
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text)
    return path


def test_clean_build_succeeds(tmp: str) -> list[str]:
    """The control. A guard that refuses everything proves nothing either."""
    out = os.path.join(tmp, 'clean')
    r = run(out)
    fails = []
    if r.returncode != 0:
        fails.append('clean build failed: %s' % r.stderr.strip()[:400])
        return fails
    for want in ('RULES.md', 'EXTRACTION_INSTRUCTIONS.md', 'VOCABULARY_REFERENCE.md',
                 'QUALIFICATION_EXERCISE.md', 'README.md', 'BUNDLE_MANIFEST.json',
                 'verify_bundle.py', 'tools/check_my_submission.py', 'tools/outcome_semantics.py'):
        if not os.path.isfile(os.path.join(out, want)):
            fails.append('clean build is missing %s' % want)
    # And the bundle's own verifier must agree with the bundle it was shipped in.
    v = subprocess.run([sys.executable, os.path.join(out, 'verify_bundle.py')],
                       capture_output=True, text=True)
    if v.returncode != 0 or 'BUNDLE OK' not in v.stdout:
        fails.append('the bundle does not verify against its own manifest: %s'
                     % (v.stdout + v.stderr)[-400:])
    return fails


def test_guard_fires(tmp: str, name: str, planted: str, expect: str) -> list[str]:
    """Plant one piece of contraband; assert refusal, a named offender, and NO output."""
    out = os.path.join(tmp, name)
    # A previous good bundle must survive a failed build, so build one first and keep its listing.
    r0 = run(out)
    if r0.returncode != 0:
        return ['%s: could not build the baseline bundle: %s' % (name, r0.stderr[-300:])]
    before = sorted(os.listdir(out))

    rel_dst, _, src_p = planted.partition('=')
    if not src_p:
        rel_dst, src_p = os.path.basename(planted), planted
    r = run(out, [planted])
    fails = []
    if r.returncode == 0:
        fails.append('%s: THE BUILD SUCCEEDED with %s planted. The guard did not fire.'
                     % (name, os.path.basename(planted)))
    msg = r.stderr + r.stdout
    if 'NOT WRITTEN' not in msg:
        fails.append('%s: the build did not say it refused to write.' % name)
    if not re.search(expect, msg):
        fails.append('%s: the refusal does not name the offender (looked for %r) -- got: %s'
                     % (name, expect, msg[-500:]))
    if rel_dst not in msg and os.path.basename(rel_dst) not in msg:
        fails.append('%s: the refusal does not name the planted file %r.' % (name, rel_dst))
    if os.path.isdir(out + '.staging'):
        fails.append('%s: the staging directory survived a refused build -- a half-verified bundle '
                     'is on disk and can be shipped.' % name)
    if sorted(os.listdir(out)) != before:
        fails.append('%s: the refused build modified the previous bundle.' % name)
    # An at-path plant overwrites a file the bundle legitimately holds, so presence is not the test
    # -- the test is that the bundle on disk is still the clean one, byte for byte.
    live = os.path.join(out, rel_dst)
    if os.path.isfile(live) and open(live, 'rb').read() == open(src_p, 'rb').read():
        fails.append('%s: THE PLANTED BYTES ARE IN THE OUTPUT.' % name)
    return fails


def main() -> int:
    tmp = tempfile.mkdtemp(prefix='bundle_guard_')
    fails: list[str] = []
    try:
        fails += test_clean_build_succeeds(tmp)

        # 1. The answer key, as it is.
        fails += test_guard_fires(tmp, 'plant_key', ANSWER_KEY, r'WITHHELD BY (HASH|NAME)')

        # 2. The answer key, renamed to something innocuous. Bytes, not filenames.
        renamed = write(os.path.join(tmp, 'notes_for_reviewers.md'),
                        open(ANSWER_KEY, encoding='utf-8').read())
        fails += test_guard_fires(tmp, 'plant_renamed', renamed, r'WITHHELD BY HASH')

        # 3. An EXCERPT. Different bytes, different name: only a content check can see this.
        key_lines = [ln.strip() for ln in open(ANSWER_KEY, encoding='utf-8').read().splitlines()
                     if len(ln.strip()) >= 90 and ln.strip()[0] not in '#|<-*']
        excerpt = write(os.path.join(tmp, 'extra_guidance.md'),
                        '# Extra guidance\n\n' + '\n\n'.join(key_lines[:6]) + '\n')
        fails += test_guard_fires(tmp, 'plant_excerpt', excerpt, r'WITHHELD BY CONTENT')

        # 4. The internal cost and blocker analysis.
        fails += test_guard_fires(tmp, 'plant_estimate', PROD_EST, r'WITHHELD BY (HASH|NAME)')

        # 5. An adjudication table, in the shape that excluded the page-rendering module. Use the
        #    real module when it is present, so this also asserts that it would be refused if anyone
        #    ever added it to the shippable set.
        if os.path.isfile(PAGE_RENDER):
            fails += test_guard_fires(tmp, 'plant_verdicts', PAGE_RENDER, r'VERDICT ROW')
        else:
            synthetic = write(os.path.join(tmp, 'verdicts.md'),
                              "| record | reader |\n|---|---|\n"
                              "| doc_121876/e2/p0 | a09 |\n| doc_13344/e0/p4 | a03 |\n")
            fails += test_guard_fires(tmp, 'plant_verdicts', synthetic, r'VERDICT ROW')

        # 6. A document carrying an internal paper id and a repository path.
        internal_ref = write(os.path.join(tmp, 'handover.md'),
                             '# Handover\n\nSee doc_129713 and the table under '
                             'data/v9_3_audit200/ for the rest.\n')
        fails += test_guard_fires(tmp, 'plant_ref', internal_ref, r'INTERNAL REFERENCE')

        # 7. A stray table. Nothing arrives in a bundle because a path matched.
        stray = write(os.path.join(tmp, 'rows.csv'), 'paper,pairs\nx,1\n')
        fails += test_guard_fires(tmp, 'plant_csv', stray, r'CLOSED SET|EXTENSION')

        # 8. A verdict row inside the shipped checker, at its own bundle path, so it is checked as
        #    a VERBATIM TOOL. The exemption covers the internal-reference clause only; if it ever
        #    widened to the verdict-row clause, this plant would ship and nothing would object.
        checker_src = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/check_my_submission.py')
        tainted = write(os.path.join(tmp, 'tainted_checker.py'),
                        open(checker_src, encoding='utf-8').read()
                        + "\n# doc_121876/e2/p0 was called a fault by a09; doc_13344/e0/p4 by a03.\n")
        fails += test_guard_fires(tmp, 'plant_verdict_in_tool',
                                  'tools/check_my_submission.py=' + tainted, r'VERDICT ROW')

        # 9. A worked example drawn from a paper the pilot has not yet been measured on. The cohort
        #    file is read for identifiers only; nothing about these papers' contents is touched.
        import json as _json
        cohort = _json.load(open(os.path.join(
            REPO, 'data/v9_3_1_confirm/COHORT_FRESH_25.json'), encoding='utf-8'))['papers']
        doi = next((p['doi'] for p in cohort if (p.get('doi') or '').strip()), None)
        pid = next((p['paper_id'] for p in cohort if p.get('paper_id')), None)
        if doi:
            item = write(os.path.join(tmp, 'extra_item.md'),
                         '# S13 — another worked example\n\nTaken from %s. What should '
                         '`observed_direction` be?\n' % doi)
            fails += test_guard_fires(tmp, 'plant_holdout_doi', item, r'HOLDOUT PAPER')
        if pid:
            item2 = write(os.path.join(tmp, 'extra_item_2.md'),
                          '# S14\n\nThe record on %s, episode 2.\n' % pid)
            fails += test_guard_fires(tmp, 'plant_holdout_id', item2,
                                      r'HOLDOUT PAPER|INTERNAL REFERENCE')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for f in fails:
        print('FAIL  %s' % f)
    print('\n%s' % ('ALL GUARD CHECKS PASSED -- the build refuses every plant and writes nothing'
                    if not fails else '%d failure(s)' % len(fails)))
    return 1 if fails else 0


def test_bundle_guard():
    """pytest entry point."""
    assert main() == 0


if __name__ == '__main__':
    raise SystemExit(main())
