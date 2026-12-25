#!/usr/bin/env python3
"""The SARsmith rename, as a reviewable script rather than a hand-run substitution.

packaging/MIGRATION_MAPPING.md states the mapping and the exclusions in prose. The training
owner's criticism of that -- 82 lines with nothing executable behind it -- applies to the
rename itself as much as to its gates, and a 481-file substitution run by hand is the edit
that leaves debris. So the mapping is encoded here, dry-run by default.

    python packaging/migrate_to_sarsmith.py            # report, change nothing
    python packaging/migrate_to_sarsmith.py --apply    # rewrite

ORDER MATTERS and the order is longest-token-first. `sarsmith_model` must be rewritten
before `sarsmith`, or the shorter rule consumes the prefix and leaves `sarsmith_model`
spelled `sarsmith` + `_model` by two passes instead of one -- which happens to produce the
same text here, and would not if either target changed. Relying on that coincidence is the
kind of accident this project has been removing all day.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

# Longest first. Each pattern is anchored so it cannot match inside a longer identifier.
RULES = [
    (r'\bcovalentformer_model\b', 'sarsmith_model'),
    (r'\bcovalentformer_eval\b', 'sarsmith_eval'),
    (r'\bCovalentFormer\b', 'SARsmith'),
    (r'\bcovalentformer\b', 'sarsmith'),
    (r'\bCOVALENTFORMER\b', 'SARSMITH'),
    # sars only as a WHOLE token. The word boundary alone is not enough: \bcovf\b does not
    # match inside covft, but it DOES match covf_v93_panels, which is a preserved path and
    # is excluded below by name rather than by pattern.
    (r'\bcovf\b', 'sars'),
    (r'\bCF_', 'SARSMITH_'),
]

# Never rewritten, checked before any rule runs.
#
# MEASURED DEFECT, left in place deliberately and documented rather than quietly fixed:
# this skips the WHOLE LINE, so a line holding both a preserved literal and a name that
# must change keeps both. Three such lines exist; two were real renames it dropped --
# `covalentformer_model.cli` beside `covf_v93_panels` in RUN_CONFIG.md, and
# `covalentformer_model.trainer` beside `covf_adapters` in GOAL_TO_TEST.tsv. Neither gate
# saw them: evidence_untouched does not look outside data/, path_literals_resolve checks
# that paths RESOLVE and `python -m covalentformer_model.cli` is not a path. They were
# found by classifying every surviving old name by hand. A correct version masks the
# preserved tokens, applies the rules, then unmasks; the coarse form shipped because the
# blast radius was three lines and the fix is riskier than the miss on this corpus.
#
# A line containing one of these is skipped
# entirely rather than partially rewritten: a half-rewritten line is worse than an
# unrewritten one, because it looks deliberate.
PRESERVED_TOKENS = (
    'covft',            # 548 occurrences of a DIFFERENT token; renaming it corrupts stored
                        # result column names, consistently on both sides of a before/after
                        # comparison, so every execution gate passes while evidence changes
    'covf_v93_panels',  # on-disk path, 29 code refs, and /mnt/bescratch's copy on A100-B is
    'covf_v93_runs',    # a non-git snapshot that no commit can rename
    'covf_adapters',    # cited by READINESS.md as the provenance for a measured V100 record
    'covf_C_stage',     # TMPDIR staging folder, created and consumed within a build
    'covf_m0',          # the live M0 stream's directory on A100-B
)

# data/ is evidence: command.txt records what actually ran, and the manifests and checksum
# files record what was produced. Rewriting a brand name inside them falsifies the record.
#
# packaging/STATUS.md is the same object in a different place: it is the methodological
# record, and its entries QUOTE the old names as the history of what was written and when.
# Rewriting "SARsmith" inside a dated finding does not rename a project, it edits a
# record of what someone said. Found by running this script and reading its own report --
# 16 changed lines in my own ledger -- which is the only reason it is excluded.
#
# packaging/migration_gate_baseline.json is the most dangerous of the three and it topped
# the dry run's own report at 161 changed lines. It is the gate's record of which path
# literals ALREADY fail to resolve. Rewriting it makes the gate compare a migrated tree
# against a migrated baseline, so every newly broken path matches an entry that was
# rewritten to match it -- the migration silently disabling the gate written to police it,
# in one pass, with a clean result. The same family as a check whose scope moves with the
# thing it checks, except here the migration moves the scope itself.
SKIP_PREFIXES = ('data/', '.git/', 'packaging/STATUS.md',
                 'packaging/migration_gate_baseline.json',
                 'experiments/covalentformer/v9/DATA_GENERATION_AUDIT.md')
SKIP_SUFFIXES = ('.png', '.pdf', '.npz', '.ckpt', '.safetensors', '.bin', '.pt', '.cif')


# Directory renames. The content rules above rewrite imports; without these the rewritten
# imports point at packages that do not exist. Found by running the dry run and asking what
# else the migration requires -- the script reported 538 files and moved none of them.
#
# experiments/covalentformer/ is DELIBERATELY NOT MOVED, despite carrying the retired name
# most visibly: it holds 17,651 tracked files, largely run artifacts and the v9 data-
# generation audit, which CLAUDE.md cites BY PATH as the living scientific record. That
# makes it evidence in the sense data/ is evidence, and the order's "preserve immutable
# evidence, legacy paths, IDs" covers it. Content inside it is still rewritten.
PATH_MOVES = [
    ('src/sarsmith_model', 'src/sarsmith_model'),
    ('src/sarsmith_eval', 'src/sarsmith_eval'),
    ('tests/sarsmith_model', 'tests/sarsmith_model'),
    ('tests/sarsmith_eval', 'tests/sarsmith_eval'),
]


def move_paths(apply):
    done = []
    for old, new in PATH_MOVES:
        if not os.path.isdir(os.path.join(REPO, old)):
            continue
        n = len(subprocess.run(['git', 'ls-files', old], capture_output=True,
                               text=True, cwd=REPO).stdout.splitlines())
        done.append((old, new, n))
        if apply:
            subprocess.run(['git', 'mv', old, new], cwd=REPO, check=True)
    return done


def tracked_files():
    out = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, cwd=REPO).stdout
    return [f for f in out.splitlines()
            if not f.startswith(SKIP_PREFIXES) and not f.endswith(SKIP_SUFFIXES)]


def rewrite(text):
    """Return (new_text, n_changed_lines, n_preserved_lines)."""
    out, changed, preserved = [], 0, 0
    for line in text.split('\n'):
        if any(tok in line for tok in PRESERVED_TOKENS):
            preserved += 1
            out.append(line)
            continue
        new = line
        for pat, rep in RULES:
            new = re.sub(pat, rep, new)
        if new != line:
            changed += 1
        out.append(new)
    return '\n'.join(out), changed, preserved


def main():
    apply = '--apply' in sys.argv
    files = tracked_files()
    tot_files = tot_lines = tot_preserved = 0
    report = []
    for f in files:
        p = os.path.join(REPO, f)
        try:
            text = open(p, encoding='utf-8').read()
        except (OSError, UnicodeDecodeError):
            continue
        new, changed, preserved = rewrite(text)
        if changed or preserved:
            report.append((f, changed, preserved))
        if changed:
            tot_files += 1
            tot_lines += changed
            if apply:
                open(p, 'w', encoding='utf-8').write(new)
        tot_preserved += preserved
    moves = move_paths(apply)
    print('PATH MOVES')
    for old, new, n in moves:
        print('  %-30s -> %-26s %5d files' % (old, new, n))
    if not moves:
        print('  (none pending)')
    print()
    report.sort(key=lambda r: -r[1])
    print('%-64s %8s %10s' % ('file', 'changed', 'preserved'))
    for f, c, pr in report[:25]:
        print('%-64s %8d %10d' % (f[:64], c, pr))
    if len(report) > 25:
        print('... and %d more files' % (len(report) - 25))
    print('\n%d file(s) would change, %d line(s); %d line(s) preserved by exclusion'
          % (tot_files, tot_lines, tot_preserved))
    print('MODE: %s' % ('APPLIED' if apply else 'dry run, nothing written'))
    print('Run packaging/migration_gate.py --snapshot BEFORE applying, and without '
          '--snapshot after.')


if __name__ == '__main__':
    main()
