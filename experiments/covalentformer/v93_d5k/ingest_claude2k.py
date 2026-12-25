#!/usr/bin/env python3
"""Ingest CF-v93-Claude-2K through the SAME pipeline as CF-v93-GPT-3K.

The point of this file is that it contains no data logic. Eligibility, structural resolution,
numeric parsing, dedup, unit consistency and hypothesis roles are all decided by the production
modules, unmodified and in the same order the 3k campaign ran them:

    ingest.py  ->  export_review_package.py   (records -> rows -> structures, via answer key)
               ->  unit_consistency.py        (unit_self_contradiction)
               ->  stage_dedup               (content identity, not ids)
               ->  stage_normalise           (outcome_semantics.parse_value)
               ->  stage_change_quote        (quote vs constructed prose)
               ->  stage_filter              (use_structural / use_quantitative / use_design_reasoning)
               ->  hypothesis_role_backfill.py
    build_tables.py                           (linked tables, duplicate readings preserved)
    export_tables.py                          (Zstandard parquet)

This driver is the staging shim only, and it mirrors ingest_prod3000.py: the two cohorts are
STORED differently (the 3k in `work/results/<session>/answers/` plus `dist/*.zip` packets, the
Claude cohort in `workspaces/<ws>/answers/` plus `workspaces/<ws>/tasks/`), so something has to
present each of them in the layout ingest.py globs. Symlinks only -- the originals under
data/v93_claude_cohort/workspaces are never copied, rewritten or touched, and nothing is ever
written inside `answers/`.

THREE DEPARTURES FROM THE 3k RUN, STATED BECAUSE THEY ARE VISIBLE IN THE OUTPUT
------------------------------------------------------------------------------
1. ONE BATCH, NOT SEVEN. The 3k ran in seven batches and its cumulative dedup index therefore
   marks a repeat seen in an earlier batch `dup_of_batch` and one seen again inside a batch
   `dup_in_batch`. The Claude campaign had no batch structure, so it ingests as a single batch
   and its 75 internal duplicate readings land as `dup_in_batch`. The two tokens mean the same
   thing -- this pair identity has been seen before -- and the engine-independent predicate is
   `duplicate_status != 'first'`. No count in either cohort should be built on one token alone.

2. A SEPARATE DEDUP INDEX. Claude's index is NOT seeded from the 3k's, so a pair identity that
   occurs in both cohorts is `first` in each. Running one shared index would mark every
   cross-engine recurrence as a Claude duplicate and silently delete the shared-300 overlap that
   Workstream 3 exists to measure. Cross-engine overlap is a separate measurement on the
   finished tables, not a side effect of ingestion order.

3. THE ANSWER KEY WAS REBUILT. The Claude cohort was staged without one; see
   build_claude_answer_key.py, which reproduces the GPT key exactly on all 300 shared papers
   (300 identical / 0 different) before writing any fresh-paper entry.
"""
from __future__ import annotations

import argparse, glob, hashlib, json, os, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
V931 = os.path.join(HERE, '..', 'v9_3_1')
INGEST = os.path.join(V931, 'ingest.py')
BUILD = os.path.join(V931, 'build_tables.py')
EXPORT = os.path.join(V931, 'export_tables.py')
MERGE = os.path.join(V931, 'merge_production.py')


def log(m): print(m, flush=True)


def _link(target, link):
    """Idempotent symlink. Returns True if it had to be created or repointed."""
    target = os.path.abspath(target)
    if os.path.islink(link):
        if os.path.realpath(link) == os.path.realpath(target):
            return False                 # already correct; a re-run is not a duplicate
        os.unlink(link)
    elif os.path.exists(link):
        os.unlink(link)
    os.symlink(target, link)
    return True


def stage(cohort, stagedir):
    """Symlink submissions and packets into the layouts the pipeline globs.

    TWO ROOTS, BECAUSE THE TWO STAGES GLOB DIFFERENTLY -- and the 3k run had two as well.

      ingest.py / export_review_package.py globs `<cohort>/workspaces/*/out/*__a.json`:
          <stage>/workspaces/<ws>/out/<paper>__a.json

      build_tables.py globs `<cohort>/**/*__a.json` and then keys its checker-status join on
      the submission's IMMEDIATE PARENT DIRECTORY, `os.path.basename(os.path.dirname(f))`.
      Under the `workspaces/<ws>/out/` layout that parent is literally `out`, so the join
      misses every row and every reading silently becomes checker_status='unknown'. Since
      merge_production.py requires `checker_status == 'passed'` for use_structural, the whole
      eligibility view then comes out as ZERO -- measured, before this was fixed: status
      loaded for 2,373 readings, 0 joined, use_structural / use_quantitative /
      use_design_reasoning all 0. The 3k run did not hit it because its build_tables root is
      flat per batch (`<batch>/extractor_NNN/<paper>__a.json`), where that parent IS the
      session. So the same flat shape is staged for build_tables:
          <stage>/_bt/<ws>/<paper>__a.json

      Both roots are symlinks onto the same originals; nothing is copied and nothing under
      data/v93_claude_cohort/workspaces is written to.

    packets:     <cohort>/workspaces/<ws>/tasks/<paper>.json
              -> <stage>/tasks/<paper>.json      (flat; a duplicated paper ships one packet)
    """
    n_ws = n_sub = n_meta = n_task = n_task_dup = 0
    tasks_dir = os.path.join(stagedir, 'tasks')
    os.makedirs(tasks_dir, exist_ok=True)
    seen_packets = set()
    for ws in sorted(os.listdir(os.path.join(cohort, 'workspaces'))):
        ans = os.path.join(cohort, 'workspaces', ws, 'answers')
        if not os.path.isdir(ans):
            continue
        n_ws += 1
        out_dir = os.path.join(stagedir, 'workspaces', ws, 'out')
        bt_dir = os.path.join(stagedir, '_bt', ws)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(bt_dir, exist_ok=True)
        for fn in sorted(os.listdir(ans)):
            if not fn.endswith('.json'):
                continue
            if fn.endswith('.meta.json'):
                n_meta += 1
                continue
            paper = fn[:-5]
            target = os.path.join(ans, fn)
            _link(target, os.path.join(out_dir, '%s__a.json' % paper))
            _link(target, os.path.join(bt_dir, '%s__a.json' % paper))
            n_sub += 1
        tsk = os.path.join(cohort, 'workspaces', ws, 'tasks')
        for fn in sorted(os.listdir(tsk) if os.path.isdir(tsk) else []):
            if not fn.endswith('.json'):
                continue
            dest = os.path.join(tasks_dir, fn)
            # A packet already linked by an EARLIER WORKSPACE in this same pass is one of the
            # 75 duplicated papers. A link left by a previous RUN is not: counting those as
            # duplicates reported '0 distinct packets (2,373 seen again)' on a re-run, which
            # is a statement about staging history, not about the cohort.
            if fn in seen_packets:
                n_task_dup += 1
                continue
            seen_packets.add(fn)
            _link(os.path.join(tsk, fn), dest)
            n_task += 1
    return dict(workspaces=n_ws, submissions=n_sub, meta_sidecars_left_in_place=n_meta,
                distinct_packets=n_task, packets_seen_again=n_task_dup)


def sh(cmd, what):
    log('  $ ' + ' '.join(os.path.relpath(c, REPO) if c.startswith('/') and os.path.exists(c)
                          else c for c in cmd))
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    for ln in (p.stdout or '').strip().splitlines()[-24:]:
        log('    ' + ln)
    if p.returncode != 0:
        log('    ! STDERR ' + (p.stderr or '').strip()[-2500:])
        sys.exit('%s FAILED rc=%d' % (what, p.returncode))
    return p.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', default='data/v93_claude_cohort')
    ap.add_argument('--out', default='data/v93_claude2k_ingest')
    ap.add_argument('--stage', default=None)
    ap.add_argument('--answer-key',
                    default='data/v93_claude_cohort/ANSWER_KEY_DO_NOT_SHIP.json')
    ap.add_argument('--status-csv', default='data/v93_claude_cohort/timing_and_status.csv')
    ap.add_argument('--batch', default='claude_1')
    ap.add_argument('--max-papers-without-key', type=int, default=2,
                    help='doc_12989 and doc_17814 have ChEMBL compound_records but no '
                         'compound_structures rows, so every SMILES is NULL and the answer-key '
                         'coverage guard cannot reach them. GPT-3K carries exactly two of the '
                         'same (doc_16085, doc_15069). Declared, not silenced: their pairs are '
                         'ingested and carry use_structural=0.')
    ap.add_argument('--stage-only', action='store_true')
    a = ap.parse_args()

    cohort = os.path.abspath(a.cohort)
    out = os.path.abspath(a.out)
    stagedir = os.path.abspath(a.stage or os.path.join(out, '_stage'))
    os.makedirs(out, exist_ok=True)
    os.makedirs(stagedir, exist_ok=True)

    log('staging submissions and packets (symlinks; originals untouched) ...')
    st = stage(cohort, stagedir)
    log('  %(workspaces)d workspaces | %(submissions)d submissions | '
        '%(distinct_packets)d distinct packets (%(packets_seen_again)d seen again) | '
        '%(meta_sidecars_left_in_place)d sidecars left in place' % st)

    man = dict(cohort=cohort, stage=stagedir, out=out, batch=a.batch,
               staged_at=datetime.datetime.now().isoformat(timespec='seconds'),
               staging=st, answer_key=os.path.abspath(a.answer_key),
               answer_key_sha256=hashlib.sha256(
                   open(a.answer_key, 'rb').read()).hexdigest()
               if os.path.exists(a.answer_key) else None)
    json.dump(man, open(os.path.join(out, 'STAGE_MANIFEST.json'), 'w'), indent=1)
    if a.stage_only:
        log('staged only, as asked.'); return

    batch_out = os.path.join(out, a.batch)
    os.makedirs(batch_out, exist_ok=True)
    log('')
    log('=== ingest.py (%s) ===' % a.batch)
    sh([sys.executable, '-I', INGEST,
        '--cohort', stagedir,
        '--tasks', os.path.join(stagedir, 'tasks'),
        '--answer-key', os.path.abspath(a.answer_key),
        '--out', batch_out,
        '--batch', a.batch,
        '--dedup-index', os.path.join(out, 'DEDUP_INDEX.json'),
        '--max-papers-without-key', str(a.max_papers_without_key)], 'ingest')

    log('')
    log('=== build_tables.py ===')
    tables = os.path.join(out, 'tables_csv')
    os.makedirs(tables, exist_ok=True)
    cmd = [sys.executable, '-I', BUILD,
           '--cohort', os.path.join(stagedir, '_bt'),
           '--ingested', batch_out,
           '--tasks', os.path.join(stagedir, 'tasks'),
           '--out', tables,
           '--batch', a.batch]
    if os.path.exists(a.status_csv):
        cmd += ['--status-csv', os.path.abspath(a.status_csv)]
    sh(cmd, 'build_tables')

    # merge_production.py is the step that produced the AUTHORITATIVE GPT tables: it resolves
    # structures against the key, assigns primary/duplicate reading roles GLOBALLY rather than
    # within a batch, dedups on structural identity and writes the eligibility flags, giving the
    # same 7 linked tables + duplicates that data/v93_production_reference/tables holds.
    # export_tables.py writes a different, smaller 5-table schema and is NOT what the reference
    # was built with, so it is not used here.
    log('')
    log('=== merge_production.py ===')
    merged = os.path.join(out, 'reference')
    os.makedirs(merged, exist_ok=True)
    sh([sys.executable, '-I', MERGE, '--batch-dirs', tables,
        '--answer-key', os.path.abspath(a.answer_key),
        '--out', merged], 'merge_production')
    log('')
    log('done -> %s' % out)


if __name__ == '__main__':
    main()
