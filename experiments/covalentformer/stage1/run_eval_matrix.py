#!/usr/bin/env python
"""P4 EVAL MATRIX — every model x every rung x every fold, on one estimator.

WHY A DRIVER AND NOT A SHELL LOOP. gen_ladder.py evaluates ONE (adapter, data, fold) cell. The
matrix is 12 models x 7 (task, fold) pairs = 84 cells plus the Mol2Mol baseline. Driving that by
hand is how #240 happened -- the Mpro fold, 39% of the corpus, was silently skipped by a `continue`
with no warning and nobody noticed for a whole cohort. Here the cell list is ENUMERATED UP FRONT
and printed, so a missing fold is visible before any GPU time is spent, not inferred afterwards.

SHARDING, because the user's point is right: the arms train sequentially on one A100, but eval is
embarrassingly parallel over cells. --shard i/N takes every Nth cell, so a second box can run
`--shard 1/2` against the same output dir while the first runs `--shard 0/2`. Cells are
independent: each writes its own gen file and its own scorer row, nothing is appended to a shared
file mid-run, so two shards cannot interleave into one another's output.

RESUMABILITY is not optional here. This is SPOT hardware; the rung-1 run was already destroyed
once by a preemption. --skip-done treats a cell as complete only when BOTH its generation file and
its scorer row exist, so a cell killed between the two is redone rather than silently counted.

FOLD STRUCTURE, measured from disk rather than assumed:
    rung1   valid, test          (no mpro file exists -- rung 1 is reaction chemistry, not complexes)
    rung2   valid, test          (same)
    rung3   valid, test, mpro    (mpro = 1895 rows, its OWN fold, never pooled)
So "Mpro is always its own fold" is, in this matrix, a statement about rung 3 only. That is a
property of what rung 1 and rung 2 ARE, not an omission -- but it is stated here because a reader
seeing 'no mpro' on two thirds of the rows would otherwise reasonably suspect #240 again.

EACH ARM IS SCORED ON THE RUNG-3 VARIANT IT WAS TRAINED ON. Scoring an R3_SMILES arm on an
R3_COVPOCK reference would charge it for a task it was never given -- that is exactly the #252 bug
one level up, and #252's scorer fix (site returns None, prints 'n/a', for a response format that
carries no residue) is what makes the SMILES row readable at all.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# (model_key, adapter_spec). '' = base Qwen with no adapter, which is the floor every other row is
# read against. rung1_500k is the shared base all five arms branch from, so it is a model in its
# own right -- #248's headline result is about exactly this checkpoint.
MODELS = [
    ('base',                  ''),
    ('rung1_500k',            'ckpt_rung1_500k'),
    ('a1_seq_r2',             'ckpt_rung1_500k,ckpt_a1_seq_r2'),
    ('a1_seq_r3',             'ckpt_rung1_500k,ckpt_a1_seq_r2,ckpt_a1_seq_r3'),
    ('a2_replay',             'ckpt_rung1_500k,ckpt_a2_replay'),
    ('a3_joint23',            'ckpt_rung1_500k,ckpt_a3_joint23'),
    ('a4_r3only',             'ckpt_rung1_500k,ckpt_a4_r3only'),
    ('a5_noladder',           'ckpt_a5_noladder'),
    ('a4_r3only_smiles',      'ckpt_rung1_500k,ckpt_a4_r3only_smiles'),
    ('a5_noladder_smiles',    'ckpt_a5_noladder_smiles'),
    ('a4_r3only_covpock',     'ckpt_rung1_500k,ckpt_a4_r3only_covpock'),
    ('a5_noladder_covpock',   'ckpt_a5_noladder_covpock'),
]

# Which rung-3 response variant each model is scored on. Arms trained on a variant are scored on
# THAT variant; models that never saw rung 3 (base, rung1_500k, and the rung-2-only arm) are scored
# on R3_COV, the variant the five original arms share, so they sit in the same column.
VARIANT = {
    'a4_r3only_smiles': 'R3_SMILES', 'a5_noladder_smiles': 'R3_SMILES',
    'a4_r3only_covpock': 'R3_COVPOCK', 'a5_noladder_covpock': 'R3_COVPOCK',
}

# RUNG-1 IS SPLIT BY TASK FAMILY, NOT POOLED. Measured per family against rung1_500k_train
# (exact instruction+output pair match):
#     warhead_id  2100/2100 valid and 2025/2025 test are PAIR-LEAKED -- 100%, both folds. The
#                 output is a class name over a small label set, so the identical (molecule, class)
#                 row recurs in train. NO clean warhead eval exists on disk; the family is OMITTED
#                 rather than scored on memorised rows.
#     nucleo_id   0.0% leaked in both folds -- CLEAN, use rung1_valid/test.
#     retro       0.0% leaked in both folds -- CLEAN, use rung1_valid/test.
#     forward     ABSENT from rung1_valid/test (0/5101 and 0/5116 contain "resulting adduct").
#                 This is the task #248's headline is about; scored from rung1_eval_clean.jsonl,
#                 6006 pair-disjoint rows carved from rung1_1M_test (which is itself 68.7% leaked).
# Pooling these into one "rung1" number would average a 100%-memorised family with two clean ones
# and silently omit the headline family -- #240 with extra steps.
# rung1_eval_clean.jsonl WAS NOT ONE TASK. Measured by instruction prefix: 4,766 rows begin
# "The molecule below reacts covalently with a ..." (FORWARD) and 1,240 begin "The molecule below
# is a covalent ADDUCT ..." (RETRO) -- 20.6% of the file is the REVERSE direction. Scoring all
# 6,006 as one 'rung1_forward' cell would compute #248's headline EXACT-adduct number over a
# denominator that is one fifth a DIFFERENT task, which is the pooling error the rules forbid.
# The two subsets are now split into pure files (4,766 + 1,240 = 6,006 exactly, 0 unclassified).
# The retro subset is NOT dropped -- it is its own task below. Verified 0/1240 overlap with both
# rung1_nucleo_retro folds, so it is genuinely ADDITIONAL clean retro power, not a duplicate.
TASKS = [
    ('rung1_nucleo_retro', ['valid', 'test'], 'ladder_v3/rung1_nucleo_retro_%s.jsonl'),
    ('rung1_forward',      ['clean'],         'ladder_v3/rung1_forward_%s.jsonl'),
    ('rung1_retroextra',   ['clean'],         'ladder_v3/rung1_retroextra_%s.jsonl'),
    ('rung2', ['valid', 'test'],          'ladder_v3/rung2_v3_%s.jsonl'),
    ('rung3', ['valid', 'test', 'mpro'],  None),   # path depends on the model's variant
]


def cells(models, tasks=None):
    out = []
    for mk, adapter in models:
        for task, folds, tmpl in TASKS:
            if tasks and task not in tasks:
                continue
            for fold in folds:
                if task == 'rung3':
                    data = 'ladder_v3/rung3_%s_%s.jsonl' % (VARIANT.get(mk, 'R3_COV'), fold)
                else:
                    data = tmpl % fold
                out.append({'model': mk, 'adapter': adapter, 'task': task,
                            'fold': fold, 'data': data})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='evalmatrix')
    ap.add_argument('--shard', default='0/1', help='i/N -- take every Nth cell, for a second box')
    ap.add_argument('--k', type=int, default=1)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--n', type=int, default=0, help='0 = all rows')
    ap.add_argument('--maxnew', type=int, default=48)
    ap.add_argument('--seed', type=int, default=20260924)
    ap.add_argument('--models', default='', help='comma list to restrict; default all')
    # TASK FILTER — so the DELIVERABLE can run first on a single serial GPU.
    # The matrix is not evenly distributed: per model it is 12,098 rung-1 rows (68.3%), 3,222
    # rung-2 rows (18.2%) and only 2,400 rung-3 rows (13.5%). Rung 3 IS the hit-to-lead task and
    # the a4-vs-a5 ladder contrast (#254) lives entirely inside it. Eval shares one A100 with
    # training and starts only when the arms finish, so running the cheap 13.5% that carries the
    # headline BEFORE the expensive 86.5% is the difference between having the table tomorrow and
    # having a partially-filled matrix. Without this flag the driver is all-or-nothing.
    ap.add_argument('--tasks', default='',
                    help='comma list of task keys to restrict; default all. '
                         'e.g. --tasks rung3  then later  --tasks rung1_forward,rung2')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the cell list and per-cell row counts, run nothing')
    ap.add_argument('--skip-done', action='store_true', default=True)
    a = ap.parse_args()

    i, n = (int(x) for x in a.shard.split('/'))
    models = MODELS
    if a.models:
        want = set(a.models.split(','))
        models = [m for m in MODELS if m[0] in want]
        missing = want - {m[0] for m in MODELS}
        if missing:
            sys.exit('unknown model keys: %s' % sorted(missing))

    want_tasks = None
    if a.tasks:
        want_tasks = set(a.tasks.split(','))
        known = {t[0] for t in TASKS}
        bad = want_tasks - known
        if bad:
            sys.exit('unknown task keys: %s (known: %s)' % (sorted(bad), sorted(known)))

    allc = cells(models, want_tasks)
    mine = [c for j, c in enumerate(allc) if j % n == i]
    os.makedirs(a.outdir, exist_ok=True)

    print('matrix: %d models x %d (task,fold) = %d cells | shard %s -> %d cells'
          % (len(models), len(allc) // max(len(models), 1), len(allc), a.shard, len(mine)))

    # Row counts come from the FILES, so a missing or truncated eval set is caught here rather
    # than as a surprisingly fast cell later.
    total_rows = 0
    for c in mine:
        try:
            with open(c['data']) as fh:
                c['rows'] = sum(1 for _ in fh)
        except FileNotFoundError:
            c['rows'] = -1
        total_rows += max(c['rows'], 0)
    bad = [c for c in mine if c['rows'] < 0]
    if bad:
        print('\nMISSING EVAL FILES (%d) -- these cells cannot run:' % len(bad))
        for c in bad:
            print('   %-22s %-6s %-6s %s' % (c['model'], c['task'], c['fold'], c['data']))

    if a.dry_run:
        print('\n%-22s %-6s %-6s %8s  %s' % ('model', 'task', 'fold', 'rows', 'data'))
        for c in mine:
            print('%-22s %-6s %-6s %8s  %s'
                  % (c['model'], c['task'], c['fold'],
                     c['rows'] if c['rows'] >= 0 else 'MISSING', c['data']))
        print('\nTOTAL GENERATIONS THIS SHARD: %d rows' % total_rows)
        return 0

    summary = os.path.join(a.outdir, 'cells_shard%d.csv' % i)
    done = 0
    with open(summary, 'a', newline='') as sf:
        w = csv.writer(sf)
        if sf.tell() == 0:
            w.writerow(['model', 'task', 'fold', 'rows', 'gen_file', 'score_file', 'secs'])
        for c in mine:
            if c['rows'] < 0:
                continue
            tag = '%s__%s_%s' % (c['model'], c['task'], c['fold'])
            gen = os.path.join(a.outdir, tag + '.gen.jsonl')
            sco = os.path.join(a.outdir, tag + '.score.json')
            # A cell counts as done only if BOTH artifacts exist -- a cell preempted between
            # generation and scoring must be redone, not silently counted.
            if a.skip_done and os.path.exists(gen) and os.path.exists(sco):
                print('SKIP %s (done)' % tag); done += 1; continue
            t0 = time.time()
            cmd = [sys.executable, os.path.join(HERE, 'gen_ladder.py'),
                   '--data', c['data'], '--out', gen, '--fold', c['fold'],
                   '--k', str(a.k), '--temp', str(a.temp), '--n', str(a.n),
                   '--maxnew', str(a.maxnew), '--seed', str(a.seed), '--scorer-out', sco]
            if c['adapter']:
                cmd += ['--adapter', c['adapter']]
            print('RUN  %s  (%d rows)' % (tag, c['rows']), flush=True)
            r = subprocess.run(cmd)
            secs = time.time() - t0
            if r.returncode != 0:
                print('FAIL %s rc=%d after %.0fs' % (tag, r.returncode, secs), flush=True)
                continue
            w.writerow([c['model'], c['task'], c['fold'], c['rows'], gen, sco, round(secs, 1)])
            sf.flush()
            done += 1
            print('DONE %s in %.0fs' % (tag, secs), flush=True)
    print('shard %s complete: %d/%d cells' % (a.shard, done, len(mine)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
