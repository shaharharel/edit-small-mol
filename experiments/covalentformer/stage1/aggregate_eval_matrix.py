#!/usr/bin/env python
"""P4 STAGE 3 — score the rung-3 cells and assemble all 108 into ONE table.

WHY THIS EXISTS. run_eval_matrix.py drives generation and writes two files per cell:

    <tag>.gen.jsonl    a JSON object: top-level exact / exact_at_k / parse_rate /
                       copy_input_rate / grew / n / adapter_chain, plus every record.
    <tag>.score.json   MISLEADINGLY NAMED. It is NOT a score. It is a JSONL of rung-3 rows
                       with a `generated` field, i.e. the INPUT that score_ladder.py consumes.

Nothing in the matrix ever invokes score_ladder.py. So after 108 cells the rung-1 and rung-2
EXACT numbers exist (gen_ladder persists them) but site_acc, op_obedience, validity and the
majority-class floor -- the entire rung-3 metric set, which is the deliverable -- are computed
by nobody. This closes that, and assembles the matrix.

TWO METRIC FAMILIES, NOT ONE. They are not interchangeable and are never averaged together:

  rung1_* / rung2_*   EXACT match against the reference, read from <tag>.gen.jsonl. This is the
                      family #248's headline lives in (forward adduct, 59.7% vs GPT-5's 0.0000).
                      score_ladder CANNOT score these -- it requires a rung-3 row (hit /
                      nucleophile / op), which rung-1 and rung-2 rows do not have.
  rung3               site_acc, op_obedience, validity, copy_rate from score_ladder.py, PLUS the
                      same EXACT from the gen file. Retrieval has been 0.00% at k=1 on all three
                      folds (#246), so EXACT alone would report every arm as identical.

FLOOR-AWARENESS IS NOT OPTIONAL. #224 measured a CONSTANT-CYS predictor at 99.9% site accuracy on
Mpro, indistinguishable from a perfect model's 100.0%. score_ladder emits site_majority_floor and
site_informative; both are carried into the table and a cell whose floor is >= 90% is printed as
UNINFORMATIVE rather than as a score. A site number quoted without its floor is not a result.

SITE IS n/a FOR R3_SMILES BY DESIGN (#252). That variant emits no residue line at all, so its
site cell is 'n/a' -- an absence, never a zero. Printing 0.0% there would rank the control arm
last on a task it was never given, which is the exact bug #252 caught before any arm trained.

NO POOLING. Mpro is 1,895 rows and its own fold, always. Cells are printed per (model, task,
fold) and never averaged across folds, per the standing rule and #240's history.
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Which rung-3 train file backs each variant's floor/novelty computation. score_ladder derives the
# majority-class floor from TRAIN, so pointing it at the wrong variant would compute a floor from a
# different response format -- a #142-style version straddle one level down.
VARIANT_TRAIN = {
    'R3_COV': 'ladder_v3/rung3_R3_COV_train.jsonl',
    'R3_SMILES': 'ladder_v3/rung3_R3_SMILES_train.jsonl',
    'R3_COVPOCK': 'ladder_v3/rung3_R3_COVPOCK_train.jsonl',
}
MODEL_VARIANT = {
    'a4_r3only_smiles': 'R3_SMILES', 'a5_noladder_smiles': 'R3_SMILES',
    'a4_r3only_covpock': 'R3_COVPOCK', 'a5_noladder_covpock': 'R3_COVPOCK',
}

TAG = re.compile(r'^(?P<model>.+?)__(?P<task>rung1_nucleo_retro|rung1_forward|rung1_retroextra|'
                 r'rung2|rung3)_(?P<fold>[a-z]+)$')


def parse_tag(basename):
    m = TAG.match(basename)
    return (m.group('model'), m.group('task'), m.group('fold')) if m else (None, None, None)


def score_rung3(scorer_in, variant, outdir, tag, force):
    """Run score_ladder.py on one rung-3 cell. Returns its dict, or None if it could not run."""
    out = os.path.join(outdir, tag + '.scored.json')
    # STALENESS GUARD. Returning a cached .scored.json whenever one exists is wrong: if
    # score_ladder.py is fixed and the matrix re-run, every cell silently serves scores from the
    # OLD scorer, and the table straddles two scorer versions with nothing on disk distinguishing
    # them. That is #142's version boundary and #151's estimator straddle in one. The cache is
    # therefore valid only if it is NEWER than both its input and the scorer itself.
    scorer = os.path.join(HERE, 'score_ladder.py')
    if os.path.exists(out) and not force:
        try:
            t_cache = os.path.getmtime(out)
            stale = any(os.path.exists(p) and os.path.getmtime(p) > t_cache
                        for p in (scorer_in, scorer, VARIANT_TRAIN[variant]))
            if stale:
                print('  RESCORE %s (cache older than input/scorer/train)' % tag)
            else:
                return json.load(open(out))
        except Exception:
            pass                                    # corrupt -> recompute rather than trust
    cmd = [sys.executable, os.path.join(HERE, 'score_ladder.py'),
           '--gen', scorer_in, '--train', VARIANT_TRAIN[variant], '--out', out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print('  SCORER FAILED %s rc=%d' % (tag, r.returncode))
        print('    ' + (r.stderr.strip().splitlines() or ['(no stderr)'])[-1])
        return None
    try:
        return json.load(open(out))
    except Exception as e:
        print('  SCORER wrote no readable output for %s: %s' % (tag, e))
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='evalmatrix')
    ap.add_argument('--csv', default='evalmatrix/MATRIX.csv')
    ap.add_argument('--force-rescore', action='store_true')
    a = ap.parse_args()

    gens = sorted(glob.glob(os.path.join(a.outdir, '*.gen.jsonl')))
    if not gens:
        sys.exit('no *.gen.jsonl under %s -- has run_eval_matrix.py produced anything yet?'
                 % a.outdir)

    rows = []
    for g in gens:
        tag = os.path.basename(g)[:-len('.gen.jsonl')]
        model, task, fold = parse_tag(tag)
        if model is None:
            print('  SKIP unparseable tag %s' % tag)
            continue
        try:
            gj = json.load(open(g))
        except Exception as e:
            print('  UNREADABLE %s: %s' % (g, e))
            continue
        row = {'model': model, 'task': task, 'fold': fold, 'n': gj.get('n'),
               'exact': gj.get('exact'), 'exact_at_k': gj.get('exact_at_k'),
               'parse_rate': gj.get('parse_rate'), 'copy_input': gj.get('copy_input_rate'),
               'grew': gj.get('grew'),
               # The chain is carried so a pre-#255 artifact (no adapter_chain key) is
               # distinguishable from a corrected one IN THE TABLE, not just on disk.
               'adapter_chain': '+'.join(gj.get('adapter_chain') or []) or 'BASE',
               'site_acc': '', 'site_floor': '', 'site_vs_floor': '', 'site_informative': '',
               'op_obedience': '', 'op_n': '', 'validity': '', 'copy_rate': ''}

        if task == 'rung3':
            variant = MODEL_VARIANT.get(model, 'R3_COV')
            sj = score_rung3(os.path.join(a.outdir, tag + '.score.json'), variant,
                             a.outdir, tag, a.force_rescore)
            s = (sj or {}).get(fold) or (sj if sj and 'validity' in (sj or {}) else None)
            # LOUD ON MISMATCH. score_ladder keys its output by the `fold` field INSIDE each row
            # (gen_ladder.py:281 stamps it from --fold); we look it up by the fold token in the
            # FILENAME. The two agree by construction today -- run_eval_matrix.py:199/208 build the
            # tag and pass --fold from the same c['fold'] -- but if that ever drifts, or a row
            # reaches the scorer without a `fold` field, every key lands under 'unknown' and this
            # lookup returns None. Blank columns then read as "scored, nothing to report" rather
            # than "the entire rung-3 metric set is missing". Verified on a fixture: the silent
            # path printed a normal-looking row with '-' in every metric cell.
            if sj and not s:
                print('  FOLD-KEY MISMATCH %s: scorer keyed %s, filename says %r -- rung-3 metrics '
                      'DROPPED for this cell, not absent' % (tag, sorted(sj.keys()), fold))
                row['site_acc'] = row['op_obedience'] = row['validity'] = 'SCORER_KEY_MISMATCH'
            if s:
                if not s.get('site_applicable'):
                    row['site_acc'] = 'n/a'          # #252: absence, never a zero
                    row['site_informative'] = 'n/a'
                else:
                    row['site_acc'] = s.get('site_acc')
                    row['site_floor'] = s.get('site_majority_floor')
                    row['site_vs_floor'] = s.get('site_vs_floor')
                    row['site_informative'] = s.get('site_informative')
                row['op_obedience'] = s.get('op_obedience')
                row['op_n'] = s.get('op_n')
                row['validity'] = s.get('validity')
                row['copy_rate'] = s.get('copy_rate')
        rows.append(row)

    os.makedirs(os.path.dirname(a.csv) or '.', exist_ok=True)
    cols = ['model', 'task', 'fold', 'n', 'exact', 'exact_at_k', 'parse_rate', 'copy_input',
            'grew', 'site_acc', 'site_floor', 'site_vs_floor', 'site_informative',
            'op_obedience', 'op_n', 'validity', 'copy_rate', 'adapter_chain']
    with open(a.csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def pct(x):
        return '%.1f%%' % (100 * x) if isinstance(x, (int, float)) else (x if x else '-')

    for task in ['rung1_forward', 'rung1_nucleo_retro', 'rung1_retroextra', 'rung2', 'rung3']:
        sub = [r for r in rows if r['task'] == task]
        if not sub:
            continue
        print('\n=== %s ===' % task)
        print('%-22s %-7s %6s %8s %9s %8s %8s %9s %9s'
              % ('model', 'fold', 'n', 'EXACT', 'EXACT@k', 'parses', 'copied', 'site', 'vs floor'))
        # Mpro first and never merged into the others.
        for r in sorted(sub, key=lambda r: (r['fold'] != 'mpro', r['fold'], r['model'])):
            flag = ''
            if r['site_informative'] is False:
                flag = '  <- floor >=90%, site UNINFORMATIVE'
            print('%-22s %-7s %6s %8s %9s %8s %8s %9s %9s%s'
                  % (r['model'], r['fold'], r['n'], pct(r['exact']), pct(r['exact_at_k']),
                     pct(r['parse_rate']), pct(r['copy_input']), pct(r['site_acc']),
                     pct(r['site_vs_floor']), flag))

    print('\n%d cells assembled -> %s' % (len(rows), a.csv))
    print('NOT POOLED: every row is one (model, task, fold). Mpro is 1,895 rows and its own fold.')
    print('EXACT and site are DIFFERENT families and are never averaged together.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
