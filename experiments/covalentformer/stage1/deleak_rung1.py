#!/usr/bin/env python
"""De-leak, de-duplicate and re-split rung 1 against the rung-3 EVALUATION folds.

WHY THIS FILE EXISTS. The rung-1 corpus that every ladder arm is about to be retrained on
carries three defects, all filed and none fixed:

  #264  the 500k train corpus is 2.61x DUPLICATED, and the trainer's valid set is 67.60%
        pair-leaked against its own train -- so "rung-1 valid loss" was measuring recall of
        rows the model had already fitted.
  #264  ~9.0% of rung-3 TEST analogues appear as rung-1 TARGETS. A rung-1 base that has
        literally emitted the held-out answer makes every downstream a4-vs-a5 contrast a
        retrieval measurement, not a ladder measurement.
  #218  an earlier 239,930-row build removed analogue-as-INPUT rows at a cost of 0.15%.
        That build is not the file the live trainer points at; the 500k one is.

WHAT COUNTS AS A LEAK, AND WHAT DOES NOT. Stated before the numbers so the filter cannot be
tuned to a result:

  ANALOGUE contact  -- FATAL, removed. The analogue is the string the model must GENERATE at
                       rung 3. A rung-1 row that contains it, as its target OR as its input,
                       hands the model the held-out answer. Removed on either channel, which
                       is what #218 did and priced at 0.15%.
  HIT contact       -- REPORTED, NOT removed. The hit is HANDED TO THE MODEL in the rung-3
                       prompt. Having seen it is not retrieval of anything held out, and
                       removing it would delete real covalent chemistry for no gain. Counted
                       and printed so the decision is visible rather than silent.

MATCHING IS STEREO-INSENSITIVE ON PURPOSE. #203 measured a 1.00% stereo leak that exact-string
matching missed entirely: the same molecule written with and without @/@@ is the same answer to
a generative model scored on canonical SMILES. Every comparison here runs on the canonical
SMILES of the stereo-STRIPPED molecule, which is the strictest of the three forms and cannot
under-count. The exact-string count is printed alongside so the gap between the two is visible.

THE SPLIT IS MOLECULE-DISJOINT, NOT ROW-DISJOINT. Splitting rows at random is what produced the
67.60% pair leak: the same substrate appears under four tasks, so a random split puts its ADDUCT
row in train and its RETRO row in valid. Grouping by the canonical substrate closes every one of
those four doors at once.

NON-MOLECULE TARGETS. WARHEAD_ID and SELECTIVITY answer with a LABEL ("acrylamide", "CYS"), not
a SMILES. Their outputs are never molecule-matched -- doing so would silently score a class name
against a SMILES vocabulary and always return no-leak, which reads as a clean result. Their
INPUTS are still checked, because the input is a real molecule.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

# Tasks whose `output` field is a MOLECULE. Everything else answers with a label and its output
# is never molecule-matched (see the docstring's NON-MOLECULE TARGETS note).
MOLECULE_OUTPUT_TASKS = {'ADDUCT', 'RETRO'}

EVAL_FOLDS = ('test', 'valid', 'mpro')
EVAL_VARIANTS = ('R3_COV', 'R3_COVPOCK', 'R3_SMILES')


def canon(smi, strip_stereo=True):
    """Canonical SMILES, stereo stripped by default. Returns None when RDKit cannot parse.

    None is propagated rather than falling back to the raw string: a silent fallback would make
    an unparseable row compare equal only to itself and quietly pass the leak filter."""
    if not smi or not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if strip_stereo:
        Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def load_eval_molecules(ladder_dir):
    """Every molecule the rung-3 EVALUATION folds contain, split into analogues and hits.

    Train is deliberately excluded -- rung-3 train molecules are SUPPOSED to be seen."""
    analogues, hits = set(), set()
    raw_analogues, raw_hits = set(), set()
    files = 0
    for variant in EVAL_VARIANTS:
        for fold in EVAL_FOLDS:
            p = os.path.join(ladder_dir, 'rung3_%s_%s.jsonl' % (variant, fold))
            if not os.path.exists(p):
                continue
            files += 1
            with open(p) as fh:
                for line in fh:
                    r = json.loads(line)
                    a, h = r.get('analogue'), r.get('hit')
                    if a:
                        raw_analogues.add(a)
                        c = canon(a)
                        if c:
                            analogues.add(c)
                    if h:
                        raw_hits.add(h)
                        c = canon(h)
                        if c:
                            hits.add(c)
    return {'analogues': analogues, 'hits': hits, 'raw_analogues': raw_analogues,
            'raw_hits': raw_hits, 'files': files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ladder-dir', default='ladder_v3')
    ap.add_argument('--train', required=True, help='rung-1 corpus to clean')
    ap.add_argument('--out-train', required=True)
    ap.add_argument('--out-valid', required=True)
    ap.add_argument('--valid-frac', type=float, default=0.02)
    ap.add_argument('--seed', type=int, default=20260925)
    ap.add_argument('--report', default='')
    ap.add_argument('--measure-only', action='store_true',
                    help='measure and print, write nothing')
    a = ap.parse_args()

    ev = load_eval_molecules(a.ladder_dir)
    print('EVAL MOLECULES from %d rung-3 eval files: %d analogues, %d hits '
          '(canonical, stereo-stripped)' % (ev['files'], len(ev['analogues']), len(ev['hits'])))
    print('  raw distinct strings: %d analogues, %d hits -- the gap is stereo/notation collapse'
          % (len(ev['raw_analogues']), len(ev['raw_hits'])))
    if not ev['analogues']:
        sys.exit('FATAL: no eval analogues loaded from %s -- refusing to declare a corpus '
                 'clean against an EMPTY reference set' % a.ladder_dir)

    rows = []
    with open(a.train) as fh:
        for line in fh:
            rows.append(json.loads(line))
    print('\nCORPUS %s: %d rows' % (a.train, len(rows)))

    # ---- pass 1: canonicalise, count leaks per task per channel -------------------------
    stats = collections.defaultdict(collections.Counter)
    per_row = []
    unparseable = collections.Counter()
    for r in rows:
        task = r.get('task', '?')
        ci = canon(r.get('input'))
        co = canon(r.get('output')) if task in MOLECULE_OUTPUT_TASKS else None
        if r.get('input') and ci is None:
            unparseable['input'] += 1
        if task in MOLECULE_OUTPUT_TASKS and r.get('output') and co is None:
            unparseable['output'] += 1
        hit_out_an = co is not None and co in ev['analogues']
        hit_in_an = ci is not None and ci in ev['analogues']
        hit_out_hit = co is not None and co in ev['hits']
        hit_in_hit = ci is not None and ci in ev['hits']
        s = stats[task]
        s['n'] += 1
        s['target_is_eval_analogue'] += hit_out_an
        s['input_is_eval_analogue'] += hit_in_an
        s['target_is_eval_hit'] += hit_out_hit
        s['input_is_eval_hit'] += hit_in_hit
        drop = hit_out_an or hit_in_an          # ANALOGUE contact only -- see docstring
        s['DROPPED'] += drop
        per_row.append((ci, co, drop))

    print('\n%-14s %9s %14s %14s %12s %12s %10s' %
          ('task', 'n', 'tgt=analogue', 'in=analogue', 'tgt=hit', 'in=hit', 'DROP'))
    tot = collections.Counter()
    for task in sorted(stats):
        s = stats[task]
        for k, v in s.items():
            tot[k] += v
        print('%-14s %9d %8d %5.2f%% %8d %5.2f%% %12d %12d %10d' %
              (task, s['n'], s['target_is_eval_analogue'],
               100.0 * s['target_is_eval_analogue'] / max(s['n'], 1),
               s['input_is_eval_analogue'],
               100.0 * s['input_is_eval_analogue'] / max(s['n'], 1),
               s['target_is_eval_hit'], s['input_is_eval_hit'], s['DROPPED']))
    print('%-14s %9d %8d %5.2f%% %8d %5.2f%% %12d %12d %10d' %
          ('ALL', tot['n'], tot['target_is_eval_analogue'],
           100.0 * tot['target_is_eval_analogue'] / max(tot['n'], 1),
           tot['input_is_eval_analogue'],
           100.0 * tot['input_is_eval_analogue'] / max(tot['n'], 1),
           tot['target_is_eval_hit'], tot['input_is_eval_hit'], tot['DROPPED']))
    if unparseable:
        print('  unparseable SMILES (excluded from matching, KEPT in corpus): %s'
              % dict(unparseable))

    # COVERAGE, THE OTHER DIRECTION. The table above is "what fraction of rung 1 is dirty".
    # The number that actually bears on the ladder is the converse: what fraction of the
    # HELD-OUT ANSWERS rung 1 has already emitted. A 0.1% row-level leak over 500k rows can
    # still cover most of a 230-row test fold, and only this direction shows that.
    rung1_targets = {co for _, co, _ in per_row if co}
    rung1_inputs = {ci for ci, _, _ in per_row if ci}
    for variant in ('R3_COV',):
        for fold in EVAL_FOLDS:
            p = os.path.join(a.ladder_dir, 'rung3_%s_%s.jsonl' % (variant, fold))
            if not os.path.exists(p):
                continue
            ans, cov_t, cov_i = set(), 0, 0
            with open(p) as fh:
                for line in fh:
                    c = canon(json.loads(line).get('analogue'))
                    if c:
                        ans.add(c)
            for c in ans:
                cov_t += c in rung1_targets
                cov_i += c in rung1_inputs
            print('  COVERAGE %-6s n=%-5d analogues also a rung-1 TARGET %d (%.1f%%)  '
                  'INPUT %d (%.1f%%)' % (fold, len(ans), cov_t, 100.0 * cov_t / max(len(ans), 1),
                                         cov_i, 100.0 * cov_i / max(len(ans), 1)))

    # ---- pass 2: drop leaks, then deduplicate ------------------------------------------
    kept = [r for r, (_, _, drop) in zip(rows, per_row) if not drop]
    kept_keys = [k for k, (_, _, drop) in zip(per_row, per_row) if not drop]
    print('\nAFTER LEAK REMOVAL: %d rows (dropped %d, %.2f%%)'
          % (len(kept), len(rows) - len(kept),
             100.0 * (len(rows) - len(kept)) / max(len(rows), 1)))

    seen, dedup, dedup_keys = set(), [], []
    for r, k in zip(kept, kept_keys):
        sig = (r.get('task'), r.get('instruction'), r.get('input'), str(r.get('output')))
        if sig in seen:
            continue
        seen.add(sig)
        dedup.append(r)
        dedup_keys.append(k)
    print('AFTER DEDUP:        %d rows (removed %d duplicates, %.2fx duplication)'
          % (len(dedup), len(kept) - len(dedup),
             len(kept) / max(len(dedup), 1)))

    # ---- pass 3: MOLECULE-disjoint train/valid split -----------------------------------
    # Group by canonical INPUT. The same substrate generates an ADDUCT row, a RETRO row, a
    # WARHEAD_ID row and a SELECTIVITY row; a row-level split scatters those four across the
    # boundary, which is exactly the 67.60% pair leak #264 measured.
    groups = collections.defaultdict(list)
    for i, (ci, _, _) in enumerate(dedup_keys):
        groups[ci if ci else 'NOINPUT_%d' % i].append(i)
    keys = sorted(groups)
    rng = random.Random(a.seed)
    rng.shuffle(keys)
    target = int(round(a.valid_frac * len(dedup)))
    valid_idx, n_v = set(), 0
    for k in keys:
        if n_v >= target:
            break
        for i in groups[k]:
            valid_idx.add(i)
        n_v += len(groups[k])
    train_rows = [r for i, r in enumerate(dedup) if i not in valid_idx]
    valid_rows = [r for i, r in enumerate(dedup) if i in valid_idx]
    print('SPLIT: train %d / valid %d  (%d input-molecule groups, valid_frac target %.3f)'
          % (len(train_rows), len(valid_rows), len(groups), a.valid_frac))

    tr_mols = {dedup_keys[i][0] for i in range(len(dedup)) if i not in valid_idx and dedup_keys[i][0]}
    va_mols = {dedup_keys[i][0] for i in range(len(dedup)) if i in valid_idx and dedup_keys[i][0]}
    overlap = tr_mols & va_mols
    print('  input-molecule overlap train/valid: %d  %s'
          % (len(overlap), 'OK' if not overlap else 'FATAL -- SPLIT IS LEAKED'))
    if overlap:
        sys.exit('refusing to write a leaked split')

    vt = collections.Counter(r.get('task', '?') for r in valid_rows)
    tt = collections.Counter(r.get('task', '?') for r in train_rows)
    print('  train tasks: %s' % dict(tt))
    print('  valid tasks: %s' % dict(vt))

    if a.measure_only:
        print('\n--measure-only: nothing written')
        return 0

    for path, rs in ((a.out_train, train_rows), (a.out_valid, valid_rows)):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as fh:
            for r in rs:
                fh.write(json.dumps(r) + '\n')
        print('wrote %-50s %d rows' % (path, len(rs)))

    if a.report:
        rep = {'source': a.train, 'n_source': len(rows),
               'n_after_leak_removal': len(kept), 'n_after_dedup': len(dedup),
               'n_train': len(train_rows), 'n_valid': len(valid_rows),
               'eval_analogues': len(ev['analogues']), 'eval_hits': len(ev['hits']),
               'per_task': {k: dict(v) for k, v in stats.items()},
               'seed': a.seed, 'valid_frac': a.valid_frac,
               'removal_rule': 'ANALOGUE contact on input OR output; HIT contact reported only',
               'match_form': 'canonical SMILES, stereochemistry stripped'}
        os.makedirs(os.path.dirname(a.report) or '.', exist_ok=True)
        json.dump(rep, open(a.report, 'w'), indent=2)
        print('wrote %s' % a.report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
