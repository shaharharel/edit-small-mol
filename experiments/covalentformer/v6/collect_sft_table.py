#!/usr/bin/env python3
"""Assemble every scored checkpoint in sft_runs/ into one table, with the loss curve beside it.

    python collect_sft_table.py --runs chemdfm_pocket_g3g4_intent chemdfm_pocket_g3g4_int_ext \
                                       chemdfm_pocket_g3g4_ctrl
    python collect_sft_table.py                      # every run that has an eval_summary.json

WHY THIS EXISTS. A run leaves its numbers in three places -- `run_state.json` (the loss curve and
which epoch was selected), each `eval_*/eval_summary.json` (the generation metrics), and
`train_config.json` (what was actually trained on). Reading a comparison off three sets of files by
hand is how the wrong epoch gets quoted. This prints one row per scored checkpoint and one block
per run, and writes the same thing as JSON.

THE COMPARISON IS AT MATCHED EPOCHS, AND THE TABLE SAYS SO. The cells were not all trained under
the same evaluation cadence -- the first was already hours into a per-epoch, patience-2 run when the
cadence changed to four readings an epoch -- so `epoch` is printed on every row and rows at whole
epochs are marked. A val-selected adapter is a per-run best, not a like-for-like number, and is
labelled `selected` rather than given an epoch it can be compared on.

AND IT PRINTS WHAT WAS NOT SCORED. Checkpoints that exist but carry no eval are listed by name. A
table that silently covers only what happened to be scored reads as if it covered everything.
"""
import argparse
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'sft_runs')

AXES = [('groundedness_micro', 'ground'), ('fully_grounded_frac', 'fullgr'),
        ('smiles_validity_of_extracted', 'valid'), ('format_compliance', 'format'),
        ('novelty_of_valid', 'novel'), ('distinct_fraction_of_valid', 'distinct'),
        ('residues_named_per_sentence', 'res/sent'), ('response_loss', 'resp_loss')]


def epoch_of(ckpt_dir):
    st = os.path.join(ckpt_dir, 'trainer_state.json')
    if not os.path.exists(st):
        return None
    try:
        return float(json.load(open(st)).get('epoch'))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'sft_comparison_table.json'))
    a = ap.parse_args()

    names = a.runs or sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, '*'))
                             if os.path.isdir(p))
    table = []
    for name in names:
        run = os.path.join(RUNS, name)
        cfg = os.path.join(run, 'train_config.json')
        state = os.path.join(run, 'run_state.json')
        if not os.path.exists(cfg):
            continue
        c = json.load(open(cfg))
        s = json.load(open(state)) if os.path.exists(state) else {}
        print('=' * 112)
        print('%s' % name)
        print('  data %-26s train %-6s val %-5s  max_len %s' %
              (c.get('data'), c.get('n_train'), c.get('n_val'), c.get('max_length') or
               (c.get('cfg') or {}).get('max_length')))
        cad = ('every %.2f epoch, patience %s evaluations (%.2f epoch)'
               % (c['eval_every_epochs'], c['early_stopping_patience_evaluations'],
                  c['early_stopping_patience_epochs'])
               if c.get('eval_every_epochs') is not None else
               'per epoch, patience %s epochs' % (c.get('cfg') or {}).get(
                   'early_stopping_patience'))
        print('  eval cadence: %s' % cad)
        if s:
            print('  ran %.2f epochs · best val %.4f at epoch %s · early_stopped %s'
                  % (s.get('epochs_ran') or 0, s.get('best_val_loss') or float('nan'),
                     s.get('stopping_epoch'), s.get('early_stopped')))
            curve = s.get('per_epoch_val_loss') or []
            if curve:
                print('  val loss curve: %s'
                      % '  '.join('%.2f:%.4f' % (h['epoch'], h['eval_loss']) for h in curve))
        else:
            print('  STILL RUNNING or did not finish (no run_state.json)')

        scored, rows = set(), []
        for d in sorted(glob.glob(os.path.join(run, 'eval_*'))):
            f = os.path.join(d, 'eval_summary.json')
            if not os.path.exists(f):
                continue
            e = json.load(open(f))
            tag = os.path.basename(d).replace('eval_', '')
            scored.add(tag)
            ck = os.path.join(run, tag)
            ep = epoch_of(ck)
            rows.append((tag, ep, e))
        if rows:
            print('  %-18s %-7s %s' % ('checkpoint', 'epoch',
                                       ' '.join('%8s' % lbl for _k, lbl in AXES)))
            for tag, ep, e in sorted(rows, key=lambda r: (r[1] is None, r[1] or 0, r[0])):
                mark = ''
                if ep is not None and abs(ep - round(ep)) < 0.01:
                    mark = '*'                      # comparable across cells
                print('  %-18s %-7s %s %s'
                      % (tag, ('%.2f' % ep) if ep is not None else 'selected',
                         ' '.join(('%8.3f' % e[k]) if isinstance(e.get(k), (int, float))
                                  else '%8s' % '-' for k, _lbl in AXES), mark))
                table.append({'run': name, 'checkpoint': tag, 'epoch': ep,
                              'whole_epoch': mark == '*',
                              **{k: e.get(k) for k, _lbl in AXES},
                              'n_rows': e.get('n_rows'), 'adapter': e.get('adapter')})
            print('  * = whole epoch, comparable across cells. Rows marked `selected` are the '
                  'val-chosen adapter and are per-run bests.')
        else:
            print('  no checkpoint scored yet')

        unscored = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(run,
                                                                               'checkpoint-*')))
                    if os.path.basename(p) not in scored]
        if unscored:
            print('  NOT SCORED (%d): %s' % (len(unscored), ', '.join(unscored)))

    json.dump(table, open(a.out, 'w'), indent=1)
    print('\nwrote %s  (%d scored checkpoints)' % (a.out, len(table)))

    # The headline, only where it is a like-for-like comparison.
    byep = collections.defaultdict(dict)
    for r in table:
        if r['whole_epoch']:
            byep[int(round(r['epoch']))][r['run']] = r
    if len(byep) and max(len(v) for v in byep.values()) > 1:
        print('\nMATCHED-EPOCH COMPARISON (only epochs where more than one cell is scored)')
        for ep in sorted(byep):
            if len(byep[ep]) < 2:
                continue
            print('  epoch %d' % ep)
            for run, r in sorted(byep[ep].items()):
                print('    %-34s ground %.3f  valid %.3f  resp_loss %.3f'
                      % (run, r['groundedness_micro'] or 0,
                         r['smiles_validity_of_extracted'] or 0, r['response_loss'] or 0))


if __name__ == '__main__':
    main()
