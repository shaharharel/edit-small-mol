#!/usr/bin/env python
"""Read the 9k arms side by side: where each one peaks, and in WHICH segment.

The question these arms were built to settle is not "which arm has the lowest loss". It is whether
the literature corpus's early peak is the model overfitting the PROSE while the chemistry is still
improving underneath it -- A0 says yes on its own (rationale bottoms at step 125 and rises 5.8%,
SMILES falls monotonically to step 650) -- and if so, whether weighting a rationale by 1/k moves
that peak. So every arm is reported as THREE curves, not one, and the comparison that matters is
`best reason step`, not `best total`.

WHAT TO LOOK FOR, written down before the numbers arrive so it cannot be fitted afterwards:

  A1 (inv_k) vs A0        if reason multiplicity is the cause, A1's RATIONALE minimum moves later
                          and/or lower. A later minimum at the same depth is still a win: it means
                          the model can be trained longer before the prose turns.
  A2 (lr 3e-5) vs A0      a peak that merely moves later in proportion to the smaller step is a
                          step-size effect, not a data effect, and does not fix anything.
  A3 (lora r=4) vs A0     if 68.8M parameters over 2,391 distinct rationales is the problem, less
                          capacity should delay the turn.
  A4 (collapsed) vs A1    the lossy control. If A4 matches A1 on the rationale and loses on SMILES,
                          inv_k is strictly better and the duplicate rows should be kept.
  A5 (smiles-weight 0.3)  predicted NULL: the molecule is already only ~7.5% of the total loss, so
                          downweighting it cannot move the peak. Reported to check that prediction.

A caveat the table prints for itself: the validation half is 424 rows over 34 PAPERS, so the
effective sample size is 34, and the eight-evaluation slide that first raised the alarm is one
correlated observation rather than eight. Differences below a few percent between arms are not
resolvable here and are marked as such.

    python experiments/covalentformer/v6/compare_arms.py --runs ~/covf_v6/sft_runs
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def curves(run):
    # An arm that has been ruled out gets its checkpoints deleted to keep the disk under the
    # floor, but its CURVE is the result and must survive that. The run-root copy is where the
    # retired arms keep theirs; checkpoints are preferred when they are still present.
    cks = sorted(glob.glob(os.path.join(run, 'checkpoint-*')),
                 key=lambda p: int(p.rsplit('-', 1)[1]))
    path = (os.path.join(cks[-1], 'trainer_state.json') if cks
            else os.path.join(run, 'trainer_state.json'))
    if not os.path.exists(path):
        return None
    s = json.load(open(path))
    tot, seg = {}, {}
    for h in s['log_history']:
        if 'eval_loss' in h:
            tot[h['step']] = h['eval_loss']
        if 'eval_reason_loss' in h:
            seg[h['step']] = (h['eval_reason_loss'], h['eval_smiles_loss'])
    return tot, seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='sft_runs')
    ap.add_argument('--glob', default='9k_*')
    ap.add_argument('--noise', type=float, default=0.03,
                    help='differences smaller than this fraction are called unresolvable on a '
                         '34-paper validation set')
    a = ap.parse_args()

    rows = []
    for run in sorted(glob.glob(os.path.join(os.path.expanduser(a.runs), a.glob))):
        if not os.path.isdir(run):
            continue
        c = curves(run)
        if not c:
            continue
        tot, seg = c
        if not tot:
            continue
        bt = min(tot, key=tot.get)
        br = min(seg, key=lambda k: seg[k][0]) if seg else None
        bs = min(seg, key=lambda k: seg[k][1]) if seg else None
        last = max(tot)
        rows.append({
            'arm': os.path.basename(run), 'evals': len(tot), 'last_step': last,
            'best_total_step': bt, 'best_total': tot[bt],
            'best_reason_step': br, 'best_reason': seg[br][0] if br else None,
            'reason_at_end': seg[last][0] if last in seg else None,
            'best_smiles_step': bs, 'best_smiles': seg[bs][1] if bs else None,
            'smiles_at_end': seg[last][1] if last in seg else None})

    if not rows:
        print('no arms found under %s/%s' % (a.runs, a.glob))
        return 1

    print('%-18s %5s %6s | %10s %8s | %10s %8s %8s | %10s %8s'
          % ('arm', 'evals', 'last', 'bestTOT@', 'bestTOT', 'bestREA@', 'bestREA', 'REAend',
             'bestSMI@', 'bestSMI'))
    for r in sorted(rows, key=lambda r: r['arm']):
        print('%-18s %5d %6d | %10s %8.4f | %10s %8.4f %8.4f | %10s %8.4f'
              % (r['arm'], r['evals'], r['last_step'], r['best_total_step'], r['best_total'],
                 r['best_reason_step'], r['best_reason'] or 0, r['reason_at_end'] or 0,
                 r['best_smiles_step'], r['best_smiles'] or 0))

    base = next((r for r in rows if 'A0' in r['arm']), None)
    if base and base['best_reason']:
        print('\nagainst A0 (rationale segment, which is ~92%% of the total loss):')
        for r in sorted(rows, key=lambda r: r['arm']):
            if r is base or not r['best_reason']:
                continue
            d = (r['best_reason'] - base['best_reason']) / base['best_reason']
            moved = r['best_reason_step'] - base['best_reason_step']
            verdict = ('unresolvable on 34 papers' if abs(d) < a.noise
                       else ('BETTER' if d < 0 else 'worse'))
            print('  %-18s %+6.1f%% depth, peak moved %+5d steps   %s'
                  % (r['arm'], 100 * d, moved, verdict))
        print('\nA peak that moves LATER at equal depth is still a win: it means the corpus can be '
              'trained further before the prose turns, which is the whole point.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
