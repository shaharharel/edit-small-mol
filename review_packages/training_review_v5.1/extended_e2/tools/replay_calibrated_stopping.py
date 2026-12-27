#!/usr/bin/env python3
"""What each completed run WOULD have selected under a calibrated stopping bar.

An offline recomputation over monitor values already on disk -- the same method as the
counterfactual-selection work, which cost an hour instead of four training runs.

WHAT A REPLAY CAN AND CANNOT SAY. Feeding a run's RECORDED values back through a stopper with a
different bar answers "where would it have stopped and what would it have restored". It does NOT
simulate a different run: a run that stopped earlier would never have produced the later
evaluations, so values beyond the counterfactual stop are used only to say that they existed.
The selected checkpoint is the MINIMUM among the points the counterfactual run would have
reached -- which is what `restore_target` does, the minimum being tracked independently of the
patience anchor.

RAISING THE BAR STOPS RUNS SOONER. That is the consequence this script exists to price, and the
reason the default bar is not being changed in the same commit as the calibration.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from sarsmith_model.early_stopping import EarlyStopConfig, EarlyStopper  # noqa: E402

A = os.path.expanduser('~/Documents/SARsmith_overnight_artifacts_20261226')
RUNS = [('m1', 'train_logs/m1.early_stopping.json'), ('m2', 'train_logs/m2.early_stopping.json'),
        ('m3r', 'train_logs/m3r.early_stopping.json'), ('m3m', 'train_logs/m3m.early_stopping.json'),
        ('p4_grouped_s1', 'p4/grouped/early_stopping.json'),
        ('p4_grouped_s777', 'p4/grouped_s777/early_stopping.json'),
        ('p4_rowuniform_s1', 'p4/rowuniform/early_stopping.json'),
        ('p4_rowuniform_s777', 'p4/rowuniform_s777/early_stopping.json'),
        ('weighting_structure_only', 'weighting/A_early_stopping.json'),
        ('weighting_balanced', 'weighting/B_early_stopping.json')]


def replay(report, bar):
    """Replay the recorded curve under `bar`; return (stop_eval_index, restore_ckpt, value)."""
    cfg = EarlyStopConfig(min_rel_improvement=bar)
    cfg.max_epochs = float(report.get('cfg', {}).get('max_epochs', 3.0))
    cfg.min_epochs_before_stop = float(
        report.get('cfg', {}).get('min_epochs_before_stop', 1.5))
    s = EarlyStopper(cfg=cfg)
    for i, h in enumerate(report.get('history', [])):
        rec = s.observe(h['value'], h.get('epoch', 0.0), ckpt_dir=h.get('ckpt'),
                        is_trained=bool(h.get('is_trained', True)))
        if rec['should_stop']:
            return i, s.restore_target(), s.min_observed_value, s.stopped_reason
    return None, s.restore_target(), s.min_observed_value, s.stopped_reason


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--bar', type=float, required=True,
                    help='calibrated minimum relative improvement, e.g. 0.02598')
    ap.add_argument('--baseline-bar', type=float, default=0.005)
    a = ap.parse_args(argv)
    print('%-26s %-22s %-22s %s' % ('run', 'actual (bar %.3f%%)' % (100 * a.baseline_bar),
                                    'calibrated (%.3f%%)' % (100 * a.bar), 'changes?'))
    changed = 0
    for lab, rel in RUNS:
        p = os.path.join(A, rel)
        if not os.path.exists(p):
            print('%-26s %s' % (lab, 'not_reconstructable: artifact absent'))
            continue
        rep = json.load(open(p))
        i0, c0, v0, _r0 = replay(rep, a.baseline_bar)
        i1, c1, v1, _r1 = replay(rep, a.bar)
        b0 = os.path.basename((c0 or '-').rstrip('/'))
        b1 = os.path.basename((c1 or '-').rstrip('/'))
        diff = (b0 != b1) or (i0 != i1)
        if diff:
            changed += 1
        print('%-26s stop@%-3s %-12s stop@%-3s %-12s %s'
              % (lab, i0, b0.replace('snapshot_best_step_', 's'), i1,
                 b1.replace('snapshot_best_step_', 's'),
                 'SELECTION CHANGED' if b0 != b1 else ('stops earlier' if diff else 'same')))
    print()
    print('runs whose stop point or selection would change: %d of %d' % (changed, len(RUNS)))
    print('NOTE: a replay cannot simulate a different run -- a counterfactual that stops')
    print('earlier would never have produced the later evaluations. It answers where the')
    print('recorded curve would have been cut, and what the minimum up to that cut was.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
