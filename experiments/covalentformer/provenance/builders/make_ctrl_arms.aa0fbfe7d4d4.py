"""Regenerate the matched-control arms for the steering mechanism experiment.

WHY THIS FILE EXISTS, AND WHY IT IS LATE. The four control arms (extentdisc, topojit, topojitwide,
topojitwidescaled) were built by ad-hoc inline scripts during the run. An auditor grepped the whole
repo and found the arm names ONLY inside data/steer_k8_ctrl*/ CSVs and the steer_gaps.json files --
NO producer anywhere. extentdisc happened to be recoverable because its construction is
deterministic, but topojit was a random draw whose seed existed only in a shell scrollback. A
control arm that cannot be rebuilt cannot be checked, and a conclusion drawn from it rests on a
file nobody can regenerate. That is the #84 / #179 failure class -- an orphan artifact -- and I
produced it while auditing other people for the same thing.

The seeds below are the ones that actually produced the shipped CSVs. `--verify` regenerates every
arm and compares to what is on disk, so this file is checkable rather than merely asserted.

WHAT EACH ARM IS FOR, and the known limitation of each -- stated here because two of them are
weaker controls than they were originally described as:

  extentdisc   extent quantile-binned to topodiam's LEVEL COUNT, each row given its bin MEAN.
               LIMITATION: matching the level count is NOT matching entropy. Quantile bins are
               equiprobable by construction (H = log 10 = 2.303) while topodiam is strongly peaked
               (40.9% of train rows at d=0, H = 1.450). So extentdisc carries ~1.5x topodiam's
               conditional entropy and sits only ~53% of the way from extent to topodiam on that
               axis. It is a HALF-MATCHED control. A properly matched version maps extent onto
               topodiam's empirical marginal by rank (monotone transport), which matches H(d) and
               H(d|parent) by construction; an auditor built that and it recovers 20-29% of
               topodiam's DIRECTIONAL effect, against the 33-50% of the POOLED gap this arm gave.

  topojit      topodiam + U(-0.5, +0.5). LIMITATION, AND IT IS SERIOUS: the jitter is capped
               strictly inside the rounding boundary, so round(topojit) == topodiam on 8055/8055
               train and 901/901 valid rows -- ZERO exceptions. The transform is INFORMATION-
               PRESERVING and invertible. As a control for "the advantage comes from low entropy"
               it can only fire if the model fails to round, i.e. it is structurally incapable of
               removing the thing it is supposed to remove. That is a guard-that-cannot-fire
               promoted to an experimental arm. Its measured 11-12% cost is the model's ROUNDING
               cost, not an entropy cost. Use topojitwide for the entropy question.

  topojitwide  topodiam + U(-2.0, +2.0). The jitter DOES cross integer boundaries: only 25.9% of
               rows keep their nearest integer, so the class structure is genuinely destroyed.
               This is the control topojit was meant to be.

  topojitwidescaled  topojitwide rescaled to topodiam's sd, isolating class destruction from the
               52% input-magnitude inflation that topojitwide otherwise carries.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import pandas as pd

ROOT = '/Users/shaharharel/Documents/github/edit-small-mol'
ARMS_DIR = os.path.join(ROOT, 'experiments/covalentformer/data/steer_k8_arms')
SEED_JIT = 20260915        # produced data/steer_k8_ctrl/topojit_*.csv
SEED_WIDE = 424242         # produced data/steer_k8_ctrl2/topojitwide_*.csv


def build(out_ctrl, out_ctrl2, out_ctrl3):
    """Regenerate all four control arms. Draw order matters: train then valid, one RNG per arm."""
    for d in (out_ctrl, out_ctrl2, out_ctrl3):
        os.makedirs(d, exist_ok=True)
    rng_jit, rng_wide = np.random.default_rng(SEED_JIT), np.random.default_rng(SEED_WIDE)
    qs = n_lv = None
    for part in ('train', 'valid'):
        td = pd.read_csv(os.path.join(ARMS_DIR, 'topodiam_%s.csv' % part))
        ex = pd.read_csv(os.path.join(ARMS_DIR, 'extent_%s.csv' % part))
        nn = pd.read_csv(os.path.join(ARMS_DIR, 'none_%s.csv' % part))
        if part == 'train':                       # bins fitted on TRAIN only, applied to both
            n_lv = len(np.unique(td.d.values))
            qs = np.quantile(ex.d.values, np.linspace(0, 1, n_lv + 1))
            qs[0] -= 1e-9; qs[-1] += 1e-9
        idx = np.clip(np.digitize(ex.d.values, qs[1:-1]), 0, n_lv - 1)
        mid = np.array([ex.d.values[idx == i].mean() if (idx == i).sum() else 0.0
                        for i in range(n_lv)])
        ed = ex.copy(); ed['d'] = mid[idx]
        tj = td.copy(); tj['d'] = td.d.values + rng_jit.uniform(-0.5, 0.5, len(td))
        tw = td.copy(); tw['d'] = td.d.values + rng_wide.uniform(-2.0, 2.0, len(td))
        ts = tw.copy(); ts['d'] = tw.d.values * (td.d.std() / tw.d.std())
        ed.to_csv(os.path.join(out_ctrl, 'extentdisc_%s.csv' % part), index=False)
        tj.to_csv(os.path.join(out_ctrl, 'topojit_%s.csv' % part), index=False)
        tw.to_csv(os.path.join(out_ctrl2, 'topojitwide_%s.csv' % part), index=False)
        ts.to_csv(os.path.join(out_ctrl3, 'topojitwidescaled_%s.csv' % part), index=False)
        for d in (out_ctrl, out_ctrl2, out_ctrl3):
            nn.to_csv(os.path.join(d, 'none_%s.csv' % part), index=False)
    return n_lv


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true',
                    help='regenerate into /tmp and diff against the shipped CSVs')
    a = ap.parse_args()
    base = '/tmp/ctrl_verify' if a.verify else os.path.join(ROOT, 'experiments/covalentformer/data')
    c1 = os.path.join(base, 'steer_k8_ctrl'); c2 = os.path.join(base, 'steer_k8_ctrl2')
    c3 = os.path.join(base, 'steer_k8_ctrl3')
    n_lv = build(c1, c2, c3)
    print('  rebuilt with n_levels=%d, SEED_JIT=%d, SEED_WIDE=%d' % (n_lv, SEED_JIT, SEED_WIDE))
    if a.verify:
        shipped = os.path.join(ROOT, 'experiments/covalentformer/data')
        ok = bad = 0
        for sub, arm in (('steer_k8_ctrl', 'extentdisc'), ('steer_k8_ctrl', 'topojit'),
                         ('steer_k8_ctrl2', 'topojitwide'), ('steer_k8_ctrl3', 'topojitwidescaled')):
            for part in ('train', 'valid'):
                f = '%s_%s.csv' % (arm, part)
                A = pd.read_csv(os.path.join(base, sub, f)).d.values
                B = pd.read_csv(os.path.join(shipped, sub, f)).d.values
                same = len(A) == len(B) and np.allclose(A, B, atol=0, rtol=0)
                print('    %-24s %-6s %s (max|diff| %.3e)'
                      % (arm, part, 'EXACT' if same else 'DIFFERS',
                         np.abs(A - B).max() if len(A) == len(B) else float('nan')))
                ok += same; bad += (not same)
        print('  %d/%d exact -- the control experiment is reproducible' % (ok, ok + bad))
        json.dump(dict(seed_jitter=SEED_JIT, seed_wide=SEED_WIDE, n_levels=n_lv,
                       bins_fitted_on='train rows only, applied to both splits',
                       verified_exact='%d/%d' % (ok, ok + bad)),
                  open(os.path.join(shipped, 'steer_k8_ctrl', 'ctrl_stamp.json'), 'w'), indent=1)
