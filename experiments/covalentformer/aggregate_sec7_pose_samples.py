#!/usr/bin/env python
"""Reduce the 5 per-diffusion-sample pose CSVs to a median and a spread per molecule.

Why this exists. rescue-78 ran Boltz with --diffusion_samples 1, so every pose number
it reports is a single draw from a stochastic generative model with no indication of
how reproducible it is. A d_SG of 3.9 A from one sample and a d_SG of 3.9 +- 0.2 A over
five are very different claims, and only the second one can carry a geometric argument.

So each pose column X becomes:
    X          median over the samples that produced a value
    X_spread   max - min over those samples
    X_n        how many of the 5 samples contributed

Rules applied here, deliberately:
  * Median, not mean. Boltz occasionally emits one badly placed pose; a mean lets that
    single draw move the reported number, a median does not.
  * Boolean/categorical columns (geom_ok, xtb_status, ...) are reduced by majority, and
    their _spread is the fraction of samples dissenting -- a 3/5 geom_ok is reported as
    True with spread 0.4, never silently as True.
  * A molecule with no successful sample keeps NaN. It is never filled from the cohort.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, 'data/tier4_scored')
WORKING = os.path.join(D, 'sec7_145_working.csv')

# Columns that only exist once per molecule; they must not be aggregated or suffixed.
IDENT = {'row_id', 'rescue_row_id', 'smiles', 'seed_smi', 'method', '_tier',
         '_source_cohort', 'tox_alert_names', 'pIC50_method', 'closest_lead',
         'xtb_status', 'prexsyn_best_route_str'}


def main():
    paths = sorted(glob.glob(os.path.join(D, 'sec7_145_pose_s*.csv')))
    if not paths:
        print('no per-sample CSVs found -- nothing to aggregate')
        return 1
    print('aggregating %d samples: %s' % (len(paths), [os.path.basename(p) for p in paths]))

    base = pd.read_csv(WORKING, low_memory=False)
    frames = [pd.read_csv(p, low_memory=False).set_index('row_id') for p in paths]

    # only columns the pose stage actually introduced
    new_cols = [c for c in frames[0].columns
                if c not in base.columns and c not in IDENT]
    print('pose columns introduced: %d' % len(new_cols))

    out = base.set_index('row_id')
    n_num = n_cat = 0
    for c in new_cols:
        stack = pd.concat([f[c] for f in frames], axis=1)
        # .astype('float64') is not decoration: pd.to_numeric leaves a BOOLEAN column boolean, and
        # the spread line below then does max - min on bools, which numpy refuses outright
        # ("numpy boolean subtract ... is not supported"). That killed the whole aggregate on the
        # first boolean column it met (geom_ok / mPAE_min_available) after all five samples had
        # already been computed. Casting sends booleans through the numeric branch, where for an
        # odd sample count the median IS the majority vote the docstring promises, and the spread
        # becomes 1.0 whenever any sample dissents.
        num = stack.apply(lambda s: pd.to_numeric(s, errors='coerce')).astype('float64')
        # treat as numeric if any sample produced a number
        if num.notna().any().any():
            out[c] = num.median(axis=1, skipna=True)
            out[c + '_spread'] = num.max(axis=1) - num.min(axis=1)
            out[c + '_n'] = num.notna().sum(axis=1)
            n_num += 1
        else:
            # majority vote; spread = fraction dissenting from the winner
            def _mode(r):
                v = r.dropna()
                if v.empty:
                    return np.nan, np.nan
                vc = v.value_counts()
                return vc.index[0], 1.0 - vc.iloc[0] / len(v)
            m = stack.apply(_mode, axis=1)
            out[c] = [x[0] for x in m]
            out[c + '_spread'] = [x[1] for x in m]
            out[c + '_n'] = stack.notna().sum(axis=1)
            n_cat += 1

    out = out.reset_index()
    out.to_csv(WORKING, index=False)
    print('reduced %d numeric + %d categorical pose columns' % (n_num, n_cat))
    print('wrote %s : %d rows x %d cols' % (WORKING, len(out), len(out.columns)))

    # a short reproducibility read-out on the metrics that carry the geometric claim
    for c in ('d_SG', 'burgi_dunitz_dev_deg', 'boltz_iptm', 'pocket_occupancy_pct'):
        if c in out.columns and out[c].notna().any():
            print('  %-24s median %8.3f   median spread %8.3f  (n=%d mols)'
                  % (c, out[c].median(), out[c + '_spread'].median(),
                     int(out[c].notna().sum())))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
