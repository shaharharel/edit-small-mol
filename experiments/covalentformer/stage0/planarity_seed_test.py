#!/usr/bin/env python
"""IS OUR COHORT planar_dev A MOLECULAR PROPERTY OR AN RNG READOUT?

steer_params.phi_planar_dev carries a RuntimeError guard saying this quantity is a conformer-seed
lottery. That guard was written about the MANUSCRIPT pipeline. This file asks the same question of
OUR cohort column, which is produced by compute_planar_2d_e2._compute_2d_one with a hardcoded
p.randomSeed = 42 and a SINGLE embedding -- i.e. by construction the same estimator.

DECISION RULE, STATED BEFORE THE NUMBERS (so neither outcome can be narrated after the fact):
  the reported cohort-mean differences are 1.14 deg (planarity UP vs none) and 11.8 deg
  (linker UP vs its none). If the SD of a cohort mean across seeds exceeds 3 deg, the 1.14 is
  dead; if it exceeds ~6 deg, the 11.8 is dead too and every planarity number in the project is
  retracted as a point estimate.

Also reported, because a mean on a two-state distribution is a vote and not a location:
  median, IQR, and frac<10 deg -- the planar-basin fraction, which is the honest statistic.
"""
from __future__ import annotations
import os, sys, csv, glob, json, argparse, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # -> edit-small-mol
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from rdkit import RDLogger                                        # noqa: E402
RDLogger.DisableLog('rdApp.*')
import compute_planar_2d_e2 as P2D                                # noqa: E402


def _one(args):
    """Recompute planar_dev for ONE molecule at ONE seed, by monkeypatching the module-level
    ETKDG seed. _compute_2d_one hardcodes p.randomSeed = 42, so the seed cannot be passed in."""
    smi, seed = args
    import compute_planar_2d_e2 as _m
    from rdkit.Chem import AllChem as _AC

    # PATCH EmbedMolecule, NOT ETKDGv3. My first attempt patched the params FACTORY, but
    # _compute_2d_one does `p = AllChem.ETKDGv3()` and then `p.randomSeed = 42` on the NEXT
    # LINE -- so the factory patch was overwritten before it was ever used and all four seeds
    # returned bit-identical values. That looked like "the metric is seed-stable" and would
    # have been reported as one. Setting the seed on the params object at EMBED time is the
    # last write before RDKit reads it, so it cannot be clobbered.
    _orig = _AC.EmbedMolecule

    def _patched(mol, p=None, *a2, **k2):
        if p is not None:
            try:
                p.randomSeed = seed
            except Exception:
                pass
        return _orig(mol, p, *a2, **k2) if p is not None else _orig(mol, *a2, **k2)
    _AC.EmbedMolecule = _patched
    try:
        r = _m._compute_2d_one((0, smi))
    except Exception:
        return smi, seed, None
    finally:
        _AC.EmbedMolecule = _orig
    v = r.get('planar_dev_deg') if isinstance(r, dict) else None
    try:
        return smi, seed, (float(v) if v is not None else None)
    except (TypeError, ValueError):
        return smi, seed, None


def summarise(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return {'n': n, 'mean': sum(s) / n, 'median': s[n // 2],
            'q1': s[n // 4], 'q3': s[(3 * n) // 4],
            'frac_lt10': sum(1 for v in s if v < 10.0) / n,
            'frac_gt30': sum(1 for v in s if v > 30.0) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohorts', default='cohorts')
    ap.add_argument('--tags', default='warhead_planarity__instr_UP,warhead_planarity__none,'
                                      'linker_atom_count__instr_UP,linker_atom_count__none')
    ap.add_argument('--seeds', default='42,1,7,2024')
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--procs', type=int, default=7)
    ap.add_argument('--out', default='results/matrix/PLANARITY_SEED_TEST.json')
    a = ap.parse_args()

    seeds = [int(x) for x in a.seeds.split(',')]
    tags = [t.strip() for t in a.tags.split(',') if t.strip()]

    cohorts = {}
    for t in tags:
        f = os.path.join(a.cohorts, t + '.csv')
        if not os.path.exists(f):
            print('MISSING %s' % f); continue
        smis = [r['generated'] for r in csv.DictReader(open(f)) if r.get('generated')]
        # SAME molecules at every seed -- the whole point is to hold the molecules fixed.
        cohorts[t] = smis[:a.n]
    if not cohorts:
        print('no cohorts found'); return 2

    jobs = [(s, sd) for smis in cohorts.values() for s in smis for sd in seeds]
    jobs = list(dict.fromkeys(jobs))
    print('cohorts %d | molecules/cohort %d | seeds %s | jobs %d'
          % (len(cohorts), a.n, seeds, len(jobs))); sys.stdout.flush()

    import multiprocessing as mp
    cache = {}
    with mp.Pool(a.procs) as pool:
        for i, (smi, sd, v) in enumerate(pool.imap_unordered(_one, jobs, chunksize=4)):
            cache[(smi, sd)] = v
            if (i + 1) % 200 == 0:
                print('  %d/%d' % (i + 1, len(jobs))); sys.stdout.flush()

    out = {}
    print('\n%-34s %6s %8s %8s %8s %8s' % ('cohort / seed', 'n', 'mean', 'median', '<10deg', '>30deg'))
    for t, smis in cohorts.items():
        per_seed, means = {}, []
        for sd in seeds:
            d = summarise([cache.get((s, sd)) for s in smis])
            if not d:
                continue
            per_seed[str(sd)] = d
            means.append(d['mean'])
            print('%-28s s%-5d %6d %8.2f %8.2f %8.3f %8.3f'
                  % (t[:28], sd, d['n'], d['mean'], d['median'], d['frac_lt10'], d['frac_gt30']))
        # PER-MOLECULE spread across seeds: is the score a property of the molecule at all?
        permol = []
        for s in smis:
            vs = [cache.get((s, sd)) for sd in seeds]
            vs = [v for v in vs if v is not None]
            if len(vs) >= 2:
                permol.append(st.pstdev(vs))
        out[t] = {'per_seed': per_seed,
                  'cohort_mean_sd_across_seeds': (st.pstdev(means) if len(means) > 1 else None),
                  'cohort_mean_range': (max(means) - min(means)) if means else None,
                  'per_molecule_sd_mean': (sum(permol) / len(permol)) if permol else None,
                  'per_molecule_n': len(permol)}
        print('    -> cohort-mean SD across seeds %.2f deg | range %.2f | per-molecule SD %.2f\n'
              % (out[t]['cohort_mean_sd_across_seeds'] or -1,
                 out[t]['cohort_mean_range'] or -1,
                 out[t]['per_molecule_sd_mean'] or -1)); sys.stdout.flush()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as fo:
        json.dump({'seeds': seeds, 'n_per_cohort': a.n, 'cohorts': out}, fo, indent=2)

    worst = max((v['cohort_mean_sd_across_seeds'] or 0) for v in out.values())
    print('WORST cohort-mean SD across seeds: %.2f deg' % worst)
    print('VERDICT: %s' % ('planarity numbers RETRACTED as point estimates (>3 deg)'
                          if worst > 3.0 else 'cohort means are seed-stable (<3 deg)'))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
