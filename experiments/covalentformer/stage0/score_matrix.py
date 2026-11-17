#!/usr/bin/env python
"""COHORT x METRIC MATRIX — score EVERY persisted cohort on EVERY metric, covalent included.

This exists because the cohorts are now on disk. Before `--dump`, every cohort was generated,
scored in memory, and discarded, so adding a metric meant regenerating 5,000 molecules per arm.
That is the only reason no cohort on disk has ever carried a covalent-param column.

METRIC GROUPS
  generation   validity, uniqueness, novelty-vs-train, QED, MW            (cheap, always run)
  covalent     warhead_retention, warhead_class mix, linker_atom_count,
               acyl_N_motif                                               (cheap, topological)
  conformer    warhead_planarity (planar_dev_deg)                         (EXPENSIVE: ETKDG,
               2.709 s/molecule on real molecules -- 7 workers, opt-in via --with-planarity)

Every cell is reported PER COHORT. Nothing is pooled across arms: the arms differ in what they
were asked to do, so a pooled row would measure the arm mix, which is the trap that hid a
+0.027 buried_sasa benefit behind a -0.002 mean in the joint tables.
"""
from __future__ import annotations
import os, sys, csv, json, glob, argparse, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                        # noqa: E402
from rdkit.Chem import Descriptors, QED                                 # noqa: E402
RDLogger.DisableLog('rdApp.*')
from covalent_filter import classify                                    # noqa: E402
import label_molecule_params as LMP                                     # noqa: E402
from generate_and_score import param_value, precompute, param_value_cached  # noqa: E402


def cheap_metrics(gens, train_set):
    ok, uniq, novel, qeds, mws, wh_keep, lac, motifs = [], set(), 0, [], [], 0, [], collections.Counter()
    for s in gens:
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ok.append(s); uniq.add(s)
        if s not in train_set:
            novel += 1
        try:
            qeds.append(QED.qed(m)); mws.append(Descriptors.MolWt(m))
        except Exception:
            pass
        c = classify(m)
        if c and c.get('ok'):
            wh_keep += 1
            e_idx, _ = LMP.electrophile_idx(m, c['accepted'])
            if e_idx is not None:
                try:
                    v = LMP.linker_atom_count(m, e_idx)
                    if v is not None:
                        lac.append(v)
                except Exception:
                    pass
        mo = LMP.acyl_n_motif(m)
        if mo:
            motifs[mo] += 1
    n = len(gens)
    d = {'n_generated': n, 'n_valid': len(ok),
         'validity': len(ok) / n if n else 0.0,
         'uniqueness': len(uniq) / len(ok) if ok else 0.0,
         'novelty_vs_train': novel / len(ok) if ok else 0.0,
         'qed_mean': sum(qeds) / len(qeds) if qeds else None,
         'mw_mean': sum(mws) / len(mws) if mws else None,
         'warhead_retention': wh_keep / len(ok) if ok else 0.0,
         'linker_atom_count_mean': sum(lac) / len(lac) if lac else None,
         'linker_atom_count_n': len(lac),
         'acyl_motif_top': motifs.most_common(3),
         'acyl_motif_distinct': len(motifs)}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohorts', default='cohorts')
    ap.add_argument('--train', default='data/steer_v5/linker_atom_count_train.csv')
    ap.add_argument('--out', default='results/matrix/COHORT_METRIC_MATRIX.json')
    ap.add_argument('--with-planarity', action='store_true',
                    help='also compute warhead_planarity (ETKDG, ~2.7 s/molecule, 7 workers)')
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()

    train_set = set()
    if os.path.exists(a.train):
        for r in csv.DictReader(open(a.train)):
            if r.get('target'):
                train_set.add(r['target'])
    print('train reference set: %d molecules' % len(train_set)); sys.stdout.flush()

    files = sorted(glob.glob(os.path.join(a.cohorts, '*.csv')))
    print('cohorts found: %d' % len(files)); sys.stdout.flush()
    out = {}
    for f in files:
        tag = os.path.basename(f)[:-4]
        gens = [r['generated'] for r in csv.DictReader(open(f))]
        d = cheap_metrics(gens, train_set)
        out[tag] = d
        print('%-46s valid %.3f uniq %.3f novel %.3f qed %s wh %.3f'
              % (tag, d['validity'], d['uniqueness'], d['novelty_vs_train'],
                 ('%.3f' % d['qed_mean']) if d['qed_mean'] else '  n/a', d['warhead_retention']))
        sys.stdout.flush()

    if a.with_planarity:
        # One pooled precompute across ALL cohorts -- the arms share many molecules, so a single
        # parallel pass is far cheaper than one per arm.
        allsmi = [s for f in files for s in
                  (r['generated'] for r in csv.DictReader(open(f))) if s]
        print('\nprecomputing warhead_planarity for %d molecules across %d workers...'
              % (len(allsmi), a.procs)); sys.stdout.flush()
        precompute(allsmi, 'warhead_planarity', procs=a.procs)
        for f in files:
            tag = os.path.basename(f)[:-4]
            vals = [param_value_cached(r['generated'], 'warhead_planarity')
                    for r in csv.DictReader(open(f)) if r['generated']]
            vals = [v for v in vals if v is not None]
            out[tag]['planar_dev_mean'] = (sum(vals) / len(vals)) if vals else None
            out[tag]['planar_dev_median'] = (sorted(vals)[len(vals) // 2]) if vals else None
            out[tag]['planar_dev_n'] = len(vals)
            print('%-46s planar_dev mean %s median %s (n=%d)'
                  % (tag, ('%.2f' % out[tag]['planar_dev_mean']) if vals else 'n/a',
                     ('%.2f' % out[tag]['planar_dev_median']) if vals else 'n/a', len(vals)))
            sys.stdout.flush()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as fo:
        json.dump(out, fo, indent=2)
    print('\nwrote %s  (%d cohorts)' % (a.out, len(out)))


if __name__ == '__main__':
    main()
