"""PRIORITY 1 decisive-numbers harness. Read-only. Runs on any steer_* dir.

(a) FRACTION OF PARENTS WITH EXACTLY ONE VARIANT      (b) variants/parent PRE- and POST-cap, rows/_comp
(c) final row count vs the pre-registered projection  (d) TOP-1%/TOP-5% Murcko scaffold share, PRE-CAP
(e) extent_dir balance + extent_delta bidirectionality
(f) SPLIT LEAKAGE on CANONICAL smiles + nearest-neighbour Tanimoto (TC>0.95 is leaked even if !=)
"""
import os, sys, json, argparse, collections
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

PROJ_N, PROJ_LO, PROJ_HI, TARGET = 8168, 7306, 9155, 15000
PRED_TOP5 = (0.256, 0.259)
PRED_TOP1 = (0.05, 0.08)


def canon(s, c={}):
    if s in c: return c[s]
    m = Chem.MolFromSmiles(s)
    c[s] = Chem.MolToSmiles(m) if m is not None else None
    return c[s]


def scaf(s, c={}):
    if s in c: return c[s]
    try:
        m = Chem.MolFromSmiles(s)
        c[s] = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else s
    except Exception:
        c[s] = s
    return c[s]


def fpb(s, c={}):
    if s in c: return c[s]
    m = Chem.MolFromSmiles(s)
    c[s] = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None
    return c[s]


def kstats(d, label):
    k = d.groupby('parent').size()
    print('  %-22s rows %6d  parents %6d  k: mean %.4f med %.1f p10 %.0f p90 %.0f max %d '
          '| FRAC_k==1 %.4f | frac_rows_in_k1 %.4f'
          % (label, len(d), len(k), k.mean(), k.median(), np.percentile(k, 10),
             np.percentile(k, 90), k.max(), (k == 1).mean(), k[k == 1].sum() / len(d)))
    return dict(rows=int(len(d)), parents=int(len(k)), k_mean=float(k.mean()),
                k_median=float(k.median()), k_max=int(k.max()),
                frac_k_eq_1=float((k == 1).mean()),
                frac_rows_in_k1=float(k[k == 1].sum() / len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--nn', type=int, default=1)
    a = ap.parse_args()
    D = a.dir; tag = a.tag or os.path.basename(D.rstrip('/'))
    out = {}
    pc = os.path.join(D, 'steer_pairs_UNCAPPED.csv')
    fc = os.path.join(D, 'steer_pairs.csv')
    print('########## %s' % tag)

    # ---------- (b) pre-cap / post-cap yield, (a) frac k==1 ----------
    print('\n(a)+(b) REALISED VARIANTS PER PARENT')
    pre = None
    if os.path.exists(pc):
        pre = pd.read_csv(pc); out['precap'] = kstats(pre, 'PRE-cap (UNCAPPED)')
    else:
        print('  PRE-cap frame ABSENT (%s) -- cannot measure pre-cap yield' % os.path.basename(pc))
    if not os.path.exists(fc):
        print('  FINAL FRAME ABSENT -- stopping'); return
    d = pd.read_csv(fc)
    out['final'] = kstats(d, 'POST-cap (shipped)')
    print('  >>> HEADLINE (a): FRACTION OF PARENTS WITH EXACTLY ONE VARIANT = %.4f'
          % out['final']['frac_k_eq_1'])
    print('      comparables: steer_smoke2 0.6019   steer_smoke3 0.4474')
    if '_comp' in d.columns:
        c = d.groupby('_comp').size()
        print('  rows per union-find component `_comp`: n_comp %d  mean %.4f med %.1f p90 %.0f max %d'
              % (len(c), c.mean(), c.median(), np.percentile(c, 90), c.max()))
        out['comp'] = dict(n_comp=int(len(c)), mean=float(c.mean()), max=int(c.max()))
    else:
        print('  NO _comp COLUMN in shipped frame')

    # ---------- (c) row count vs pre-registered projection ----------
    n = len(d)
    print('\n(c) FINAL ROW COUNT = %d' % n)
    print('    pre-registered projection %d  [95%% CI %d..%d]   -> %s'
          % (PROJ_N, PROJ_LO, PROJ_HI, 'INSIDE CI' if PROJ_LO <= n <= PROJ_HI else '*** OUTSIDE CI ***'))
    print('    stated target %d -> shortfall %.1f%%   G1 bar (0.5*target=%d) -> %s'
          % (TARGET, 100 * (1 - n / TARGET), TARGET // 2, 'PASSES' if n >= TARGET / 2 else 'WOULD FAIL G1'))
    out['n_rows'] = int(n)

    # ---------- (d) scaffold concentration on the FULL PRE-CAP frame ----------
    print('\n(d) MURCKO SCAFFOLD CONCENTRATION (full PRE-CAP frame, parent scaffolds)')
    src = pre if pre is not None else d
    note = 'pre-cap' if pre is not None else 'POST-CAP FALLBACK (pre-cap absent -- NOT comparable)'
    sc = src.parent.map(scaf)
    vc = sc.value_counts(); nu = sc.nunique()
    k1 = max(1, int(0.01 * nu)); k5 = max(1, int(0.05 * nu))
    s1 = vc.head(k1).sum() / len(src); s5 = vc.head(k5).sum() / len(src)
    print('    frame=%s  n_rows %d  n_unique_scaffolds %d  (k1=%d, k5=%d)' % (note, len(src), nu, k1, k5))
    print('    TOP-1%% share = %.4f (%.2f%%)   PREDICTED %.0f-%.0f%%  -> %s'
          % (s1, 100*s1, 100*PRED_TOP1[0], 100*PRED_TOP1[1],
             'INSIDE' if PRED_TOP1[0] <= s1 <= PRED_TOP1[1] else '*** OUTSIDE PREDICTION ***'))
    print('    TOP-5%% share = %.4f (%.2f%%)   PREDICTED %.1f-%.1f%%  -> %s'
          % (s5, 100*s5, 100*PRED_TOP5[0], 100*PRED_TOP5[1],
             'INSIDE' if PRED_TOP5[0] <= s5 <= PRED_TOP5[1] else '*** OUTSIDE PREDICTION ***'))
    print('    G7 bar is 0.15 on top-1%% -> %s' % ('PASSES' if s1 <= 0.15 else 'WOULD FAIL G7'))
    out['top1pct_scaffold_share'] = float(s1); out['top5pct_scaffold_share'] = float(s5)

    # ---------- (e) label balance / bidirectionality ----------
    print('\n(e) LABEL')
    if 'extent_dir' in d.columns:
        vcd = d.extent_dir.value_counts(normalize=True)
        print('    extent_dir: ' + '  '.join('%s %.4f' % (k, v) for k, v in vcd.items())
              + '   | majority %.4f (G5 bar 0.95 -> %s)'
              % (vcd.max(), 'PASSES' if vcd.max() <= 0.95 else 'WOULD FAIL G5'))
        out['extent_dir'] = {str(k): float(v) for k, v in vcd.items()}
    if 'extent_delta' in d.columns:
        e = d.extent_delta.astype(float)
        print('    extent_delta: mean %+.4f  med %+.4f  sd %.4f  frac>0 %.4f  skew %.3f  min %+.2f max %+.2f'
              % (e.mean(), e.median(), e.std(), (e > 0).mean(), e.skew(), e.min(), e.max()))
        print('    BIDIRECTIONAL? frac>0 = %.4f (0.50 = perfectly bidirectional)' % (e > 0).mean())
        # which deadband reproduces the shipped dir column
        if 'extent_dir' in d.columns:
            for db in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
                lab = np.where(np.abs(e) <= db, 'same', np.where(e > 0, 'up', 'down'))
                ag = (lab == d.extent_dir.values).mean()
                if ag > 0.999:
                    print('    extent_dir REPRODUCES from extent_delta at deadband %.2f (agree %.4f)' % (db, ag))
        out['extent_delta'] = dict(mean=float(e.mean()), sd=float(e.std()), frac_pos=float((e > 0).mean()))

    # ---------- (f) SPLIT LEAKAGE ----------
    if 'split' not in d.columns:
        print('\n(f) NO split COLUMN'); json.dump(out, open('/tmp/qa2/%s.json' % tag, 'w'), indent=1); return
    print('\n(f) SPLIT LEAKAGE')
    tr, va = d[d.split == 'train'], d[d.split == 'valid']
    print('    train %d rows / valid %d rows (%.2f%% valid)' % (len(tr), len(va), 100*len(va)/len(d)))
    # non-canonical fraction -- the premise of the concern
    ups = sorted(set(d.parent)); uvs = sorted(set(d.variant))
    nc_p = sum(1 for s in ups if canon(s) is not None and canon(s) != s) / max(len(ups), 1)
    nc_v = sum(1 for s in uvs if canon(s) is not None and canon(s) != s) / max(len(uvs), 1)
    print('    NON-CANONICAL raw strings: parents %.4f  variants %.4f  (split runs on RAW strings)'
          % (nc_p, nc_v))
    out['noncanonical_parent_frac'] = float(nc_p); out['noncanonical_variant_frac'] = float(nc_v)
    for name, keyfn in (('RAW string', lambda s: s), ('CANONICAL', canon)):
        trp = set(map(keyfn, tr.parent)); vap = set(map(keyfn, va.parent))
        trv = set(map(keyfn, tr.variant)); vav = set(map(keyfn, va.variant))
        tr_any, va_any = trp | trv, vap | vav
        print('    [%-10s] parent^parent %3d | variant^variant %3d | train-par^val-var %3d | '
              'train-var^val-par %3d | ANY-ROLE %3d'
              % (name, len(trp & vap), len(trv & vav), len(trp & vav), len(trv & vap),
                 len(tr_any & va_any)))
        out['overlap_' + name.split()[0].lower()] = dict(
            parent=len(trp & vap), variant=len(trv & vav), any_role=len(tr_any & va_any))
    # nearest-neighbour Tanimoto: every VALID molecule vs the whole TRAIN molecule set
    if a.nn:
        trm = sorted({canon(s) for s in set(tr.parent) | set(tr.variant)} - {None})
        vam = sorted({canon(s) for s in set(va.parent) | set(va.variant)} - {None})
        tfps = [f for f in (fpb(s) for s in trm) if f is not None]
        best = []
        for s in vam:
            f = fpb(s)
            if f is None: continue
            best.append(max(DataStructs.BulkTanimotoSimilarity(f, tfps)))
        best = np.array(best)
        print('    NN TANIMOTO, %d valid molecules vs %d train molecules:' % (len(best), len(tfps)))
        print('      mean %.4f  med %.4f  p90 %.4f  p99 %.4f  max %.4f'
              % (best.mean(), np.median(best), np.percentile(best, 90), np.percentile(best, 99), best.max()))
        for t in (0.99, 0.95, 0.90, 0.80, 0.70):
            print('      frac at TC >= %.2f : %.4f  (%d molecules)' % (t, (best >= t).mean(), int((best >= t).sum())))
        out['nn_tanimoto'] = dict(mean=float(best.mean()), p99=float(np.percentile(best, 99)),
                                  frac_ge_095=float((best >= 0.95).mean()),
                                  frac_ge_090=float((best >= 0.90).mean()))
    json.dump(out, open('/tmp/qa2/%s.json' % tag, 'w'), indent=1)
    print('\n[json -> /tmp/qa2/%s.json]' % tag)


if __name__ == '__main__':
    main()
