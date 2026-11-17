#!/usr/bin/env python
"""Item 3: does the design-intent label earn its place? Three ADAPTERS, one prompt set.

WHY THE SHAPE IS DIFFERENT FROM THE POCKET ABLATION. The pocket lives in the prompt, so it can
be ablated at inference and all eight arms share one adapter. The design intent lives in the
COMPLETION -- it is what the model was taught to say, not something it is shown -- so there is no
prompt arm to corrupt. The arms here are three checkpoints trained on three nested corpora, run
over the SAME 64 held-out inputs:

    PocketPair-9k   chemdfm_pocket_g3g4_ctrl    8,917 rows, no intent rows     val 0.6031
    PocketPair-10k  chemdfm_pocket_g3g4_intent  +1,885 gi_v3_design_intent     val 0.5863
    PocketPair-14k  chemdfm_pocket_g3g4_int_ext +3,682 external intent rows    val 0.5944

All 64 inputs are in VAL for all three corpora and the 262-row val split is byte-identical across
them, which is what makes the comparison free and leakage-clean.

THE CONFOUND, STATED UP FRONT: the intent rows are ADDITIONAL rows, not relabelled ones, so
9k->10k is +1,885 rows AND +intent. A difference here cannot be attributed to the label until a
size-matched control (9k + 1,885 non-intent rows) is trained. Nothing below should be read as
"the intent label causes this".

The metric order follows the pocket ablation's lesson: recovery of the analogue the chemists
actually made comes first, molecule quality second, and anything measured on the PROSE last --
`intent_column_does_not_separate` already showed that scoring intent by its phrasing measures the
template and reaches p=1.000 on usefulness, so the purpose-clause rate here is descriptive only.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED
from rdkit.Chem import rdFingerprintGenerator as rfg
from scipy import stats

RDLogger.DisableLog('rdApp.*')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(ROOT, 'experiments/covalentformer/v6')
OUT = os.path.join(ROOT, 'results/paper_evaluation/intent_ablation.json')
NEAR = 0.8

try:
    from rdkit.Chem import RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
except Exception:
    sascorer = None

MFP = rfg.GetMorganGenerator(radius=2, fpSize=2048)
RES = re.compile(r'\b([A-Z]{3})\s?(\d{1,4})\b')
# Forward-looking clauses. Descriptive only -- see the docstring.
PURPOSE = re.compile(r'\b(should|to improve|in order to|aiming|intended to|so as to|'
                     r'to gain|to recover|to restore|to pick up|to trade)\b', re.I)

SOURCES = [
    ('PocketPair-9k', os.path.join(V6, 'intent_gens_ctrl.jsonl'), None),
    ('PocketPair-10k', os.path.join(V6, 'intent_gens_intent.jsonl'), None),
    ('PocketPair-14k', os.path.join(V6, 'pocket_swap_cohort_gens.jsonl'), 'true'),
]


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return (m, MFP.GetFingerprint(m)) if m else (None, None)


def score_row(r):
    """Per-input summary over the sampled generations (the greedy draw is excluded)."""
    ref_m, ref_fp = fp(r.get('reference_analogue') or r.get('analogue_smiles'))
    ref_can = Chem.MolToSmiles(ref_m) if ref_m else None
    inp_m, inp_fp = fp(r.get('input_smiles'))
    shown = {x.upper() for x in (r.get('table_residues') or [])}

    d = defaultdict(list)
    best_ref = 0.0
    exact = near = 0
    for g in r['generations']:
        if g.get('decode') == 'greedy':
            continue
        m, f = fp(g.get('gen_smiles'))
        d['valid'].append(1.0 if m else 0.0)
        if m:
            can = Chem.MolToSmiles(m)
            d['qed'].append(QED.qed(m))
            if sascorer is not None:
                d['sa'].append(sascorer.calculateScore(m))
            if inp_fp is not None:
                d['tc_to_input'].append(DataStructs.TanimotoSimilarity(inp_fp, f))
            if ref_fp is not None:
                t = DataStructs.TanimotoSimilarity(ref_fp, f)
                best_ref = max(best_ref, t)
                exact += int(can == ref_can)
                near += int(t >= NEAR)
        s = g.get('gen_sentence') or ''
        named = {a.upper() + n for a, n in RES.findall(s)}
        if named:
            d['frac_in_shown'].append(len(named & shown) / len(named))
        d['n_named'].append(float(len(named)))
        d['purpose'].append(1.0 if PURPOSE.search(s) else 0.0)
        d['sent_chars'].append(float(len(s)))

    out = {k: float(np.mean(v)) for k, v in d.items() if v}
    out['maxTc_to_ref'] = best_ref
    out['rec_exact'] = 1.0 if exact else 0.0
    out['rec_near'] = 1.0 if near else 0.0
    return out


def main():
    per = {}
    for name, path, arm in SOURCES:
        if not os.path.exists(path):
            print('MISSING %s -- %s' % (name, path))
            return 2
        rows = [json.loads(l) for l in open(path)]
        if arm:
            rows = [r for r in rows if r.get('swap_arm') == arm]
        by_t = {}
        for r in rows:
            if r.get('target') and r.get('split') == 'val':
                by_t[r['target']] = score_row(r)
        per[name] = by_t
        print('%-16s %3d inputs' % (name, len(by_t)))

    names = [n for n, _, _ in SOURCES]
    common = sorted(set.intersection(*[set(per[n]) for n in names]))
    print('common held-out inputs: %d' % len(common))

    keys = ['rec_exact', 'rec_near', 'maxTc_to_ref', 'qed', 'sa', 'tc_to_input',
            'valid', 'frac_in_shown', 'n_named', 'purpose', 'sent_chars']
    hdr = ['adapter', 'rec_ex', 'rec_near', 'maxTc_ref', 'QED', 'SA', 'Tc→inp',
           'valid', 'in_shown', '#res', 'purpose', 'chars']
    print('\n' + '%-16s' % hdr[0] + ''.join('%10s' % h for h in hdr[1:]))
    table = {}
    for n in names:
        row = {}
        for k in keys:
            v = [per[n][t][k] for t in common if k in per[n][t]]
            row[k] = float(np.mean(v)) if v else None
        table[n] = row
        print('%-16s' % n + ''.join(
            '%10s' % ('--' if row[k] is None else '%.3f' % row[k]) for k in keys))

    print('\npaired Wilcoxon on the %d common inputs' % len(common))
    tests = {}
    for a, b in [('PocketPair-10k', 'PocketPair-9k'),
                 ('PocketPair-14k', 'PocketPair-9k'),
                 ('PocketPair-14k', 'PocketPair-10k')]:
        print('  %s  vs  %s' % (a, b))
        for k in ['rec_near', 'maxTc_to_ref', 'qed', 'sa', 'tc_to_input',
                  'frac_in_shown', 'purpose']:
            x = np.array([per[a][t].get(k, np.nan) for t in common], float)
            y = np.array([per[b][t].get(k, np.nan) for t in common], float)
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            if len(x) < 5 or np.allclose(x, y):
                print('    %-14s delta %+.4f   (no variation to test)'
                      % (k, x.mean() - y.mean() if len(x) else 0.0))
                continue
            p = stats.wilcoxon(x, y).pvalue
            tests['%s|%s|%s' % (a, b, k)] = {'delta': float(x.mean() - y.mean()),
                                             'p': float(p), 'n': int(len(x))}
            print('    %-14s delta %+.4f   p=%.4f   n=%d' % (k, x.mean() - y.mean(), p, len(x)))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({'n_inputs': len(common), 'means': table, 'paired': tests},
              open(OUT, 'w'), indent=1)
    print('\nwrote %s' % OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
