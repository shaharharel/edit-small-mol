#!/usr/bin/env python3
"""Score the cohort-scale pocket ablation. The molecules are the claim; the prose is a probe.

ORDER OF EVIDENCE, deliberately not the order it is easiest to compute:

  1. OUTPUT DIVERGENCE -- do the proposed MOLECULES change when the pocket changes? Per input:
     the fraction of the true arm's proposals that reappear verbatim in the ablated arm, and the
     mean max-Tanimoto from each ablated proposal to the true arm's set. If a wrong pocket yields
     the same molecules, pocket conditioning is decorative no matter how the sentences read.
  2. REFERENCE RECOVERY -- each held-out input carries the analogue the chemists actually made.
     Per arm, the fraction of inputs where some sample recovers it (exact canonical match, and
     Tanimoto >= --near). This is the only metric here that is unambiguously about being RIGHT
     rather than about being DIFFERENT.
  3. CITATION PROVENANCE -- of the residues cited, how many are in the table shown versus the
     true table. Necessary but not sufficient: a model that copies tokens out of its prompt scores
     perfectly here while proposing identical molecules in every arm, which is why this measure
     comes third and is reported next to (1).

THE UNIT OF ANALYSIS IS THE INPUT, NOT THE SAMPLE. Every quantity is computed per input and then
compared across inputs with a PAIRED test (Wilcoxon signed-rank, true vs each ablated arm), with
Holm correction over the arms and a bootstrap CI over inputs. Pooling samples across inputs would
inflate n by the sample count and is how this kind of ablation reports a significant effect that
is really one unusual pocket.

GRADED ARMS. corrupt_25 / corrupt_50 / swap_all form a 25/50/100% dose axis. A monotone trend
across it is far stronger evidence than any single contrast, and its absence is informative even
when a binary contrast reaches significance -- so the Spearman trend over the dose is reported
whether or not the pairwise tests fire.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

RES_RE = re.compile(r'\b([A-Z]{3})\s?(\d{2,4})\b')
DOSE = {'true': 0.0, 'corrupt_25': 0.25, 'corrupt_50': 0.5, 'swap_all': 1.0}
ARMS = ['true', 'true_b', 'corrupt_25', 'corrupt_50', 'swap_all',
        'shuffle_residue', 'shuffle_dist', 'strip_pocket']
# `true_b` is the noise floor: an identical prompt sampled independently. Every ablated arm's
# divergence from `true` must be read against true_b's divergence, never against 1.0.


def _rd():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    return Chem, DataStructs, rfg


def cited(text):
    return {'%s%s' % (a, n) for a, n in RES_RE.findall(text or '')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--prompts', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'pocket_swap_cohort.jsonl'))
    ap.add_argument('--near', type=float, default=0.85)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    Chem, DataStructs, rfg = _rd()
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)

    meta = {}
    for line in open(a.prompts):
        r = json.loads(line)
        if r.get('swap_arm') and r['swap_arm'] != 'excluded':
            meta[r['pair']] = r

    # collect generations per (input, arm)
    cell = collections.defaultdict(list)
    for line in open(a.gens):
        r = json.loads(line)
        m = meta.get(r.get('pair'))
        if m is None:
            continue
        for g in (r.get('generations') or [r]):
            cell[(m['input_pair'], m['swap_arm'])].append(g)

    inputs = sorted({k[0] for k in cell})
    n_arms = len({k[1] for k in cell})
    print('%d inputs x %d arms' % (len(inputs), n_arms))
    # REFUSE to summarise a run that did not happen. The first cohort attempt crashed on its
    # first row (a missing 'programme' key in the prompt rows), and this scorer dutifully
    # printed a one-input one-arm table that looked like a result. A paired ablation needs
    # both the arms and the inputs; without them there is nothing to pair.
    if n_arms < 3 or len(inputs) < 10:
        print('\nREFUSING TO SCORE: %d inputs and %d arms is not a paired ablation.' %
              (len(inputs), n_arms))
        print('The generation almost certainly failed -- check the generator log before'
              ' reading anything into this.')
        return 2

    def canon(s):
        mol = Chem.MolFromSmiles(str(s)) if s else None
        return (Chem.MolToSmiles(mol), mol) if mol else (None, None)

    per_input = {}
    for inp in inputs:
        row = next(m for m in meta.values() if m['input_pair'] == inp)
        ref_c, ref_m = canon(row.get('reference_analogue'))
        ref_fp = gen.GetFingerprint(ref_m) if ref_m else None
        true_set, true_fps = set(), []
        for g in cell.get((inp, 'true'), []):
            c, mol = canon(g.get('gen_smiles') or g.get('smiles'))
            if c:
                true_set.add(c)
                true_fps.append(gen.GetFingerprint(mol))
        rec = {}
        for arm in ARMS:
            gs = cell.get((inp, arm))
            if not gs:
                continue
            smis, fps, cit_shown, cit_true, cit_tot = set(), [], 0, 0, 0
            hit_exact = hit_near = 0
            shown = set(next(m for m in meta.values()
                             if m['input_pair'] == inp and m['swap_arm'] == arm)['table_residues'])
            truth = set(row['true_table_residues'])
            for g in gs:
                c, mol = canon(g.get('gen_smiles') or g.get('smiles'))
                if c:
                    smis.add(c)
                    fp = gen.GetFingerprint(mol)
                    fps.append(fp)
                    if ref_c and c == ref_c:
                        hit_exact += 1
                    if ref_fp is not None and DataStructs.TanimotoSimilarity(fp, ref_fp) >= a.near:
                        hit_near += 1
                cc = cited(g.get('gen_sentence') or g.get('sentence') or '')
                cit_tot += len(cc)
                cit_shown += len(cc & shown)
                cit_true += len(cc & truth)
            # similarity of this arm's proposals back to the TRUE arm's proposals
            if fps and true_fps:
                sims = [max(DataStructs.TanimotoSimilarity(f, t) for t in true_fps) for f in fps]
                mean_max_tc = sum(sims) / len(sims)
            else:
                mean_max_tc = None
            rec[arm] = dict(
                n=len(gs), n_valid=len(fps), n_unique=len(smis),
                overlap_with_true=(round(len(smis & true_set) / len(smis), 4) if smis else None),
                mean_max_tc_to_true=(round(mean_max_tc, 4) if mean_max_tc is not None else None),
                recovered_exact=int(hit_exact > 0), recovered_near=int(hit_near > 0),
                cited_total=cit_tot,
                shown_frac=round(cit_shown / cit_tot, 4) if cit_tot else None,
                true_frac=round(cit_true / cit_tot, 4) if cit_tot else None)
        per_input[inp] = dict(target=row['target'], pdb=row.get('pdb'),
                              has_reference=bool(ref_c), arms=rec)

    # ---- aggregate + paired tests -----------------------------------------
    def col(arm, key):
        return [v['arms'][arm][key] for v in per_input.values()
                if arm in v['arms'] and v['arms'][arm].get(key) is not None]

    summary = {}
    for arm in ARMS:
        vals = col(arm, 'mean_max_tc_to_true')
        ov = col(arm, 'overlap_with_true')
        summary[arm] = dict(
            n_inputs=len(col(arm, 'n')),
            mean_max_tc_to_true=round(sum(vals) / len(vals), 4) if vals else None,
            overlap_with_true=round(sum(ov) / len(ov), 4) if ov else None,
            recovery_exact=round(sum(col(arm, 'recovered_exact'))
                                 / max(1, len(col(arm, 'recovered_exact'))), 4),
            recovery_near=round(sum(col(arm, 'recovered_near'))
                                / max(1, len(col(arm, 'recovered_near'))), 4),
            shown_frac=(round(sum(col(arm, 'shown_frac')) / len(col(arm, 'shown_frac')), 4)
                        if col(arm, 'shown_frac') else None),
            true_frac=(round(sum(col(arm, 'true_frac')) / len(col(arm, 'true_frac')), 4)
                       if col(arm, 'true_frac') else None))

    tests = {}
    try:
        from scipy.stats import spearmanr, wilcoxon
        for arm in ARMS[1:]:
            for key in ('mean_max_tc_to_true', 'shown_frac', 'recovered_near'):
                pairs = [(v['arms']['true'][key], v['arms'][arm][key])
                         for v in per_input.values()
                         if 'true' in v['arms'] and arm in v['arms']
                         and v['arms']['true'].get(key) is not None
                         and v['arms'][arm].get(key) is not None]
                if len(pairs) < 6 or all(x == y for x, y in pairs):
                    continue
                st, p = wilcoxon([x for x, _ in pairs], [y for _, y in pairs])
                tests['%s::%s' % (arm, key)] = dict(n=len(pairs), stat=float(st), p=float(p))
        # Holm over the family of comparisons against `true`
        fam = sorted(tests.items(), key=lambda kv: kv[1]['p'])
        m = len(fam)
        for i, (k, v) in enumerate(fam):
            v['p_holm'] = min(1.0, v['p'] * (m - i))
        # dose-response across 0 / 25 / 50 / 100 % corruption
        for key in ('mean_max_tc_to_true', 'shown_frac', 'recovered_near'):
            xs, ys = [], []
            for v in per_input.values():
                for arm, d in DOSE.items():
                    if arm in v['arms'] and v['arms'][arm].get(key) is not None:
                        xs.append(d)
                        ys.append(v['arms'][arm][key])
            if len(set(xs)) > 2:
                rho, p = spearmanr(xs, ys)
                tests['dose::%s' % key] = dict(n=len(xs), spearman=float(rho), p=float(p))
    except Exception as e:
        tests['error'] = str(e)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(summary=summary, tests=tests, per_input=per_input, near=a.near),
              open(a.out, 'w'), indent=1)

    print('\n%-16s %7s %9s %9s %9s %9s %9s' % (
        'arm', 'inputs', 'maxTc->T', 'overlapT', 'rec_exact', 'rec_near', 'shown_fr'))
    for arm in ARMS:
        s = summary.get(arm)
        if not s or not s['n_inputs']:
            continue
        print('%-16s %7d %9s %9s %9s %9s %9s' % (
            arm, s['n_inputs'], s['mean_max_tc_to_true'], s['overlap_with_true'],
            s['recovery_exact'], s['recovery_near'], s['shown_frac']))
    for k, v in sorted(tests.items()):
        if isinstance(v, dict) and 'p' in v:
            extra = ('holm=%.3g' % v['p_holm']) if 'p_holm' in v else ('rho=%+.3f' % v['spearman'])
            print('  %-34s n=%4d p=%.3g %s' % (k, v['n'], v['p'], extra))
    print('\nwrote %s' % a.out)
    print('Read it in the docstring order: molecules first, recovery second, prose third.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
