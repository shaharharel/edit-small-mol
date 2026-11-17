#!/usr/bin/env python3
"""Score the blind cohort-judgement round: what did the labellers actually say, per target?

    python experiments/covalentformer/v6/score_cohort_judgement.py
    python experiments/covalentformer/v6/score_cohort_judgement.py --task ~/Downloads/... --md out.md

WHAT THIS ROUND WAS. `build_cohort_judgement_task.py` sampled 613 candidate analogues across five
targets -- ZAP70 (mol1), BTK, JAK3, PSMB5, CathepsinK -- and asked two blind reviewers four yes/no
questions each: interesting_analogue, explanation_is_sound, intent_is_clear, would_make_it. The
reviewers could not see the cohort, the decode, the reward, or which sentence rules our own checker
had flagged; that key was written outside the task tree.

WHAT IT CAN AND CANNOT SETTLE. `would_make_it` is the only axis that is a decision rather than an
opinion about prose, so it is the headline and everything else is diagnostic. Two things make this
round weaker than it looks and both are reported rather than smoothed over:

  - TWO reviewers, so there is no majority -- only agreement or disagreement. Where they disagree
    there is no tie-break, and `both_yes` (consensus approve) and `either_yes` bracket the true
    rate. Round 1 used three chemists; this one cannot reproduce that design.
  - SELECTION IS NOT RANDOM ACROSS ARMS. The quota is round-robin over (cohort, input, decode) and
    greedy answers were force-included, so decode and cohort proportions are by construction
    (592 sampled vs 21 greedy). Cross-TARGET comparisons are fair; the greedy-vs-sampled cell is
    too small to carry a claim on its own and is printed with its n.

THE PRE-REGISTERED NEGATIVE. Round 2's sentence-rule pre-filter had recall 0.114 against round 1's
chemist majority, and among molecule-gate survivors approval was 0.385 with a clean sentence vs
0.390 with flags -- the wording rules said nothing about whether the molecule was worth making.
Only the ZAP70/mol1 slice carries `sentence_flags`, so that comparison is recomputed here on the
153 items that have them. If it reproduces, the caveat/ownership checkers stay out of selection.

TIMESTAMPS ARE REPORTED because they bear on how much weight the report can put on this. The
score_out files' mtimes give seconds-per-item; a rate far below a human reading a contact table
means these are model labellers, which is a legitimate instrument but not a chemist panel, and the
report must say which one it is.

OUTPUT: results/paper_evaluation/cohort_judgement_scored.json (+ --md for a report-ready table)
"""
from __future__ import annotations

import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
KEY = os.path.join(HERE, 'cohort_judgement_KEY_DO_NOT_SHIP.json')
TASK = os.path.expanduser('~/Downloads/covalentformer_labelling_task/cohort_judgement')
OUT = os.path.join(ROOT, 'results', 'paper_evaluation', 'cohort_judgement_scored.json')

AXES = ('interesting_analogue', 'explanation_is_sound', 'intent_is_clear', 'would_make_it')
UNIPROT = {'P43403': 'ZAP70', 'P52333': 'JAK3', 'Q06187': 'BTK',
           'P28074': 'PSMB5', 'P43235': 'CathepsinK'}


def load_labels(task):
    """reviewer -> item_id -> {axis: bool, note: str}; plus per-file mtimes for the rate check."""
    d = os.path.join(task, 'score_out')
    out = collections.defaultdict(dict)
    files = []
    for fn in sorted(os.listdir(d)):
        if fn.startswith('TEMPLATE_') or not fn.endswith('.json'):
            continue
        p = os.path.join(d, fn)
        try:
            blob = json.load(open(p))
        except json.JSONDecodeError as e:
            print('  SKIP %s (unparseable: %s)' % (fn, e))
            continue
        rev = str(blob.get('reviewer') or fn.split('rev')[-1].split('.')[0]).strip()
        cands = blob.get('candidates') or {}
        n_filled = 0
        for iid, rec in cands.items():
            if not isinstance(rec, dict):
                continue
            # An item is only counted when every axis is actually answered.
            if any(rec.get(ax) is None for ax in AXES):
                continue
            out[rev][iid] = rec
            n_filled += 1
        files.append((fn, os.path.getmtime(p), n_filled))
    return out, files


def rate(vals):
    vals = [v for v in vals if v is not None]
    return (sum(1 for v in vals if v) / len(vals)) if vals else float('nan')


def kappa(a, b):
    """Cohen's kappa on paired booleans. 0 = chance, 1 = perfect, <0 = worse than chance."""
    n = len(a)
    if n == 0:
        return float('nan')
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default=TASK)
    ap.add_argument('--key', default=KEY)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--md', default=None, help='also write a markdown table here')
    a = ap.parse_args()

    key = json.load(open(a.key))
    items = dict(key['items'])
    labels, files = load_labels(a.task)
    revs = sorted(labels)
    print('key: %d items; reviewers: %s' % (len(items), ', '.join(
        '%s (%d labelled)' % (r, len(labels[r])) for r in revs)))

    # ---- labelling rate, which decides how this gets described in the report
    if len(files) > 1:
        ts = sorted(t for _, t, _ in files)
        span = ts[-1] - ts[0]
        n_lab = sum(n for _, _, n in files)
        print('score_out spans %.0f min for %d filled items -> %.1f s/item/reviewer-file'
              % (span / 60, n_lab, span / max(1, n_lab) * len(revs)))

    both = sorted(set.intersection(*[set(labels[r]) for r in revs])) if len(revs) > 1 else []
    print('items labelled by all %d reviewers: %d' % (len(revs), len(both)))

    # ---- per target
    by_target = collections.defaultdict(list)
    for iid in sorted(set().union(*[set(labels[r]) for r in revs])):
        if iid in items:
            by_target[items[iid]['target']].append(iid)

    report = {}
    print('\nper target -- would_make_it is the headline; the rest is diagnostic')
    hdr = ('%-13s %6s %6s' % ('target', 'n', 'n_both')
           + ''.join('%11s' % ax[:10] for ax in AXES)
           + '%10s%10s%8s' % ('both_yes', 'either_y', 'kappa'))
    print(hdr)
    for tgt in sorted(by_target, key=lambda t: -len(by_target[t])):
        ids = by_target[tgt]
        ids_both = [i for i in ids if all(i in labels[r] for r in revs)]
        row = {'uniprot': tgt, 'name': UNIPROT.get(tgt, tgt),
               'n_items': len(ids), 'n_both': len(ids_both), 'axes': {}}
        line = '%-13s %6d %6d' % (UNIPROT.get(tgt, tgt), len(ids), len(ids_both))
        for ax in AXES:
            vals = [labels[r][i][ax] for r in revs for i in ids if i in labels[r]]
            row['axes'][ax] = rate(vals)
            line += '%11.3f' % row['axes'][ax]
        wm = 'would_make_it'
        ba = [bool(labels[revs[0]][i][wm]) for i in ids_both]
        bb = [bool(labels[revs[-1]][i][wm]) for i in ids_both]
        row['both_yes'] = rate([x and y for x, y in zip(ba, bb)])
        row['either_yes'] = rate([x or y for x, y in zip(ba, bb)])
        row['kappa_would_make_it'] = kappa(ba, bb)
        line += '%10.3f%10.3f%8.2f' % (row['both_yes'], row['either_yes'],
                                       row['kappa_would_make_it'])
        print(line)
        report[UNIPROT.get(tgt, tgt)] = row

    # ---- per-axis agreement across the whole round
    print('\ninter-reviewer agreement (all targets pooled, n=%d)' % len(both))
    agree = {}
    for ax in AXES:
        ba = [bool(labels[revs[0]][i][ax]) for i in both]
        bb = [bool(labels[revs[-1]][i][ax]) for i in both]
        po = sum(1 for x, y in zip(ba, bb) if x == y) / len(both) if both else float('nan')
        agree[ax] = {'raw_agreement': po, 'kappa': kappa(ba, bb),
                     'rate_%s' % revs[0]: rate(ba), 'rate_%s' % revs[-1]: rate(bb)}
        print('  %-22s agree %.3f  kappa %+.2f   (%s %.3f vs %s %.3f)'
              % (ax, po, agree[ax]['kappa'], revs[0], rate(ba), revs[-1], rate(bb)))

    # ---- decode, with its n printed because the greedy cell is small by construction
    print('\nby decode (quota forced greedy inclusion -- read the n, not just the rate)')
    dec = {}
    for d in ('greedy', 'sampled'):
        ids = [i for i in items if items[i]['decode'] == d
               and any(i in labels[r] for r in revs)]
        vals = [labels[r][i]['would_make_it'] for r in revs for i in ids if i in labels[r]]
        dec[d] = {'n_items': len(ids), 'n_labels': len(vals), 'would_make_it': rate(vals)}
        print('  %-8s n=%4d labels=%4d  would_make_it %.3f' % (d, len(ids), len(vals), rate(vals)))

    # ---- the pre-registered negative: do our sentence rules predict approval?
    flag_ids = [i for i in items if items[i].get('sentence_flags') is not None
                and any(i in labels[r] for r in revs)]
    flags = {}
    if flag_ids:
        clean = [i for i in flag_ids if not items[i]['sentence_flags']]
        dirty = [i for i in flag_ids if items[i]['sentence_flags']]
        for nm, grp in (('clean_sentence', clean), ('flagged_sentence', dirty)):
            vals = [labels[r][i]['would_make_it'] for r in revs for i in grp if i in labels[r]]
            sound = [labels[r][i]['explanation_is_sound'] for r in revs for i in grp
                     if i in labels[r]]
            flags[nm] = {'n_items': len(grp), 'would_make_it': rate(vals),
                         'explanation_is_sound': rate(sound)}
        print('\nsentence_flags vs labeller verdict (only the %d items that carry flags)'
              % len(flag_ids))
        for nm in ('clean_sentence', 'flagged_sentence'):
            print('  %-18s n=%3d  would_make_it %.3f  explanation_is_sound %.3f'
                  % (nm, flags[nm]['n_items'], flags[nm]['would_make_it'],
                     flags[nm]['explanation_is_sound']))
        d_wm = flags['clean_sentence']['would_make_it'] - flags['flagged_sentence']['would_make_it']
        print('  -> would_make_it gap clean-minus-flagged: %+.3f' % d_wm)

    # ---- warhead presence (the covalent_adduct_extraction_bug cohort split)
    print('\nby input warhead presence (most BTK/programme inputs carry no free electrophile)')
    wh = {}
    for nm, want in (('has_warhead', True), ('no_warhead', False)):
        ids = [i for i in items if bool(items[i].get('input_warheads')) is want
               and any(i in labels[r] for r in revs)]
        vals = [labels[r][i]['would_make_it'] for r in revs for i in ids if i in labels[r]]
        snd = [labels[r][i]['explanation_is_sound'] for r in revs for i in ids if i in labels[r]]
        wh[nm] = {'n_items': len(ids), 'would_make_it': rate(vals),
                  'explanation_is_sound': rate(snd)}
        print('  %-12s n=%4d  would_make_it %.3f  explanation_is_sound %.3f'
              % (nm, len(ids), rate(vals), rate(snd)))

    payload = {'n_key_items': len(items), 'reviewers': revs,
               'n_labelled': {r: len(labels[r]) for r in revs}, 'n_both': len(both),
               'per_target': report, 'agreement': agree, 'by_decode': dec,
               'sentence_flags': flags, 'by_warhead': wh}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(payload, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % os.path.relpath(a.out, ROOT))

    if a.md:
        L = ['# Cohort judgement round -- labeller results', '',
             '%d candidates across %d targets, %d blind labellers, four yes/no axes.'
             % (len(items), len(report), len(revs)), '',
             '| target | n | both-labelled | interesting | sound | intent clear '
             '| would make (any label) | both yes | either yes | kappa |',
             '|---|---|---|---|---|---|---|---|---|---|']
        for nm, row in sorted(report.items(), key=lambda kv: -kv[1]['n_items']):
            L.append('| %s | %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %+.2f |'
                     % (nm, row['n_items'], row['n_both'],
                        row['axes']['interesting_analogue'], row['axes']['explanation_is_sound'],
                        row['axes']['intent_is_clear'], row['axes']['would_make_it'],
                        row['both_yes'], row['either_yes'], row['kappa_would_make_it']))
        open(a.md, 'w').write('\n'.join(L) + '\n')
        print('wrote %s' % a.md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
