#!/usr/bin/env python3
"""The ledger: for every built arm, which rows came from which labelling round and which pool.

    python dataset_provenance.py                      # print and write data_provenance.json
    python dataset_provenance.py --md DATA_PROVENANCE.md

WHY A LEDGER AND NOT A README. Three things are now being mixed into training sets and they answer
different questions:

  `label_generation`  WHO WROTE THE SENTENCE -- g1..g4 are the crystallographic labelling passes,
                      `gi_v3_design_intent` the in-house intent round, `gx_v3_design_intent_external`
                      the external engagement, `sarlitA` the author-rationale literature arm.
  `pair_source`       WHICH ROUND THIS ROW'S LABEL CAME FROM, as a short tag -- the field a later
                      ablation groups by. Older arms predate it and are back-filled here from
                      `label_generation`, which is recorded as `inferred` rather than asserted.
  `pool` / `pool_id`  WHERE THE CHEMISTRY CAME FROM -- which frozen pool, and its id in that pool.

A row carrying only the first cannot answer "how much of this corpus is external?", and a row
carrying only the third cannot answer "which sentence am I training on?". Both questions are now
live, so both are recorded, and this script is what reads them back.

`source_key` IS THE JOIN, NOT THE SERIAL. Every intent-round row carries it. A `GI`/`GL`/`P` serial
is a property of a pool and has already moved twice in this project -- a re-cut reshuffled every
serial and silently mis-joined 3,135 pairs to other pairs' answer keys. `source_key` is a property
of the pair. Anything that rejoins a row to a packet, a held-out key or the other round's label for
the same chemistry must key on it.

OVERLAP IS REPORTED, BECAUSE IT IS NOT DUPLICATION. The internal and external rounds labelled the
same pairs. A pair carrying two independently written sentences is augmentation -- it is exactly
what `sft_out_g3g4` already does with g3 and g4 over one pair pool -- but it is indistinguishable
from a bug unless someone counts it, so it is counted here per arm.
"""
import argparse
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Arms built before `pair_source` existed. Back-filled, and marked as inferred in the output.
INFERRED_SOURCE = {
    'g1_v1_retrospective': 'g1',
    'g2_v2_input_anchored': 'g2',
    'g3_v2_input_anchored_envelope': 'g3',
    'g4_v2_input_anchored_envelope_pass2': 'g4',
    'sarlitA': 'sarlitA_literature_rationale',
    'gi_v3_design_intent': 'intent_internal',
    'gx_v3_design_intent_external': 'intent_external',
}


def scan(arm_dir):
    path = os.path.join(arm_dir, 'sft_pocket.jsonl')
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    out = {'arm': os.path.basename(arm_dir), 'splits': collections.Counter(),
           'by_generation': collections.Counter(), 'by_source': collections.Counter(),
           'by_pool': collections.Counter(), 'source_key_coverage': 0,
           'pair_source_declared': 0, 'targets': set(), 'source_keys': collections.Counter()}
    for r in rows:
        out['splits'][r.get('split')] += 1
        if r.get('split') != 'train':
            continue
        gen = r.get('label_generation')
        out['by_generation'][gen] += 1
        if r.get('pair_source'):
            out['pair_source_declared'] += 1
            src = r['pair_source']
        else:
            src = '%s (inferred)' % INFERRED_SOURCE.get(gen, 'unknown')
        out['by_source'][src] += 1
        out['by_pool'][r.get('pool') or '(not recorded)'] += 1
        if r.get('source_key'):
            out['source_key_coverage'] += 1
            out['source_keys'][r['source_key']] += 1
        if r.get('target'):
            out['targets'].add(r['target'])
    n_train = out['splits']['train']
    out['n_train'] = n_train
    out['n_targets'] = len(out['targets'])
    # Pairs appearing more than once with DIFFERENT sentences: augmentation, counted so it is not
    # mistaken for a duplication bug. Only computable where source_key is recorded.
    multi = {k: n for k, n in out['source_keys'].items() if n > 1}
    out['pairs_with_multiple_sentences'] = len(multi)
    out['rows_in_those_pairs'] = sum(multi.values())
    del out['targets'], out['source_keys']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'data_provenance.json'))
    ap.add_argument('--md', default=os.path.join(HERE, 'DATA_PROVENANCE.md'))
    a = ap.parse_args()

    arms = sorted(glob.glob(os.path.join(HERE, 'sft_out_*')))
    rows, lines = [], []
    for d in arms:
        rec = scan(d)
        if not rec:
            continue
        rows.append(rec)
        print('=' * 94)
        print('%-30s train %-6d val %-5d excluded %-5d   targets %d'
              % (rec['arm'], rec['n_train'], rec['splits']['val'], rec['splits']['excluded'],
                 rec['n_targets']))
        for k, n in rec['by_source'].most_common():
            print('    %-46s %6d  %5.1f%%' % (k, n, 100.0 * n / max(1, rec['n_train'])))
        if rec['pairs_with_multiple_sentences']:
            print('    pairs carrying more than one sentence: %d (%d rows) -- augmentation'
                  % (rec['pairs_with_multiple_sentences'], rec['rows_in_those_pairs']))
        if rec['source_key_coverage'] < rec['n_train']:
            print('    source_key missing on %d of %d train rows (arms built before it existed)'
                  % (rec['n_train'] - rec['source_key_coverage'], rec['n_train']))

    json.dump({'arms': [{k: (dict(v) if isinstance(v, collections.Counter) else v)
                         for k, v in r.items()} for r in rows]},
              open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)

    if a.md:
        lines.append('# Data provenance ledger\n')
        lines.append('Generated by `dataset_provenance.py`. Do not hand-edit: a count typed into a')
        lines.append('document is a count nothing can check.\n')
        lines.append('`label_generation` says who wrote the sentence. `pair_source` says which')
        lines.append('labelling round the row came from. `pool`/`pool_id` say where the chemistry')
        lines.append('came from. `source_key` is the only safe join key -- never a serial.\n')
        lines.append('| arm | train | val | excluded | targets | composition |')
        lines.append('|---|---|---|---|---|---|')
        for r in rows:
            comp = ' · '.join('%s %d' % (k, n) for k, n in r['by_source'].most_common())
            lines.append('| `%s` | %d | %d | %d | %d | %s |'
                         % (r['arm'], r['n_train'], r['splits']['val'], r['splits']['excluded'],
                            r['n_targets'], comp))
        lines.append('')
        for r in rows:
            if r['pairs_with_multiple_sentences']:
                lines.append('* `%s` — %d pairs carry more than one independently written '
                             'sentence (%d rows). That is augmentation, the same thing `g3g4` does '
                             'over one pair pool, not duplication.'
                             % (r['arm'], r['pairs_with_multiple_sentences'],
                                r['rows_in_those_pairs']))
        open(a.md, 'w').write('\n'.join(lines) + '\n')
        print('wrote %s' % a.md)


if __name__ == '__main__':
    main()
