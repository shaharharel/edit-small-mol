#!/usr/bin/env python3
"""Export built SFT corpora to CSV, one file per dataset, for reading outside the pipeline.

    python export_corpora_csv.py --out-dir ~/Downloads

Writes:
    sarlitA.csv                  tranche A of sft_out_sarlitAB
    sarlitB.csv                  tranche B of sft_out_sarlitAB
    intent_internal_external.csv sft_out_intent + sft_out_intent_external, NO g3/g4

WHICH SARLIT BUILD, AND WHY IT MATTERS. Three directories hold sarlit rows and they are not the
same data:

    sft_out_sarlitA        1,027 pairs, no `tranche` field at all (predates it), 492 train
    sft_out_sarlitA_patched same 1,027 pairs, 566 train -- re-resolved, recovered 74
    sft_out_sarlitAB       2,343 pairs: tranche A 1,027 (566 train), tranche B 1,316 (90 train)
    sft_out_sarlitAB_all   3,127 pairs: tranche A 1,378 (774 train), tranche B 1,749 (125 train)

This exports from `sft_out_sarlitAB`, because that is the build that was actually TRAINED: the 656
sarlit train rows in `sft_out_sarlitAB_g3g4` are exactly its 566 A + 90 B. `sft_out_sarlitAB_all` is
a later, larger build nothing has been trained on yet -- pass `--sarlit-from sft_out_sarlitAB_all`
for it, and say which one any number came from.

A/B COMES FROM `tranche`, NOT FROM THE DIRECTORY NAME. `label_generation` reads `sarlitA` on every
sarlit row including the B ones, so grouping by it silently reports B as A. The 262 validation rows
are copied verbatim from `sft_out_g2` and carry neither tranche nor a sarlit label_generation, so
they are NOT part of either tranche and are excluded from both files; they are the shared benchmark,
not sarlit data.

EVERY ROW IS EXPORTED, NOT JUST `split == train`. A pair dropped by the leakage guards still took a
labeller's time and is the evidence for why it was dropped, so `split` (train / val / excluded) and
`reject_reason` are columns. Filter on `split` to get what a run trained on.

THE OVERLAP IN THE THIRD FILE IS AUGMENTATION, NOT DUPLICATION. The internal and external rounds
labelled many of the SAME pairs, so a pair id can appear twice with two independently written
sentences -- the same thing `sft_out_g3g4` does with g3 and g4 over one pool. The count is printed
and `pair_source` tells the two apart; de-duplicate on `pair` only if you actually want one sentence
per pair, and know that doing so discards real labelling work.

`prompt` AND `completion` ARE OMITTED. They are the rendered model input (a per-atom contact table,
~1.5 KB a row) and its target, which make the CSV unreadable in a spreadsheet and are reproducible
from `pdb` + `input_smiles` via evidence_v4. Everything a human would read the dataset FOR -- the
molecules, the sentence, the target, the verdict, the provenance -- is here. `n_atom_rows` records
how big that omitted table was.
"""
import argparse
import collections
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Ordered so a reader meets the chemistry first and the bookkeeping last. A column missing from a
# given corpus is written empty rather than dropped, so the three files stay diffable.
COLUMNS = [
    'pair', 'target', 'pdb', 'input_smiles', 'analogue_smiles', 'reference_sentence',
    'split', 'tranche', 'label_generation', 'pair_source', 'verdict', 'reject_reason',
    'reference_residues', 'table_residues', 'n_atom_rows',
    'intent_kind', 'intent_source', 'intent_target',
    'n_labellers', 'reason_type', 'pmid', 'code_route', 'pool', 'pool_id', 'source_key',
    'batch', 'provenance', 'target_corrected', 'arm',
]

JOINED = ('reference_residues', 'table_residues')   # lists -> space-separated, not JSON


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def flat(r):
    out = {}
    for c in COLUMNS:
        v = r.get(c)
        if c in JOINED and isinstance(v, list):
            v = ' '.join(str(x) for x in v)
        elif isinstance(v, (list, dict)):
            v = json.dumps(v, separators=(',', ':'))
        out[c] = '' if v is None else v
    return out


def write(rows, path, label):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(flat(r))
    sp = collections.Counter(r.get('split') for r in rows)
    print('  %-30s %5d rows  %-46s -> %s'
          % (label, len(rows), dict(sp), os.path.basename(path)))
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.expanduser('~/Downloads'))
    ap.add_argument('--sarlit-from', default='sft_out_sarlitAB')
    ap.add_argument('--file', default='sft_pocket.jsonl',
                    help='sft_pocket.jsonl (with the contact table) or sft_blind.jsonl')
    a = ap.parse_args()

    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)

    sar = read(os.path.join(HERE, a.sarlit_from, a.file))
    # The borrowed g2 benchmark block is not sarlit data -- it carries no tranche and a g2
    # label_generation. Selecting on `tranche` rather than on "not val" keeps that explicit.
    A = [r for r in sar if r.get('tranche') == 'A']
    B = [r for r in sar if r.get('tranche') == 'B']
    notranche = [r for r in sar if r.get('tranche') not in ('A', 'B')]
    assert A and B, ('no tranche field in %s -- it predates the A/B split; use sft_out_sarlitAB'
                     % a.sarlit_from)

    internal = read(os.path.join(HERE, 'sft_out_intent', a.file))
    external = read(os.path.join(HERE, 'sft_out_intent_external', a.file))
    # Both corpora carry the SAME 262 g2 validation rows. Keeping both copies would double the
    # benchmark and make any val metric computed off this file wrong, so the second is dropped --
    # identified by pair id within the val split, not by position.
    ival = {r['pair'] for r in internal if r.get('split') == 'val'}
    ext_dedup = [r for r in external
                 if not (r.get('split') == 'val' and r['pair'] in ival)]
    dropped_val = len(external) - len(ext_dedup)
    combined = internal + ext_dedup

    print('sarlit source: %s/%s  (%d rows; %d carry no tranche and are the borrowed g2 benchmark)'
          % (a.sarlit_from, a.file, len(sar), len(notranche)))
    write(A, os.path.join(out, 'sarlitA.csv'), 'sarlitA (tranche A)')
    write(B, os.path.join(out, 'sarlitB.csv'), 'sarlitB (tranche B)')
    write(combined, os.path.join(out, 'intent_internal_external.csv'),
          'internal + external (no g3/g4)')

    src = collections.Counter(r.get('pair_source') or 'g2 benchmark val' for r in combined)
    print('\nintent_internal_external.csv composition: %s' % dict(src))
    print('  duplicate g2 val rows removed from the external half: %d' % dropped_val)
    gens = collections.Counter(r.get('label_generation') for r in combined)
    assert not any(g in ('g3_v2_input_anchored_envelope',
                         'g4_v2_input_anchored_envelope_pass2') for g in gens), \
        'g3/g4 rows leaked into the internal+external file: %s' % dict(gens)
    print('  label_generation present: %s' % dict(gens))
    print('  (no g3/g4 rows -- asserted, not assumed)')

    # OVERLAP IS COUNTED ON `source_key`, NOT ON `pair`. The two rounds issued their own serials
    # for the same chemistry, so `pair` overlaps on 0 of 4,700 rows and reports the two corpora as
    # disjoint; `source_key` is a property of the pair rather than of a pool and shows 1,734 of the
    # internal round's 1,761 train pairs were labelled externally too. dataset_provenance.py says
    # exactly this ("source_key IS THE JOIN, NOT THE SERIAL") after a re-cut once mis-joined 3,135
    # pairs to other pairs' answer keys.
    tr = [r for r in combined if r.get('split') == 'train']
    keyed = collections.Counter(r['source_key'] for r in tr if r.get('source_key'))
    nokey = sum(1 for r in tr if not r.get('source_key'))
    both = [k for k, n in keyed.items() if n > 1]
    print('  train rows %d over %d distinct source_key pairs; %d pairs carry TWO independently '
          'written\n  sentences (augmentation, not duplication)%s'
          % (len(tr), len(keyed), len(both),
             '' if not nokey else '; %d train rows have no source_key' % nokey))
    print('  so the %d train rows cover %d distinct chemistries, not %d -- row count overstates '
          'coverage\n  by %.2fx.' % (len(tr), len(keyed), len(tr), len(tr) / max(1, len(keyed))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
