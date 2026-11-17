#!/usr/bin/env python3
"""Concatenate the training halves of several arms onto the one frozen 262-pair validation set.

WHY THIS IS A SCRIPT AND NOT A SHELL `cat`. Every arm's JSONL carries its own copy of the same 262
validation rows, because each builder copies them verbatim out of `sft_out_g2` so that every number
in section 3 is scored on identical prompts. Concatenating the files would therefore train against
nothing new while validating four times over, and `load_rows_jsonl`'s assertions would not catch it
-- duplicate val rows are individually well-formed. Validation is taken from the FIRST arm only and
every later arm contributes its train and excluded rows alone.

LABEL GENRES ARE NOT HARMONISED, DELIBERATELY. g3/g4 labels name a pocket residue in 99% of
sentences; sarlitA labels name one in 10%, because authors write prose and the crystallographic
labelling pass was told to name the contact. Mixing them hands the model two answer styles for one
prompt format. That is the point of the arm -- whether author rationale adds anything on top of the
crystallographic corpus -- so the styles are left as written and `label_generation` stays on every
row, which is what makes the mixture measurable after the fact rather than merely trainable.

A row is dropped only if its chemistry AND its sentence were both already contributed -- keyed on
(target, input SMILES, analogue SMILES, completion) rather than on `pair`, whose accession-and-label
spelling differs between the two provenances for what may be the same chemistry. Keying on the
chemistry alone looked tidier and cut 2,371 rows out of g3+g4, because g3 and g4 are two labelling
passes over one pair pool: the same pair carrying two independently written sentences is the
augmentation that arm was built to provide, not a duplicate, and `sft_out_g3g4`'s published 7,692
rows include it by design.

    python combine_arms.py --arms sft_out_sarlitAB sft_out_g3g4 --out-dir sft_out_sarlitAB_g3g4
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True,
                    help='arm directories; validation comes from the first')
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    for arm in ('pocket', 'blind'):
        name = 'sft_%s.jsonl' % arm
        out, seen, st = [], set(), collections.Counter()
        for i, d in enumerate(a.arms):
            path = os.path.join(HERE, d, name)
            if not os.path.exists(path):
                print('%-24s %s absent, skipped' % (d, name))
                continue
            rows = [json.loads(l) for l in open(path)]
            for r in rows:
                if r['split'] == 'val':
                    if i:                      # only the first arm's validation set is kept
                        st['val_dropped_dup'] += 1
                        continue
                elif r['split'] == 'train':
                    key = (r['target'], r['input_smiles'], r['analogue_smiles'], r['completion'])
                    if key in seen:
                        st['train_dropped_dup'] += 1
                        continue
                    seen.add(key)
                r.setdefault('source_arm', d)
                out.append(r)
                st['%s_%s' % (d, r['split'])] += 1

        with open(os.path.join(a.out_dir, name), 'w') as fh:
            for r in out:
                fh.write(json.dumps(r) + '\n')
        n = collections.Counter(r['split'] for r in out)
        print('\n%s  train %d  val %d  excluded %d' % (name, n['train'], n['val'], n['excluded']))
        for k, v in sorted(st.items()):
            print('    %-40s %d' % (k, v))
        gen = collections.Counter(r['label_generation'] for r in out if r['split'] == 'train')
        print('    train by label_generation: %s' % dict(gen))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
