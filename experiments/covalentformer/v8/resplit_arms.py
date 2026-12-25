#!/usr/bin/env python3
"""Re-split an already-built joint corpus onto a new held-out paper list, and cut the R/Rswap/M
arms from it -- row-aligned, without rebuilding anything from poses.

WHY RE-SPLIT RATHER THAN REBUILD. `build_pocketpair_literature.py` takes hours and needs the pose
tree; the rows it would produce are identical here, because only the train/val ASSIGNMENT is
changing. The joint corpus on the GPU hosts is additionally the token-FILTERED one, with the 148
over-length rows already removed and the arms already aligned to it, so re-splitting that file
keeps every later arm comparable to the ones trained today. Rebuilding would silently re-admit the
dropped rows.

WHY IT MUST HAPPEN AT ALL. A held-out set cannot be widened after training. The arms trained today
saw 1,884 of 1,917 papers, so the strong benchmark's 170-paper "new" tier is training data to
them. Every arm trained from here must hold the whole benchmark out, or the wide tier is
contaminated and the only honest number is the narrow 33-paper one again.

THE ARM CUT IS COPIED FROM make_v8_arms.py ON PURPOSE. Same JOINT_CLAUSE / R_CLAUSE / MARK, same
byte round-trip assertion on M, so an arm cut here is byte-comparable with the arms trained today.
`build_rm_corpora.py` is not used because its R_DROP patch targets the 21k instruction and refuses
this prompt.

Usage:
  python resplit_arms.py --in /mnt/covfout/v8_corpora/sft_out_v8allf \
      --val-docs eval_docs_strong.txt --out-prefix /mnt/covfout/v8_corpora/sft_out_v8b
"""
import argparse
import collections
import json
import os

JOINT_CLAUSE = ('propose one analogue and give the design reason for it. Answer with the reason, '
                'then a line beginning "SMILES: " and nothing else.')
R_CLAUSE = ('give the design reason for the analogue that should be made next. Answer with the '
            'reason alone; do not write a SMILES.')
MARK = '\nSMILES: '


def split_rm(rows):
    """-> (r, rswap, m, n_unsplittable), row-aligned. Copied from make_v8_arms.split_rm."""
    rr, rsw, mm, bad = [], [], [], 0
    for r in rows:
        c = r['completion']
        if c.count(MARK) != 1 or JOINT_CLAUSE not in r['prompt']:
            bad += 1
            continue
        sent, smi = c.split(MARK, 1)
        sent, smi = sent.rstrip(), smi.strip()
        if not sent or not smi or '\n' in smi:
            bad += 1
            continue
        a = dict(r)
        a['completion'] = sent
        a['stage'] = 'R'
        a2 = dict(a)
        a2['prompt'] = r['prompt'].replace(JOINT_CLAUSE, R_CLAUSE)
        a2['stage'] = 'Rswap'
        b = dict(r)
        b['prompt'] = '%s%s\nSMILES:' % (r['prompt'], sent)
        b['completion'] = ' %s' % smi
        b['stage'] = 'M'
        assert b['prompt'] + b['completion'] == r['prompt'] + r['completion'], r.get('pair')
        rr.append(a)
        rsw.append(a2)
        mm.append(b)
    return rr, rsw, mm, bad


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True, help='joint corpus dir (sft_pocket.jsonl)')
    ap.add_argument('--val-docs', required=True)
    ap.add_argument('--out-prefix', required=True,
                    help='writes <prefix>/, <prefix>_R/, <prefix>_Rswap/, <prefix>_M/')
    ap.add_argument('--arm', default='pocket')
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(a.src, 'sft_%s.jsonl' % a.arm)) if l.strip()]
    vd = {x.strip() for x in open(a.val_docs) if x.strip()}

    moved = collections.Counter()
    for r in rows:
        want = 'val' if r['doc_id'] in vd else 'train'
        if r.get('split') == 'excluded':          # the REJECT rows stay excluded, always
            continue
        if r.get('split') != want:
            moved['%s->%s' % (r.get('split'), want)] += 1
        r['split'] = want

    n = collections.Counter(r['split'] for r in rows)
    tr_docs = {r['doc_id'] for r in rows if r['split'] == 'train'}
    va_docs = {r['doc_id'] for r in rows if r['split'] == 'val'}
    assert not (tr_docs & va_docs), 'a paper is on both sides of the split'
    assert va_docs <= vd, 'val holds a paper that is not in the held-out list'

    rr, rsw, mm, bad = split_rm(rows)
    write(os.path.join(a.out_prefix, 'sft_%s.jsonl' % a.arm), rows)
    write(os.path.join(a.out_prefix + '_R', 'sft_%s.jsonl' % a.arm), rr)
    write(os.path.join(a.out_prefix + '_Rswap', 'sft_%s.jsonl' % a.arm), rsw)
    write(os.path.join(a.out_prefix + '_M', 'sft_%s.jsonl' % a.arm), mm)

    print('source rows %d | %s' % (len(rows), dict(n)))
    print('reassigned: %s' % dict(moved))
    print('train papers %d | val papers %d (held-out list has %d; %d of them are in this corpus)'
          % (len(tr_docs), len(va_docs), len(vd), len(vd & (tr_docs | va_docs))))
    print('arms written row-aligned: joint %d, R %d, Rswap %d, M %d (unsplittable %d)'
          % (len(rows), len(rr), len(rsw), len(mm), bad))
    print('steps per epoch at effective batch 8: %d' % (n['train'] // 8))
    for suff in ('', '_R', '_Rswap', '_M'):
        print('   %s' % (a.out_prefix + suff))


if __name__ == '__main__':
    main()
