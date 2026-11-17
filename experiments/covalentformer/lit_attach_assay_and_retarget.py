#!/usr/bin/env python
"""Give each filtered literature triplet a same-assay potency delta, then retarget it.

The two stages after `filter_triplets.py`, which until now lived as one-off scripts pinned to one
set of filenames. The second extraction round made that untenable: the same arithmetic has to be
run on a new return and produce numbers comparable with the first, so it is one parameterised
script and the counts it prints are the ones quoted.

STAGE 1 -- THE SAME ASSAY, NOT MERELY THE SAME NUMBER. A pair's potency delta is only as good as
the comparison behind it. Two molecules measured in different labs differ by assay as much as by
chemistry, and this project has measured that noise at 1.39x. So a triplet is kept only when BOTH
molecules have a pchembl value under the SAME assay_id AND the same standard_type. Same paper and
same type but a different assay is reported separately and dropped -- it is the weaker comparison
the 21k corpus deliberately does not contain, and mixing the two would make a head-to-head between
the corpora meaningless.

STAGE 2 -- THE TARGET COMES FROM THE ASSAY, NOT FROM THE PAPER. An earlier pass took each paper's
modal target, which for a paper whose main readout is a whole-animal or ADMET assay is an ORGANISM
or a bucket rather than a protein: 61.9% of triplets carried the wrong target, so their TARGET line
and their contact table described a different protein entirely. Every pair already carries the
assay its potency came from, and an assay names its own target, so the correct answer is one join
away. `target_type` comes along with it, and that field is what later decides whether a pocket can
be built at all.

    python experiments/covalentformer/lit_attach_assay_and_retarget.py \
        --triplets <filter_triplets output>.csv --out data/lit_triplets/lit_triplets_round2.jsonl
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--triplets', required=True, help='CSV or JSONL from filter_triplets.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--episodes', default='',
                    help="the submissions directory. The resolver emits pair GEOMETRY but not the "
                         "episode TEXT, and the text is the training target, so it is joined back "
                         "here on intent_id -- '<submission stem>#<episode index>'. Without this "
                         "the output has no `reason` and cannot build a corpus.")
    ap.add_argument('--input-col', dest='input_col', default='mol_a')
    ap.add_argument('--analogue-col', dest='analogue_col', default='mol_b')
    a = ap.parse_args()

    if a.triplets.endswith('.jsonl'):
        rows = [json.loads(l) for l in open(a.triplets)]
    else:
        rows = list(csv.DictReader(open(a.triplets)))
    ep = {}
    if a.episodes:
        import glob
        for f in glob.glob(os.path.join(os.path.expanduser(a.episodes), '*.json')):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            stem = os.path.basename(f)[:-5]
            for i, e in enumerate(d.get('episodes') or []):
                ep['%s#%d' % (stem, i)] = e
        print('episodes indexed for the text join: %d' % len(ep))

    for r in rows:
        r.setdefault('input_smiles', r.get(a.input_col))
        r.setdefault('analogue_smiles', r.get(a.analogue_col))
        e = ep.get(r.get('intent_id'))
        if e:
            r['reason'] = ' '.join((e.get('design_rationale') or '').split())
            r['reason_verbatim'] = ' '.join((e.get('reason_verbatim') or '').split())
            r['evidence_quote'] = ' '.join((e.get('evidence_quote') or '').split())
            r['intent_class'] = e.get('intent_class')
            r['outcome'] = e.get('outcome')
            r['endpoint'] = e.get('endpoint')
            r['residues_verbatim'] = e.get('residues_verbatim')
    rows = [r for r in rows if r.get('input_smiles') and r.get('analogue_smiles')]
    if a.episodes:
        before = len(rows)
        rows = [r for r in rows if (r.get('reason') or '').strip()]
        print('dropped for no joined rationale: %d' % (before - len(rows)))
    print('triplets in: %d' % len(rows))

    con = sqlite3.connect(os.path.join(ROOT, a.chembl_db))

    smis = sorted({r['input_smiles'] for r in rows} | {r['analogue_smiles'] for r in rows})
    mr = {}
    for i in range(0, len(smis), 900):
        c = smis[i:i + 900]
        for s, m in con.execute('SELECT canonical_smiles, molregno FROM compound_structures '
                                'WHERE canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            mr[s] = m
    print('molecules resolvable to a molregno: %d of %d' % (len(mr), len(smis)))

    acts = collections.defaultdict(list)
    mols = sorted(set(mr.values()))
    for i in range(0, len(mols), 900):
        c = mols[i:i + 900]
        for m, aid, st, pv, d in con.execute(
                'SELECT act.molregno, act.assay_id, act.standard_type, act.pchembl_value, a.doc_id '
                'FROM activities act JOIN assays a USING (assay_id) '
                'WHERE act.molregno IN (%s) AND act.pchembl_value IS NOT NULL'
                % ','.join('?' * len(c)), c):
            acts[m].append((aid, st, float(pv), d))
    print('molecules with at least one pchembl activity: %d' % len(acts))

    t, withassay = collections.Counter(), []
    for r in rows:
        ma, mb = mr.get(r['input_smiles']), mr.get(r['analogue_smiles'])
        if ma is None or mb is None:
            t['no molregno for one side'] += 1
            continue
        A, B = acts.get(ma, []), acts.get(mb, [])
        if not A or not B:
            t['no activity for one side'] += 1
            continue
        shared = {}
        for aid, st, pv, d in A:
            for aid2, st2, pv2, d2 in B:
                if aid == aid2 and st == st2:
                    shared.setdefault((aid, st), (pv, pv2, d))
        if not shared:
            sd = {(st, d) for _, st, _, d in A} & {(st, d) for _, st, _, d in B}
            t['same paper + type, different assay' if sd
              else 'activities share no assay or paper'] += 1
            continue
        (aid, st), (pa, pb, d) = sorted(shared.items())[0]
        t['SAME ASSAY'] += 1
        rr = dict(r)
        rr.update(assay_id=aid, std_type=st, p_input=round(pa, 2), p_analogue=round(pb, 2),
                  delta_p=round(pb - pa, 2), assay_doc_id=d,
                  assay_is_episode_doc=(str(d) == str(r.get('doc_id'))))
        withassay.append(rr)

    n = max(1, len(rows))
    print('\nstage 1, the same-assay gate:')
    for k, v in t.most_common():
        print('  %-42s %6d  %5.1f%%' % (k, v, 100.0 * v / n))
    print('WITHIN-ASSAY TRIPLETS: %d' % len(withassay))
    if withassay:
        up = sum(1 for r in withassay if r['delta_p'] > 0)
        same_doc = sum(1 for r in withassay if r['assay_is_episode_doc'])
        print('  assay in the SAME paper as the episode: %d (%.1f%%)'
              % (same_doc, 100.0 * same_doc / len(withassay)))
        print('  analogue MORE potent (delta_p > 0)    : %d (%.1f%%)'
              % (up, 100.0 * up / len(withassay)))

    aids = sorted({r['assay_id'] for r in withassay if r.get('assay_id')})
    amap = {}
    for i in range(0, len(aids), 900):
        c = aids[i:i + 900]
        for aid, cid, ttype, name in con.execute(
                'SELECT a.assay_id, td.chembl_id, td.target_type, td.pref_name '
                'FROM assays a JOIN target_dictionary td USING (tid) '
                'WHERE a.assay_id IN (%s)' % ','.join('?' * len(c)), c):
            amap[aid] = (cid, ttype, name)
    print('\nstage 2: assays resolved to a target: %d of %d' % (len(amap), len(aids)))

    by_type, out, changed = collections.Counter(), [], 0
    for r in withassay:
        got = amap.get(r.get('assay_id'))
        if not got:
            by_type['assay not resolved'] += 1
            continue
        cid, ttype, name = got
        by_type[ttype] += 1
        changed += (cid != r.get('target_chembl_id'))
        rr = dict(r)
        rr['target_chembl_id_old'] = r.get('target_chembl_id')
        rr.update(target_chembl_id=cid, target_type=ttype, target_name=name)
        out.append(rr)

    m = max(1, len(withassay))
    print('target_type of the ASSAY target:')
    for k, v in by_type.most_common():
        print('  %-28s %6d  %5.1f%%' % (k, v, 100.0 * v / m))
    print('triplets whose target CHANGED: %d (%.1f%%)' % (changed, 100.0 * changed / max(1, len(out))))

    prot = [r for r in out if r['target_type'] == 'SINGLE PROTEIN']
    pot = [r for r in prot if (r.get('delta_p') or 0) > 0]
    print('\nSINGLE PROTEIN triplets: %d over %d targets, %d papers'
          % (len(prot), len({r['target_chembl_id'] for r in prot}),
             len({r['doc_id'] for r in prot})))
    print('  of those, analogue MORE potent: %d' % len(pot))

    path = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    print('\nwrote %s  (%d triplets)' % (path, len(out)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
