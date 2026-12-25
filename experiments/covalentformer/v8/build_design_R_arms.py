#!/usr/bin/env python3
"""Build R arms trained ONLY on design rationales: v6, v8, and the mix.

WHY v6 IS THE BIG POOL. Scoring both edit directions, v6's rationales name neither side 42.1% of
the time (5,946 rows) against v8's 8.9% (1,302). The design corpus the campaign wanted is mostly in
v6, not v8 -- v8's contract taught the labellers to state the change.

THE BENCHMARK STAYS CLEAN. v6 was labelled over 1,001 papers, 33 of which are in the 203-paper
benchmark (they are exactly its tier:both slice). Those 33 are dropped from any v6 training split
here, so every arm built by this script can be scored on the WHOLE benchmark rather than on 33
papers. Without that drop a v6-trained arm would be contaminated on 170 of 203 papers.

ONE VALIDATION SET FOR EVERY ARM. Validation is taken from the v8 R corpus unchanged -- the same
2,000 rows every other arm in the campaign evaluates on -- so eval_loss is comparable across arms
even though the training pools differ in size and provenance. Validation is NOT filtered to design
rows: filtering it would make the loss incomparable with the arms already run. Score the design
slice at GENERATION time instead, where the comparison is meaningful.

R FORMAT IS COPIED, NOT REIMPLEMENTED. v6's corpus is joint (reason + "\\nSMILES: " + smiles); the
R cut here uses resplit_arms.split_rm, the same function the v8 R arms were cut with, so a v6 row
and a v8 row are byte-comparable as R rows.
"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser('~/covf_v6'))
from build_design_arm import classify                      # noqa: E402
from rdkit import RDLogger                                  # noqa: E402
RDLogger.DisableLog('rdApp.*')


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v6-joint', required=True, help='v6 JOINT corpus dir (sft_out_v6cap3f)')
    ap.add_argument('--v8-r', required=True, help='v8 R corpus dir (sft_out_v8b_R)')
    ap.add_argument('--bench', required=True, help='eval_bench.json, for the papers to exclude')
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--keep-unseen', action='store_true',
                    help='also keep rows where no edit was detected. Off: those are unchecked.')
    # The SMARTS classifier and the extractor's own intent_class label disagree almost completely:
    # on v8b only 488 of 5,138 labelled design_reason rows (9.5%) are SMARTS not_named, and 62.5%
    # of the SMARTS not_named pool is labelled probe_only. The arms trained earlier used the SMARTS
    # filter alone, so they were NOT the "train on the design_reason rows" experiment at all.
    ap.add_argument('--require-intent', default=None,
                    help="also require intent_class to equal this (e.g. design_reason)")
    # v6's design pool repeats itself hard -- 4,097 rows carry only 1,571 distinct rationales and one
    # appears 48 times -- and that duplication is the fan-out that flattens R's loss curve. --distinct
    # keeps the first row per normalised rationale so the two can be compared directly.
    ap.add_argument('--distinct', action='store_true',
                    help='keep one row per distinct (normalised) rationale')
    ap.add_argument('--arms', default='v6,v8,mix',
                    help='comma list of arms to emit: v6, v8, mix')
    a = ap.parse_args()

    import re as _re

    def _norm(s):
        return _re.sub(r'[^a-z0-9 ]', '', _re.sub(r'\s+', ' ', (s or '').strip().lower()))

    def dedupe(rows):
        seen, out = set(), []
        for r in rows:
            k = _norm(r.get('completion') or r.get('sentence'))
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
        return out

    import resplit_arms as RA

    bench_docs = set(json.load(open(a.bench))['papers'].keys())
    v8 = load(os.path.join(a.v8_r, 'sft_pocket.jsonl'))
    val = [r for r in v8 if r.get('split') != 'train']
    v8_train = [r for r in v8 if r.get('split') == 'train']

    v6_joint = load(os.path.join(a.v6_joint, 'sft_pocket.jsonl'))
    v6_r, _, _, bad = RA.split_rm(v6_joint)
    stat = collections.Counter({'v6_unsplittable': bad})

    def keep(r):
        if a.require_intent and r.get('intent_class') != a.require_intent:
            stat['intent_rejected'] += 1
            return False
        cls, _, _ = classify(r)
        stat['cls_' + cls] += 1
        return cls == 'not_named' or (a.keep_unseen and cls == 'no_edit_seen')

    v6_design = []
    for r in v6_r:
        if r.get('doc_id') in bench_docs:
            stat['v6_dropped_benchmark_paper'] += 1
            continue
        if keep(r):
            q = dict(r); q['split'] = 'train'
            v6_design.append(q)
    v8_design = [r for r in v8_train if keep(r)]

    if a.distinct:
        v6_design, v8_design = dedupe(v6_design), dedupe(v8_design)
    sfx = ('_intent' if a.require_intent else '') + ('_distinct' if a.distinct else '')
    want = {w.strip() for w in a.arms.split(',') if w.strip()}
    arms = {}
    if 'v6' in want:
        arms['R_design_v6' + sfx] = v6_design
    if 'v8' in want:
        arms['R_design_v8' + sfx] = v8_design
    if 'mix' in want:
        arms['R_design_mix' + sfx] = dedupe(v6_design + v8_design) if a.distinct else v6_design + v8_design
    for name, tr in arms.items():
        d = os.path.join(a.out_root, 'sft_out_v8b_%s' % name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'sft_pocket.jsonl'), 'w') as fh:
            for r in tr + val:
                fh.write(json.dumps(r) + '\n')
        print('%-16s train %5d | val %d (shared) -> %s' % (name, len(tr), len(val), d))
    print()
    for k in sorted(stat):
        print('   %-28s %6d' % (k, stat[k]))


if __name__ == '__main__':
    main()
