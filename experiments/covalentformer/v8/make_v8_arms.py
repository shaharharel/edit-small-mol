"""Cut the built v8 corpus into the arms we actually want to train, and size each one.

    python experiments/covalentformer/v8/make_v8_arms.py

INPUT is data/v8_corpus_all/sft_pocket_9k.jsonl -- the joint (reason + SMILES) corpus that
build_pocketpair_literature.py produced from the v8 triplets, with the same prompt and the same
pinned validation papers as the v6 arms.

THE ARMS.
  v8all        every row. The v6cap3-equivalent JOINT network, uncapped.
  v8cap3       degeneracy cap 3: at most three different answers to one identical question.
               This is what `cap3` means in v6cap3 -- it is NOT a length or token cap.
  v8cap1       cap 1. The extreme: one answer per question, which removes the loss floor entirely.
  v8mech       probe_only rows dropped, i.e. only rationales that state a mechanism.
  v8mechcap3   both.
Each arm is then split into R (prompt -> sentence) and M (prompt + sentence -> SMILES) by
build_rm_corpora.py, so every arm ships as three corpora: joint, R, M.

WHY THE CAP MATTERS FOR EPOCH COUNT. Rows sharing a prompt AND a reason put an irreducible floor
under the loss -- the model is asked one question and shown several different right answers, so
cross-entropy cannot go below the entropy of that answer set. Training then stops on a plateau that
is a property of the CORPUS, not of learning, which is how the v6 runs died at 0.6-1.2 epochs. The
per-arm `answers_per_question` and `pct_rows_in_degenerate_group` printed here are the direct
predictors of that floor.

STEPS PER EPOCH assume the trainer's effective batch of 8 (per-device 1 x grad-accum 8), so the
eval cadence can be set in EPOCHS rather than in steps: eval_steps ~= steps_per_epoch / 4 and
patience 6 gives ~1.5 epochs of grace instead of the 0.31 that stopped every v6 run early.
"""
import argparse
import collections
import json
import os
import statistics
import subprocess
import sys

# The R/M contract, re-stated here rather than imported. build_rm_corpora.py refuses this corpus:
# its R_DROP is the 21k/g3g4 instruction, and the literature builder writes a different one, so
# calling it raises "the shared prompt has changed" -- correctly, it is guarding a prompt it does
# not own. M is byte-identical to the joint row (prompt + sentence + '\nSMILES:' -> ' <smiles>'),
# which is what keeps M's score readable against the forced-prefix oracle; R is the joint prompt
# with the SMILES clause swapped for one that matches a prose-only target, because an instruction
# that contradicts its own completion teaches the model to ignore instructions.
JOINT_CLAUSE = ('propose one analogue and give the design reason for it. Answer with the reason, '
                'then a line beginning "SMILES: " and nothing else.')
R_CLAUSE = ('give the design reason for the analogue that should be made next. Answer with the '
            'reason alone; do not write a SMILES.')
MARK = '\nSMILES: '


def split_rm(rows):
    """-> (r_rows, r_swap_rows, m_rows, n_unsplittable), row-aligned.

    TWO R CORPORA, because the v6 R arms were built with the joint instruction LEFT IN -- their
    prompt still says "propose one analogue ... then a line beginning SMILES:" while the completion
    is prose only. That is the instruction/target conflict build_rm_corpora.py refuses to ship, but
    it is what v6R was trained on, so an R arm that changes it is no longer byte-comparable with the
    number every R result is quoted against. `R` therefore keeps the v6 prompt and `Rswap` fixes the
    clause; running both is the only way to tell the contract apart from the corpus.
    """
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EFFECTIVE_BATCH = 8


def cap_rows(rows, k):
    """Keep at most k rows per (prompt, sentence). Deterministic: sorted by task_id, as v6 did."""
    seen, out = collections.Counter(), []
    for r in sorted(rows, key=lambda x: (x.get('task_id') or '', x.get('analogue_smiles') or '')):
        key = (r['prompt'], r['sentence'])
        if seen[key] >= k:
            continue
        seen[key] += 1
        out.append(r)
    return out


def describe(name, rows):
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'val']
    per_q = collections.Counter((r['prompt'], r['sentence']) for r in rows)
    per_prompt = collections.Counter(r['prompt'] for r in rows)
    degen = sum(v for v in per_q.values() if v > 1)
    chars = [len(r['prompt']) + len(r['completion']) for r in rows]
    steps = max(1, len(tr) // EFFECTIVE_BATCH)
    return collections.OrderedDict([
        ('rows', len(rows)),
        ('train', len(tr)),
        ('val', len(va)),
        ('papers', len({r['doc_id'] for r in rows})),
        ('val papers', len({r['doc_id'] for r in va})),
        ('targets', len({r['target_chembl_id'] for r in rows})),
        ('distinct questions (prompt)', len(per_prompt)),
        ('rows per prompt (median/max)', '%g/%d' % (statistics.median(per_prompt.values()),
                                                   max(per_prompt.values()))),
        ('answers per question (max)', max(per_q.values())),
        ('pct rows in degenerate group', round(100.0 * degen / max(1, len(rows)), 1)),
        ('mechanism-bearing rows', sum(r.get('intent_class') == 'design_reason' for r in rows)),
        ('median tokens (chars/3.6)', int(statistics.median(chars) / 3.6)),
        ('p95 tokens', int(sorted(chars)[int(0.95 * (len(chars) - 1))] / 3.6)),
        ('steps / epoch @ batch 8', steps),
        ('eval_steps for 4 evals/epoch', max(50, round(steps / 4 / 50) * 50)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/v8_corpus_all/sft_pocket_9k.jsonl')
    ap.add_argument('--out-root', default='data/v8_arms')
    ap.add_argument('--rm', action='store_true', default=True,
                    help='also split each arm into R and M with build_rm_corpora.py')
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(ROOT, a.src))]
    mech = [r for r in rows if r.get('intent_class') == 'design_reason']
    arms = collections.OrderedDict([
        ('v8all', rows),
        ('v8cap3', cap_rows(rows, 3)),
        ('v8cap1', cap_rows(rows, 1)),
        ('v8mech', mech),
        ('v8mechcap3', cap_rows(mech, 3)),
    ])

    stats = collections.OrderedDict()
    for name, rs in arms.items():
        d = os.path.join(ROOT, a.out_root, 'sft_out_%s' % name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'sft_pocket.jsonl'), 'w') as fh:
            for r in rs:
                fh.write(json.dumps(r) + '\n')
        stats[name] = describe(name, rs)
        if a.rm:
            r_rows, r_swap, m_rows, bad = split_rm(rs)
            for stage, rows_ in (('R', r_rows), ('Rswap', r_swap), ('M', m_rows)):
                dd = os.path.join(ROOT, a.out_root, 'sft_out_%s_%s' % (name, stage))
                os.makedirs(dd, exist_ok=True)
                with open(os.path.join(dd, 'sft_pocket.jsonl'), 'w') as fh:
                    for x in rows_:
                        fh.write(json.dumps(x) + '\n')
            stats[name]['R/M rows written'] = len(r_rows)
            stats[name]['R/M unsplittable'] = bad
            # R's real degeneracy axis: how many DISTINCT INPUTS share one rationale. The joint
            # cap counts analogues per (prompt, rationale); for R the damaging axis is the other
            # one -- a sentence correct for 50 inputs is cheapest to fit by ignoring the input.
            per_reason = collections.defaultdict(set)
            for x in r_rows:
                per_reason[x['completion']].add(x['input_smiles'])
            sizes = [len(v) for v in per_reason.values()]
            stats[name]['R inputs/rationale (max)'] = max(sizes) if sizes else 0
            stats[name]['R pct rows on a shared rationale'] = round(
                100.0 * sum(1 for x in r_rows if len(per_reason[x['completion']]) > 1)
                / max(1, len(r_rows)), 1)

    keys = list(stats['v8all'])
    w = max(len(k) for k in keys) + 1
    print('%-*s %s' % (w, 'metric', ' '.join('%12s' % n for n in stats)))
    for k in keys:
        print('%-*s %s' % (w, k, ' '.join('%12s' % stats[n].get(k, '') for n in stats)))
    out = os.path.join(ROOT, a.out_root, 'ARMS.json')
    json.dump(stats, open(out, 'w'), indent=1)
    print('\nwrote %s and %d arm dirs under %s' % (out, 4 * len(arms), a.out_root))


if __name__ == '__main__':
    main()
