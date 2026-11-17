#!/usr/bin/env python3
"""Build a BLIND head-to-head task: the internal intent labels against the external ones.

THE QUESTION. The same 1,885 pairs now carry two independent adjudicated labels -- one from the
in-house round (`labelling_task_g_labeled_intent`, 19 chaired batches) and one from the external
engagement (`covalentformer_labelling_task`, all 32 batches, two labellers plus a chair each). They
were written against the same contract (REVIEWER.md v10, body sha256 ef1dc3588630) and the same
packet pages. So the comparison is not "which corpus is bigger" but "given identical evidence and
identical rules, which reading is better chemistry" -- and that is a question for chemists, not for
a metric.

WHAT MAKES IT BLIND, AND WHY EACH PIECE IS NEEDED
  * The side assignment is per case and seeded, so LABEL 1 is internal on about half the cases. A
    judge who forms a preference for a position cannot convert it into a preference for a round.
  * Every field that could identify the round is removed before a label reaches a page: the chair's
    `why`, its `disagreement` prose, and `notes`. Those carry outright tells -- "labeller A",
    "contract drift", "Contract v10, body SHA256", "independent chair RDKit comparison". The page
    carries only what the label actually asserts: changed group, aim, reasoning, the three intent
    fields and the cited contacts. The builder asserts no tell survives, against a banned list.
  * The id space is neutral (`C0001...`). The external package's own ids are already neutral, and
    the internal `GI` serials are not, so reusing either would mark one side.
  * The KEY -- which side was which, and the stratum each case was drawn from -- is written OUTSIDE
    the handed-out folder. A key inside the folder is a key that gets read.

SAMPLING, AND THE BIAS IT DELIBERATELY INTRODUCES. Of the 1,885 common pairs, 1,734 carry a usable
(non-REJECT) label on both sides. A uniform draw would spend 95% of the judges' effort on the cell
where both chairs said ADOPT, which is exactly where the two labels are most likely to be equally
fine. So the informative cells are oversampled: the cases where one chair adopted and the other
rewrote, and the 70 cases where the two rounds disagree about whether an aim is inferable at all --
`intent_source` disagreement was the single best defect detector in the internal round (8/8, 6/6
and 4/4 across three batches, with the abstaining side right every time).

That oversampling makes the RAW win rate meaningless as a corpus-level number, so `tools/tally.py`
reports it per stratum and reweights by the population share, both of which are recorded in the
manifest. A raw pooled win rate from this task would be a real number describing no real corpus.

Clustering is capped rather than ignored: at most `--per-target-cap` cases per target accession,
because 1,885 pairs do not sit in 1,885 independent series -- shared-molecule clusters cover a
fifth to a third of the pool, and an uncapped draw would let one well-studied target supply dozens
of cases and then be read as dozens of independent judgements.

THE OBJECTIVE AXIS SHIPS ALONGSIDE THE JUDGES. `tools/check_citations.py` re-reads every contact
either label cites against that case's own atom table -- row present, distance matching to 0.01 A.
It needs no judge and no key, so the task carries one measurement that cannot be argued with next
to four that are opinions. In the internal round this check found 3 wrong citations in 14,286.

    python build_label_comparison_task.py --out-dir covalentformer_label_comparison --n 240
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
INTERNAL = os.path.join(HERE, 'labelling_task_g_labeled_intent')
EXTERNAL = os.path.join(HERE, 'covalentformer_labelling_task')
IDMAP = os.path.join(HERE, 'EXTERNAL_PKG_IDMAP.json')

PAIR_ID = re.compile(r'^G[IL]\d{5}$')
BANNER = re.compile(r'^={80,}\s*$')
PAGE_HEAD = re.compile(r'^PAIR\s+(P\d{6})\s+target\s+(\S+)(.*)$')

# Fields a label asserts. Everything else -- `why`, `disagreement`, `notes`, `adopted_from`,
# `_chair_source` -- is process metadata that would identify the round.
SHOWN = ('changed_group', 'intent', 'reasoning', 'intent_source', 'intent_kind',
         'intent_kind_secondary', 'intent_target', 'contacts_cited')

# Strings that would tell a judge which round wrote a label. Checked against every rendered page.
BANNED = ('REVIEWER.md', 'ef1dc3588630', 'labeller A', 'labeller B', 'labellers', 'chair',
          'Contract v10', 'contract drift', 'base_taken', 'adopted_labeller', 'RDKit comparison',
          'GI0', 'GI1', 'GI2', 'GI3', 'P0000', 'batch_00')


def load_labels():
    internal, external = {}, {}
    for f in sorted(glob.glob(os.path.join(INTERNAL, 'label_out', 'batch_*.json'))):
        for k, v in json.load(open(f)).items():
            if PAIR_ID.match(k):
                internal[k] = v
    for f in sorted(glob.glob(os.path.join(EXTERNAL, 'label_out', 'batch_*.json'))):
        for k, v in json.load(open(f)).items():
            if re.match(r'^P\d{6}$', k):
                external[k] = v
    return internal, external


def load_pages():
    """-> {P-id: (header_tail, body_text)} for every page in the external package.

    The body is taken VERBATIM. It is the only artefact in this task that both rounds provably
    read, so re-rendering it from the packet would introduce a third version of the evidence and
    make any disagreement partly an artefact of the renderer.
    """
    pages = {}
    for path in sorted(glob.glob(os.path.join(EXTERNAL, 'batches', 'batch_*.txt'))):
        lines = open(path).read().splitlines()
        marks = []                                  # (index of PAIR line, pid, target, tail)
        for i, ln in enumerate(lines):
            m = PAGE_HEAD.match(ln)
            if m and i and BANNER.match(lines[i - 1]):
                marks.append((i, m.group(1), m.group(2), m.group(3).strip()))
        for j, (i, pid, target, tail) in enumerate(marks):
            start = i + 2                           # skip the PAIR line and the banner under it
            end = marks[j + 1][0] - 1 if j + 1 < len(marks) else len(lines)
            body = '\n'.join(lines[start:end]).strip('\n')
            assert pid not in pages, 'page %s appears twice' % pid
            pages[pid] = (target, tail, body)
    return pages


def render_label(lab):
    """One label as the judge sees it. Field order fixed, so neither side is marked by layout."""
    L = []
    for k in SHOWN:
        v = lab.get(k)
        if k == 'contacts_cited':
            rows = v or []
            if not rows:
                L.append('contacts_cited: (none)')
                continue
            L.append('contacts_cited:')
            for r in rows:
                L.append('    %-6s %-18s %6s A   fate %s'
                         % (r.get('ligand_atom', '?'), r.get('partner', '?'),
                            ('%.2f' % r['distance_A']) if isinstance(r.get('distance_A'),
                                                                     (int, float)) else '?',
                            r.get('fate', '?')))
            continue
        if v in (None, '', []):
            if k == 'intent_kind_secondary':
                continue
            L.append('%s: (empty)' % k)
            continue
        L.append('%s: %s' % (k, v))
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='covalentformer_label_comparison')
    ap.add_argument('--key-out', default='LABEL_COMPARISON_KEY.json')
    ap.add_argument('--n', type=int, default=240)
    ap.add_argument('--per-batch', type=int, default=60)
    ap.add_argument('--per-target-cap', type=int, default=3)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()
    out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(HERE, a.out_dir)
    rng = random.Random(a.seed)

    internal, external = load_labels()
    idmap = json.load(open(IDMAP))['pairs']
    gi2p = {v['src_id']: k for k, v in idmap.items()}
    pages = load_pages()
    print('internal %d · external %d · pages %d' % (len(internal), len(external), len(pages)))

    # ---- the comparable population ---------------------------------------------------------
    pop = []
    for gi, ilab in internal.items():
        pid = gi2p.get(gi)
        if not pid or pid not in external or pid not in pages:
            continue
        elab = external[pid]
        if ilab.get('verdict') == 'REJECT' or elab.get('verdict') == 'REJECT':
            continue
        if not (ilab.get('reasoning') or '').strip() or not (elab.get('reasoning') or '').strip():
            continue
        pop.append({
            'gi': gi, 'pid': pid, 'target': pages[pid][0],
            'provenance': idmap[pid]['provenance'], 'source_key': idmap[pid]['source_key'],
            'verdicts': '%s/%s' % (ilab.get('verdict'), elab.get('verdict')),
            'intent_source_split': ilab.get('intent_source') != elab.get('intent_source'),
        })
    print('comparable population: %d pairs' % len(pop))

    def stratum(r):
        if r['intent_source_split']:
            return 'intent_source_split'
        if r['verdicts'] == 'ADOPT/ADOPT':
            return 'both_adopt_%s' % r['provenance']
        return 'verdict_split'

    for r in pop:
        r['stratum'] = stratum(r)
    shares = collections.Counter(r['stratum'] for r in pop)
    print('population by stratum:')
    for k, n in shares.most_common():
        print('    %-28s %4d  %5.1f%%' % (k, n, 100.0 * n / len(pop)))

    # Quotas: the informative cells are oversampled ON PURPOSE. See the module docstring, and
    # `tools/tally.py`, which reweights by the population shares recorded in the manifest.
    quota = {'intent_source_split': int(0.14 * a.n),
             'verdict_split': int(0.30 * a.n),
             'both_adopt_crystal': int(0.28 * a.n),
             'both_adopt_literature': int(0.28 * a.n)}
    by_stratum = collections.defaultdict(list)
    for r in pop:
        by_stratum[r['stratum']].append(r)

    picked, per_target = [], collections.Counter()
    for st, want in sorted(quota.items()):
        cands = by_stratum.get(st, [])[:]
        rng.shuffle(cands)
        took = 0
        for r in cands:
            if took >= want:
                break
            if per_target[r['target']] >= a.per_target_cap:
                continue
            per_target[r['target']] += 1
            picked.append(r)
            took += 1
        print('    drew %-28s %3d of %3d wanted (%d available)' % (st, took, want, len(cands)))
    # Top up from the largest strata if a cap starved one, so the count is the count asked for.
    if len(picked) < a.n:
        rest = [r for r in pop if r not in picked]
        rng.shuffle(rest)
        for r in rest:
            if len(picked) >= a.n:
                break
            if per_target[r['target']] >= a.per_target_cap:
                continue
            per_target[r['target']] += 1
            picked.append(r)
    rng.shuffle(picked)
    print('drew %d cases over %d targets (cap %d/target)'
          % (len(picked), len(per_target), a.per_target_cap))

    # ---- render ------------------------------------------------------------------------------
    if os.path.exists(out):
        shutil.rmtree(out)
    for d in ('batches', 'tools', 'briefs', 'judge_out'):
        os.makedirs(os.path.join(out, d))

    key = {'_what': 'side assignment and stratum for the blind label comparison. Deliberately '
                    'OUTSIDE the handed-out folder.',
           '_seed': a.seed, 'cases': {}}
    cases = []
    for i, r in enumerate(picked, 1):
        cid = 'C%04d' % i
        ilab, elab = internal[r['gi']], external[r['pid']]
        internal_first = rng.random() < 0.5
        one, two = (ilab, elab) if internal_first else (elab, ilab)
        target, tail, body = pages[r['pid']]
        page = ['=' * 100,
                'CASE %s   target %s   %s' % (cid, target, tail),
                '=' * 100, '', body, '',
                '-' * 100,
                'LABEL 1', '-' * 100, render_label(one), '',
                '-' * 100,
                'LABEL 2', '-' * 100, render_label(two), '']
        text = '\n'.join(page)
        for bad in BANNED:
            assert bad not in text.replace('PAIR P', ''), \
                'case %s leaks %r -- a judge could read the round off the page' % (cid, bad)
        cases.append((cid, text))
        key['cases'][cid] = {
            'label_1': 'internal' if internal_first else 'external',
            'label_2': 'external' if internal_first else 'internal',
            'stratum': r['stratum'], 'provenance': r['provenance'],
            'verdicts_internal_external': r['verdicts'],
            'intent_source_split': r['intent_source_split'],
            'internal_id': r['gi'], 'external_id': r['pid'],
            'source_key': r['source_key'], 'target': r['target'],
        }

    n_batches = (len(cases) + a.per_batch - 1) // a.per_batch
    for b in range(n_batches):
        chunk = cases[b * a.per_batch:(b + 1) * a.per_batch]
        head = ['COMPARISON BATCH %d of %d -- %d cases, two candidate labels each.'
                % (b + 1, n_batches, len(chunk)),
                'Read briefs/JUDGE.md in full before you score anything.',
                'The two labels were written independently against the same contract and the same',
                'page. Which is LABEL 1 varies case by case and carries no meaning.', '']
        path = os.path.join(out, 'batches', 'batch_%04d.txt' % (b + 1))
        open(path, 'w').write('\n'.join(head + [t for _, t in chunk]))
    print('wrote %d batches of <=%d cases' % (n_batches, a.per_batch))

    manifest = {
        'task': 'internal vs external intent labels, blind head-to-head',
        'n_cases': len(cases), 'n_batches': n_batches, 'per_batch': a.per_batch,
        'seed': a.seed, 'per_target_cap': a.per_target_cap,
        'judges': 3, 'cohort': True,
        'axes': ['chemical_correctness', 'intent_clarity', 'intent_usefulness', 'overall'],
        'population': {'common_pairs': len(internal), 'comparable_pairs': len(pop),
                       'stratum_population_share': {k: round(n / len(pop), 4)
                                                    for k, n in shares.items()},
                       'stratum_population_n': dict(shares)},
        'drawn': dict(collections.Counter(key['cases'][c]['stratum'] for c in key['cases'])),
        'n_targets': len(per_target),
        'contract': 'both label sets were written against REVIEWER.md v10, body sha256 '
                    'ef1dc3588630',
        'note': 'The raw pooled win rate from this task describes no real corpus: the informative '
                'strata are oversampled on purpose. Use tools/tally.py, which reports per stratum '
                'and reweights by stratum_population_share.',
    }
    json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
    keypath = a.key_out if os.path.isabs(a.key_out) else os.path.join(HERE, a.key_out)
    json.dump(key, open(keypath, 'w'), indent=1)
    print('wrote %s  (%d cases)' % (keypath, len(key['cases'])))

    # Blindness, measured rather than asserted: the side assignment must be near even overall and
    # must not correlate with the stratum, or a judge could learn "the long one is always LABEL 2".
    sides = collections.Counter(v['label_1'] for v in key['cases'].values())
    print('side balance: %s' % dict(sides))
    assert abs(sides['internal'] - sides['external']) <= 0.12 * len(cases), \
        'side assignment is lopsided: %s' % dict(sides)
    for st in set(v['stratum'] for v in key['cases'].values()):
        s = collections.Counter(v['label_1'] for v in key['cases'].values() if v['stratum'] == st)
        tot = sum(s.values())
        assert tot < 8 or abs(s['internal'] - s['external']) <= 0.5 * tot, \
            'side assignment correlates with stratum %s: %s' % (st, dict(s))
    print('side assignment is balanced overall and within every stratum')
    return out


if __name__ == '__main__':
    main()
