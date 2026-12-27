#!/usr/bin/env python3
"""Normalized HYPOTHESIS and STRATEGY repetition -- globally, within paper, within prompt.

THE SUSPICION UNDER TEST, and the code confirms its premise before any count is taken:
`trainer.repetition_key` is `(prompt_group_key, plan_id)`. Its own docstring states that
keying on plan alone "would merge two different parents' presentations into one counter",
so the key DELIBERATELY treats one plan under two parents as two distinct presentations.
That is the correct quantity for "how often is this prompt-plan combination presented" and
it is NOT the quantity "how often has the model been shown this hypothesis text". The two
come apart exactly when identical reasoning recurs across different parents or under a
different plan_id, and this script measures how far apart they are.

NORMALIZATION IS STATED WITH EVERY COUNT, because a presence count carries its pattern:
casefold, collapse all whitespace runs to one space, strip leading/trailing space. Nothing
else -- no punctuation stripping, no stemming. A STRICTER normalization would merge MORE
text and report MORE repetition, so these figures are a LOWER BOUND on repetition.

Run:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -I scripts/ops/measure_reasoning_repetition.py
"""
import argparse, collections, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

_WS = re.compile(r'\s+')


def norm(t):
    if t is None:
        return None
    s = _WS.sub(' ', str(t)).strip().casefold()
    return s or None


def dist(counter_values):
    """Repetition distribution from a list of per-key occurrence counts."""
    v = sorted(counter_values)
    n = len(v)
    tot = sum(v)
    return {'distinct_texts': n, 'total_occurrences': tot,
            'mean_occurrences': round(tot / n, 3) if n else None,
            'median': v[n // 2] if n else None,
            'p90': v[int(0.9 * n)] if n else None,
            'max': max(v) if n else None,
            'appearing_once': sum(1 for x in v if x == 1),
            'appearing_once_pct': round(100.0 * sum(1 for x in v if x == 1) / n, 1) if n else None,
            'occurrences_in_texts_seen_3plus': sum(x for x in v if x >= 3),
            'occurrences_in_texts_seen_3plus_pct':
                round(100.0 * sum(x for x in v if x >= 3) / tot, 1) if tot else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', default='data/covf_v93_panels_uncapped/pair_level/'
                                      'matched_core_train_v2_scoped.jsonl')
    ap.add_argument('--task', default='M2')
    ap.add_argument('--seed', type=int, default=20261222)
    ap.add_argument('--out', default='data/covf_v93_runs/REASONING_REPETITION.json')
    a = ap.parse_args(argv)

    from sarsmith_model.cli import load_records
    from sarsmith_model.sampling import prompt_group_key
    from sarsmith_model.trainer import repetition_key, TEMPLATE_VERSION

    recs = load_records(a.panel)
    rows = []
    for r in recs:
        h = norm(r.get_field('hypothesis'))
        s = norm(r.get_field('strategy'))
        rows.append({
            'paper': r.paper_id,
            'parent': r.parent_smiles,
            'plan_id': r.plan_id or '_',
            'prompt': prompt_group_key(r, a.task, 'none', TEMPLATE_VERSION),
            'repkey': repetition_key(r, a.task, 'none', TEMPLATE_VERSION),
            'hypothesis': h, 'strategy': s})

    out = {'panel': a.panel, 'rows': len(rows), 'task': a.task,
           'normalization': 'casefold + collapse whitespace runs + strip; nothing else',
           'normalization_note': ('a STRICTER normalization would merge more text and report '
                                  'MORE repetition, so these are a LOWER BOUND'),
           'missing': {f: sum(1 for x in rows if x[f] is None)
                       for f in ('hypothesis', 'strategy')}}

    for field in ('hypothesis', 'strategy'):
        present = [x for x in rows if x[field] is not None]
        g = collections.Counter(x[field] for x in present)
        out['%s_GLOBAL' % field] = dist(list(g.values()))
        # within paper
        per_paper = collections.Counter((x['paper'], x[field]) for x in present)
        out['%s_WITHIN_PAPER' % field] = dist(list(per_paper.values()))
        # within prompt
        per_prompt = collections.Counter((x['prompt'], x[field]) for x in present)
        out['%s_WITHIN_PROMPT' % field] = dist(list(per_prompt.values()))
        # THE COMPARISON THAT TESTS THE SUSPICION
        texts_across_parents = collections.defaultdict(set)
        texts_across_papers = collections.defaultdict(set)
        texts_across_plans = collections.defaultdict(set)
        for x in present:
            texts_across_parents[x[field]].add(x['parent'])
            texts_across_papers[x[field]].add(x['paper'])
            texts_across_plans[x[field]].add(x['plan_id'])
        multi_parent = {t: len(v) for t, v in texts_across_parents.items() if len(v) > 1}
        multi_paper = {t: len(v) for t, v in texts_across_papers.items() if len(v) > 1}
        multi_plan = {t: len(v) for t, v in texts_across_plans.items() if len(v) > 1}
        occ_multi_parent = sum(g[t] for t in multi_parent)
        out['%s_LEAKS_PAST_THE_DECAY_KEY' % field] = {
            'distinct_texts': len(g),
            'texts_under_MORE_THAN_ONE_parent': len(multi_parent),
            'max_parents_for_one_text': max(multi_parent.values()) if multi_parent else 0,
            'texts_under_MORE_THAN_ONE_paper': len(multi_paper),
            'texts_under_MORE_THAN_ONE_plan_id': len(multi_plan),
            'ROWS_carrying_a_text_that_spans_parents': occ_multi_parent,
            'ROWS_pct': round(100.0 * occ_multi_parent / len(present), 2),
            'why': ('the decay key is (prompt_group, plan_id), so a text recurring under a '
                    'DIFFERENT parent or a DIFFERENT plan_id gets a fresh counter and is '
                    'not corrected as a repeat')}

    # how many presentations the CURRENT key actually corrects, for comparison
    rk = collections.Counter(x['repkey'] for x in rows)
    out['CURRENT_DECAY_KEY_prompt_plan'] = dist(list(rk.values()))

    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)

    def show(title, d):
        print('  %-26s distinct %6d | occurrences %6d | mean %5.2f | median %2s | max %4s | '
              'once %5.1f%% | in texts seen 3+ %5.1f%%'
              % (title, d['distinct_texts'], d['total_occurrences'], d['mean_occurrences'],
                 d['median'], d['max'], d['appearing_once_pct'],
                 d['occurrences_in_texts_seen_3plus_pct']))

    print('NORMALIZED REASONING REPETITION  (%d rows; %s)' % (len(rows), out['normalization']))
    print('  missing: %s' % out['missing'])
    print()
    for field in ('hypothesis', 'strategy'):
        print('%s:' % field.upper())
        show('global', out['%s_GLOBAL' % field])
        show('within paper', out['%s_WITHIN_PAPER' % field])
        show('within prompt', out['%s_WITHIN_PROMPT' % field])
        lk = out['%s_LEAKS_PAST_THE_DECAY_KEY' % field]
        print('    PAST THE KEY: %d of %d distinct texts appear under >1 parent (max %d), '
              '%d under >1 paper, %d under >1 plan_id'
              % (lk['texts_under_MORE_THAN_ONE_parent'], lk['distinct_texts'],
                 lk['max_parents_for_one_text'], lk['texts_under_MORE_THAN_ONE_paper'],
                 lk['texts_under_MORE_THAN_ONE_plan_id']))
        print('    -> %d rows (%.2f%%) carry reasoning text that spans parents and is NOT '
              'corrected by the current key' % (lk['ROWS_carrying_a_text_that_spans_parents'],
                                                lk['ROWS_pct']))
        print()
    print('FOR COMPARISON, what the current key does correct:')
    show('(prompt_group, plan_id)', out['CURRENT_DECAY_KEY_prompt_plan'])
    print()
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
