"""ITEM 2b - cross-tabulate W3's parse predicate against production's eligibility, so the
8,285 vs 6,469 gap is NAMED rather than sequenced.

Applies W3's own `is_quantitative_outcome` (shared300/common.py, unmodified import) to the
production outcome table on the shared 300, reproduces 8,285, then crosses it with each
production predicate independently.  Neither count is a subset of the other.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'v9_3_1'))
from common import D5K, GPT_TABLES, dump, flag, load_gpt_pairs, must
from shared300.common import is_quantitative_outcome          # W3's predicate, unmodified

RES = {'generated': '2026-12-25',
       'predicate_source': 'experiments/covalentformer/v9_3_1/shared300/common.py:204'}


def main():
    roster = json.load(open(os.path.join(D5K, 'shared300_per_paper_gpt.json')))
    docs = set(roster)
    gpt = load_gpt_pairs()
    sub = gpt[(gpt['paper_id'].isin(docs))
              & (gpt['reading_role'].astype('string').fillna('') == 'primary')].copy()
    must(len(sub) == 8807, 'row universe is %d, expected 8,807' % len(sub))

    oc = pd.read_parquet(os.path.join(GPT_TABLES, 'outcomes.parquet'))
    ocs = oc[oc['pair_uid'].isin(set(sub['pair_uid']))].copy()
    must(len(ocs) > 0, 'positive control failed: no outcomes on the shared-300 primary pairs')
    print('outcome rows on those pairs: %d' % len(ocs))

    # --- W3's predicate, applied through W3's own function --------------------------
    recs = ocs[['pair_uid', 'value_before', 'value_after', 'outcome_kind',
                'unit_suspect', 'value_suspect']].to_dict('records')
    w3_ok = {}
    for r in recs:
        if is_quantitative_outcome(r):
            w3_ok[r['pair_uid']] = True
    sub['w3_quant'] = sub['pair_uid'].isin(w3_ok).astype(int)
    n_w3 = int(sub['w3_quant'].sum())
    print("W3's predicate replayed on production outcomes: %d (artifact says 8,285)" % n_w3)
    RES['w3_replay'] = {'replayed': n_w3, 'artifact': 8285, 'delta': n_w3 - 8285}

    # --- production's predicates, as INDEPENDENT marginals --------------------------
    uq = flag(sub, 'use_quantitative')
    sub['prod_quant'] = uq
    marg = {
        'structures_resolved': int((flag(sub, 'structures_resolved') == 1).sum()),
        'null_edit_zero': int((flag(sub, 'null_edit') == 0).sum()),
        'not_synthetic': int((sub['relationship_type'].astype('string').fillna('')
                              != 'synthetic_relationship').sum()),
        'n_outcomes_eligible_gt0': int(
            (pd.to_numeric(sub['n_outcomes_eligible'], errors='coerce').fillna(0) > 0).sum()),
        'checker_passed': int((sub['checker_status'].astype('string').fillna('')
                               == 'passed').sum()),
    }
    RES['production_marginals_on_8807'] = marg
    print('production marginals on the 8,807: %s' % marg)

    # --- THE CROSS-TAB: not nested, and the off-diagonals are the whole answer -------
    ct = pd.crosstab(sub['w3_quant'], sub['prod_quant'])
    print('\ncross-tab  rows=W3 quantitative  cols=production use_quantitative')
    print(ct)
    RES['crosstab'] = {'w3_%d_prod_%d' % (i, j): int(ct.loc[i, j])
                       for i in ct.index for j in ct.columns}
    both = int(ct.loc[1, 1]) if (1 in ct.index and 1 in ct.columns) else 0
    w3_only = int(ct.loc[1, 0]) if (1 in ct.index and 0 in ct.columns) else 0
    prod_only = int(ct.loc[0, 1]) if (0 in ct.index and 1 in ct.columns) else 0
    neither = int(ct.loc[0, 0]) if (0 in ct.index and 0 in ct.columns) else 0
    must(both + w3_only + prod_only + neither == 8807, 'cross-tab does not sum to 8,807')
    RES['not_nested'] = {'both': both, 'w3_only': w3_only, 'prod_only': prod_only,
                         'neither': neither,
                         'production_is_a_subset_of_w3': prod_only == 0}
    print('\nboth=%d  W3-only=%d  production-only=%d  neither=%d' % (both, w3_only, prod_only, neither))

    # --- attribute the W3-only rows to the named production predicate ---------------
    only = sub[(sub['w3_quant'] == 1) & (sub['prod_quant'] == 0)]
    att = {}
    att['structure_unresolved'] = int((flag(only, 'structures_resolved') == 0).sum())
    att['null_edit'] = int((flag(only, 'null_edit') == 1).sum())
    att['synthetic_relationship'] = int((only['relationship_type'].astype('string').fillna('')
                                        == 'synthetic_relationship').sum())
    att['no_clean_outcome'] = int(
        (pd.to_numeric(only['n_outcomes_eligible'], errors='coerce').fillna(0) == 0).sum())
    att['checker_not_passed'] = int((only['checker_status'].astype('string').fillna('')
                                    != 'passed').sum())
    RES['w3_only_attribution_nonexclusive'] = att
    print('\nW3-only rows (%d) by production predicate that excludes them (NON-EXCLUSIVE, a row '
          'may fail several):\n   %s' % (len(only), att))

    # --- the production-only rows: what W3's parse test misses ---------------------
    po = sub[(sub['w3_quant'] == 0) & (sub['prod_quant'] == 1)]
    if len(po):
        pk = ocs[ocs['pair_uid'].isin(set(po['pair_uid']))]
        RES['prod_only_outcome_kinds'] = {
            str(k): int(v) for k, v in pk['outcome_kind'].value_counts().items()}
        print('\nproduction-only rows (%d): outcome_kind mix %s'
              % (len(po), RES['prod_only_outcome_kinds']))

    dump('item2_crosstab.json', RES)


if __name__ == '__main__':
    main()
