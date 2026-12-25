"""ITEM 2 - ONE common eligibility definition, and the bridge from W3's analytical counts
to final training eligibility.

W3's shared-300 `pairs_quantitative` = 8,285.  Production `use_quantitative` on the same
300 publications = (measured below).  The brief predicted a definitional difference rather
than an error.  This decomposes it predicate by predicate and names each one.

W3 predicate  (shared300/run_metric_table.py:85 + common.py:204)
    pairs_quantitative := a pair row with >=1 outcome whose value_before AND value_after
                          BOTH parse to a number (`_NUM.search` on the string).
    It gates on NOTHING else: not structural resolution, not null_edit, not
    checker_status, not reading_role, not relationship_type, not unit/value_suspect.

Production predicate  (merge_production.py:282-285)
    use_quantitative := structures_resolved == 1
                        AND null_edit == 0
                        AND checker_status == 'passed'
                        AND reading_role == 'primary'
                        AND n_outcomes_eligible > 0
                        AND relationship_type != 'synthetic_relationship'
    where n_outcomes_eligible counts outcomes with
          outcome_kind == 'numerical_comparison' AND not unit_suspect AND not value_suspect.

So the two differ on TWO axes at once, in OPPOSITE directions, which is why neither is a
subset of the other and why "pick a winner" is the wrong move.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CLAUDE_TABLES, D5K, GPT_TABLES, dump, flag, load_claude_pairs,
                    load_gpt_pairs, must)

RES = {'generated': '2026-12-25'}


def shared300_roster():
    with open(os.path.join(D5K, 'shared300_per_paper_gpt.json')) as fh:
        g = json.load(fh)
    must(len(g) == 300, 'roster expected 300 papers, got %d' % len(g))
    return g


def main():
    roster = shared300_roster()
    docs = set(roster)

    # ---- 1. reproduce W3's 8,285 from the stored per-paper artifact -----------------
    w3_quant = sum(v['pairs_quantitative'] for v in roster.values())
    w3_pairs = sum(v['pairs'] for v in roster.values())
    w3_struct = sum(v['pairs_structural'] for v in roster.values())
    print('W3 per-paper sums: pairs=%d structural=%d quantitative=%d'
          % (w3_pairs, w3_struct, w3_quant))
    must(w3_quant == 8285, 'W3 quantitative did not reproduce as 8,285 (got %d)' % w3_quant)
    must(w3_pairs == 8807, 'W3 pair rows did not reproduce as 8,807 (got %d)' % w3_pairs)
    RES['w3_reproduced'] = {'pairs': w3_pairs, 'pairs_structural': w3_struct,
                            'pairs_quantitative': w3_quant,
                            'source': 'data/v93_d5k/shared300_per_paper_gpt.json'}

    # ---- 2. production rows on the SAME 300 publications ---------------------------
    gpt = load_gpt_pairs()
    sub = gpt[gpt['paper_id'].isin(docs)].copy()
    must(len(sub) > 0, 'positive control failed: no production GPT pairs on the shared 300')
    print('\nproduction GPT pair rows on the shared 300: %d' % len(sub))
    print('publications matched: %d of 300' % sub['paper_id'].nunique())
    # 11 of the 300 contribute no pair row at all.  Verified as ZERO-YIELD, not as a
    # missing match: W3's own per-paper record says pairs == 0 for every one of them.
    absent = sorted(docs - set(sub['paper_id']))
    must(all(roster[d]['pairs'] == 0 for d in absent),
         'a shared paper is absent from production pairs but W3 recorded pairs>0 for it: %r'
         % [d for d in absent if roster[d]['pairs'] > 0])
    must(sub['paper_id'].nunique() + len(absent) == 300,
         'papers-with-pairs + zero-yield != 300')
    RES['zero_yield_shared_papers'] = {'n': len(absent), 'doc_ids': absent,
                                       'verified': 'W3 per-paper pairs == 0 for all of them'}
    print('zero-yield shared papers: %d (all confirmed pairs==0 in W3 too)' % len(absent))

    # W3's row universe is production's PRIMARY rows -- measured, not assumed.
    by_role = sub['reading_role'].astype('string').value_counts().to_dict()
    print('production rows on the shared 300 by reading_role: %s' % by_role)
    prim = sub[sub['reading_role'].astype('string') == 'primary']
    must(len(prim) == w3_pairs,
         'production primary rows (%d) do not equal W3 pair rows (%d)' % (len(prim), w3_pairs))
    print('production PRIMARY rows == W3 pair rows == %d  (exact)' % len(prim))
    RES['row_universe'] = {'production_rows_all_roles': len(sub),
                           'by_reading_role': {str(k): int(v) for k, v in by_role.items()},
                           'production_primary_rows': len(prim),
                           'w3_pair_rows': w3_pairs,
                           'identical': True,
                           'finding': ('W3 already restricts to primary readings; the 2,115 '
                                       'duplicate-reading rows are correctly absent from 8,807')}
    sub = prim.copy()

    uq = flag(sub, 'use_quantitative')
    prod_quant = int(uq.sum())
    print('production use_quantitative on the shared 300: %d' % prod_quant)
    RES['production_on_shared300'] = {'pair_rows': len(sub), 'papers': 300,
                                      'use_quantitative': prod_quant,
                                      'use_structural': int(flag(sub, 'use_structural').sum()),
                                      'use_design_reasoning': int(
                                          flag(sub, 'use_design_reasoning').sum())}

    # ---- 3. the bridge, predicate by predicate --------------------------------------
    # Walk production's own conjunction from the W3 row universe downward, so every step's
    # loss is attributable to ONE named predicate.
    oc = pd.read_parquet(os.path.join(GPT_TABLES, 'outcomes.parquet'))
    ocs = oc[oc['paper_id'].isin(docs)] if 'paper_id' in oc.columns else None

    steps = []
    cur = pd.Series(True, index=sub.index)

    def step(name, mask, note):
        nonlocal cur
        before = int(cur.sum())
        cur = cur & mask
        after = int(cur.sum())
        steps.append({'predicate': name, 'rows_before': before, 'rows_after': after,
                      'rows_removed': before - after, 'note': note})
        print('   %-42s %6d -> %6d  (-%d)' % (name, before, after, before - after))

    print('\n--- bridge: W3 row universe -> production use_quantitative ---')
    print('   %-42s %6d' % ('W3 pair rows (and production rows)', len(sub)))
    step('reading_role == primary',
         sub['reading_role'].astype('string').fillna('') == 'primary',
         'W3 does not gate on reading role; duplicate readings are IN its 8,285')
    step('checker_status == passed',
         sub['checker_status'].astype('string').fillna('') == 'passed',
         'W3 does not gate on the checker at all')
    step('structures_resolved == 1', flag(sub, 'structures_resolved') == 1,
         'W3 reports structural as a SEPARATE metric and does not require it for quantitative')
    step('null_edit == 0', flag(sub, 'null_edit') == 0,
         'a pair whose edit is null cannot be a transformation; W3 does not exclude it')
    step('relationship_type != synthetic_relationship',
         sub['relationship_type'].astype('string').fillna('') != 'synthetic_relationship',
         'synthetic precursors are not design edits; W3 does not exclude them')
    step('n_outcomes_eligible > 0',
         pd.to_numeric(sub['n_outcomes_eligible'], errors='coerce').fillna(0) > 0,
         'THE DEFINITIONAL CORE: production requires outcome_kind==numerical_comparison AND '
         'NOT unit_suspect AND NOT value_suspect; W3 requires only that both value strings '
         'parse to a number')

    must(int(cur.sum()) == prod_quant,
         'the bridge does not close: walking the predicates gives %d, the shipped flag says %d'
         % (int(cur.sum()), prod_quant))
    print('   bridge closes exactly on the shipped flag: %d' % prod_quant)
    RES['bridge'] = steps
    RES['bridge_closes'] = True

    # ---- 4. the OPPOSITE direction: rows W3 counts that production never could ------
    # Production is not a subset of W3 either: W3's parse test and production's
    # outcome_kind test disagree in both directions.  Measure both residuals.
    if ocs is not None and 'outcome_kind' in ocs.columns:
        kinds = ocs.groupby('pair_uid')['outcome_kind'].apply(
            lambda s: (s == 'numerical_comparison').sum())
        has_numcmp = sub['pair_uid'].map(kinds).fillna(0) > 0
        RES['definitional_core'] = {
            'rows_with_a_numerical_comparison_outcome': int(has_numcmp.sum()),
            'rows_with_n_outcomes_eligible_gt0': int(
                (pd.to_numeric(sub['n_outcomes_eligible'], errors='coerce').fillna(0) > 0).sum()),
            'note': ('the difference between these two is exactly the unit_suspect / '
                     'value_suspect screen, applied at OUTCOME level and rolled up to the pair')}
        print('\nrows with >=1 numerical_comparison outcome: %d' % int(has_numcmp.sum()))

    # ---- 5. null vs empty-string handling, standardised across engines ---------------
    cla = load_claude_pairs()
    text_fields = ['objective_text', 'hypothesis_text', 'strategy_text', 'mechanism_quote',
                   'change_quote', 'relationship_type']
    nulls = {}
    for eng, df in (('gpt', gpt), ('claude', cla)):
        d = {}
        for f in text_fields:
            if f not in df.columns:
                d[f] = 'ABSENT COLUMN'
                continue
            s = df[f]
            d[f] = {'true_null': int(s.isna().sum()),
                    'empty_string': int((s.astype('string').fillna('\x00') == '').sum()),
                    'whitespace_only': int(
                        (s.astype('string').fillna('\x00').str.strip() == '').sum()
                        - (s.astype('string').fillna('\x00') == '').sum()),
                    'nonempty': int(s.astype('string').fillna('').str.strip().ne('').sum())}
        nulls[eng] = d
    RES['null_vs_empty'] = nulls
    print('\n--- null vs empty-string, by engine ---')
    for eng, d in nulls.items():
        for f, v in d.items():
            if isinstance(v, dict):
                print('   %-7s %-20s null=%-6d empty=%-6d ws=%-4d nonempty=%d'
                      % (eng, f, v['true_null'], v['empty_string'], v['whitespace_only'],
                         v['nonempty']))

    dump('item2_eligibility_bridge.json', RES)


if __name__ == '__main__':
    main()
