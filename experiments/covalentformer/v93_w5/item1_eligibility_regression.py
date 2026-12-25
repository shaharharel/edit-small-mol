"""ITEM 1 - the confirmed eligibility regression, reconciled through ONE implementation.

ingest.py stage_filter() zeroes use_quantitative and use_design_reasoning when
unit_self_contradiction is set.  merge_production.py recomputes both flags from scratch
and never consults that column, so the zeroing is lost in the authoritative tables.

This script FLAGS ONLY.  No label, value or eligibility flag is written anywhere.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CLAUDE_TABLES, GPT_TABLES, dump, flag, load_claude_pairs,
                    load_gpt_pairs, must)

RES = {'generated': '2026-12-25', 'scope': 'flag only; no data corrected'}


def positive_control(df, col, engine):
    """Prove the match works on a case we KNOW should match before reporting any count.

    The trap this guards: `.astype('string') == '1'` returns 0 because the column
    round-trips through CSV as '0.0'/'1.0'.
    """
    if col not in df.columns:
        return {'control': 'N/A - column absent', 'string_compare_would_give': None}
    raw = df[col]
    num = pd.to_numeric(raw, errors='coerce').fillna(0).astype(int)
    n_num = int((num == 1).sum())
    s1 = int((raw.astype('string').str.strip() == '1').sum())
    s10 = int((raw.astype('string').str.strip() == '1.0').sum())
    print('   [%s] %s: numeric==1 -> %d | string=="1" -> %d | string=="1.0" -> %d'
          % (engine, col, n_num, s1, s10))
    must(n_num > 0, 'positive control failed: no rows with %s==1 in %s' % (col, engine))
    return {'numeric_eq_1': n_num, 'string_eq_1': s1, 'string_eq_1p0': s10,
            'raw_dtype': str(raw.dtype),
            'trap_demonstrated': bool(s1 == 0 and n_num > 0)}


def arm(df, engine, strat_cols):
    print('\n=== %s ===' % engine)
    out = {'rows': len(df)}
    have = 'unit_self_contradiction' in df.columns
    out['contradiction_column_present'] = bool(have)
    out['mechanism'] = ('column present' if have else
                        'ABSENT COLUMN - the flag is not null across rows, it does not exist '
                        'in this table at all')
    out['control'] = positive_control(df, 'unit_self_contradiction', engine)

    uc = flag(df, 'unit_self_contradiction', allow_missing=True)
    uq = flag(df, 'use_quantitative')
    ud = flag(df, 'use_design_reasoning')
    us = flag(df, 'use_structural')

    out['use_counts'] = {'use_structural': int(us.sum()),
                         'use_quantitative': int(uq.sum()),
                         'use_design_reasoning': int(ud.sum())}

    hit_q = (uc == 1) & (uq == 1)
    hit_d = (uc == 1) & (ud == 1)
    out['contradiction_rows'] = int((uc == 1).sum())
    out['regression_use_quantitative'] = int(hit_q.sum())
    out['regression_use_design_reasoning'] = int(hit_d.sum())

    if out['regression_use_quantitative'] == 0 and not have:
        print('   -> 0 affected rows, and the reason is the ABSENT COLUMN, not a strict filter')

    sub = df[hit_q]
    if len(sub):
        for c in strat_cols:
            if c in sub.columns:
                out.setdefault('stratum', {})[c] = {
                    str(k): int(v) for k, v in sub[c].value_counts(dropna=False).items()}
        # uniqueness of the affected population
        for c in ('paper_id', 'pair_uid', 'episode_uid', 'reading_uid'):
            if c in sub.columns:
                out.setdefault('distinct', {})[c] = int(sub[c].nunique())
    return out


def main():
    gpt = load_gpt_pairs()
    cla = load_claude_pairs()
    strat = ['reading_role', 'checker_status', 'duplicate_status', 'relationship_type']

    RES['gpt'] = arm(gpt, 'CF-v93-GPT-3K', strat)
    RES['claude'] = arm(cla, 'CF-v93-Claude-2K', strat)

    # --- the exact reviewer predicate, verified digit for digit -------------------
    uc = flag(cla, 'unit_self_contradiction', allow_missing=True)
    uq = flag(cla, 'use_quantitative')
    ud = flag(cla, 'use_design_reasoning')
    hit = (uc == 1) & (uq == 1)
    sub = cla[hit]
    rr = sub['reading_role'].astype('string') if 'reading_role' in sub else None
    cs = sub['checker_status'].astype('string')
    RES['reviewer_predicate_check'] = {
        'claim_1645_quantitative': int(hit.sum()),
        'claim_all_primary_passed': {
            'reading_role_primary': int((rr == 'primary').sum()) if rr is not None else None,
            'checker_status_passed': int((cs == 'passed').sum()),
            'both': int(((rr == 'primary') & (cs == 'passed')).sum()) if rr is not None else None},
        'claim_791_also_design': int(((uc == 1) & (uq == 1) & (ud == 1)).sum()),
    }
    print('\nreviewer predicate: %s' % RES['reviewer_predicate_check'])

    # --- detector precision: CONFIRMED ERROR vs DETECTOR WARNING ------------------
    # W2 measured repair.unit_suspect catching only 122 of 592 confirmed decade conflicts.
    # unit_self_contradiction is a DIFFERENT detector (unit_consistency.py) and is likewise
    # a warning, not an adjudicated error.  Partition the 1,645 by what corroborates them.
    try:
        oc = pd.read_csv(os.path.join(CLAUDE_TABLES, 'outcomes.csv'), low_memory=False)
        affected = set(sub['pair_uid'])
        oa = oc[oc['pair_uid'].isin(affected)]
        part = {'outcome_rows_on_affected_pairs': len(oa)}
        for c in ('unit_suspect', 'value_suspect'):
            if c in oa.columns:
                part[c] = int(flag(oa, c).sum())
        RES['detector_partition'] = part
    except Exception as exc:                                         # pragma: no cover
        RES['detector_partition'] = {'error': str(exc)}

    dump('item1_eligibility_regression.json', RES)


if __name__ == '__main__':
    main()
