#!/usr/bin/env python3
"""THE canonical train/validation/test waterfall, stage by stage, from manifest.csv.

Reconciles the reviewer's independently parsed figures -- 15,462 / 13,885 / 12,489 -- against
the 9,271-row panel actually built, preserving the recorded publication assignments.

TWO THINGS THIS FILE REFUSES TO DO.

  THE EMPTY-STRING SENTINEL IS EXCLUDED EXPLICITLY. sha256('') =
  e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 is present on every empty
  field and is NEVER null, so a notna() completeness test passes all 138,904 rows while
  strategy is empty on 106,520 of them. Excluding it is what makes the figures below
  trustworthy rather than merely different.

  TEST IS COUNTED, NEVER READ. Only row, publication and unit COUNTS are emitted for the test
  partition. No outcome, no value, no text.

Run:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -I scripts/ops/canonical_dataset_waterfall.py
"""
import argparse, collections, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

# THE SENTINEL IS STORED AT 16 CHARACTERS IN THIS MANIFEST, not the full 64. The first
# version of this script compared against the full sha256('') and MATCHED NOTHING, so the
# completeness test passed all 138,904 rows and the waterfall reported +123,442 against the
# reviewer. The record quotes the 16-char form; the full hash was written from memory at the
# wrong width. A presence test must carry the PATTERN AS THE DATA STORES IT, and the only
# way to know that is to look -- strategy_hash is this value on 106,520 of 138,904 rows,
# which is the figure the record states and which the wrong width hid completely.
EMPTY_SHA_16 = 'e3b0c44298fc1c14'
EMPTY_SHA_64 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
FIVE = ['parent_hash', 'objective_hash', 'hypothesis_hash', 'strategy_hash', 'product_hash']
SPLITS = ('train', 'validation', 'test')


def present(col):
    """Non-empty AND not the empty-string sentinel."""
    s = col.astype(str).str.strip().str.lower()
    # match EITHER width by comparing the 16-char prefix
    return (col.notna() & (s != '') & (s != 'none')
            & (s.str[:16] != EMPTY_SHA_16))


GOVERNING = 'data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json'


def apply_governing(df, path):
    """Re-label every row from the HISTORICAL assignment, verified BY HASH.

    THE ARITHMETIC WAS NEVER IN DOUBT; THE PARTITION WAS. This waterfall reproduced all three
    published totals exactly (15,462 / 13,885 / 12,489) while disagreeing with the reviewer on
    the per-split breakdown -- 9,659/1,174/1,656 against 9,398/1,124/1,967. Our two sources (the
    manifest column and the in-tree SPLIT_ASSIGNMENT) agreed on 12,489 of 12,489 rows, and that
    agreement is exactly what hid the cause: BOTH DESCEND FROM THE RE-RUN ASSIGNMENT, in which
    1,681 of 4,705 publications moved because the splitter lost its 188 forced reservations.

    'absent' is a FOURTH state here, not folded into any split: a publication the governing
    assignment does not carry is reported as absent rather than defaulted.
    """
    from sarsmith_eval.splits.historical_assignment import load_historical
    A = load_historical(path)['assignment']          # BY HASH, not by path
    before = collections.Counter(df['partition'].astype(str))
    df = df.copy()
    df['partition'] = df['paper_id'].astype(str).map(lambda x: A.get(x, 'absent'))
    after = collections.Counter(df['partition'].astype(str))
    return df, {'before_rerun_assignment': dict(before), 'after_governing': dict(after)}


def by_split(df):
    c = collections.Counter(df['partition'].astype(str))
    return {k: int(c.get(k, 0)) for k in SPLITS}


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--governing-assignment', default=GOVERNING,
                    help='the HISTORICAL assignment, verified BY HASH. Pass "" to report '
                         'against the re-run artifact instead, which is NOT canonical.')
    ap.add_argument('--manifest',
                    default='data/covf_v93_panels_uncapped/pair_level/manifest.csv')
    ap.add_argument('--panel', default='data/covf_v93_panels_uncapped/pair_level/'
                                      'matched_core_train_v2_scoped.jsonl')
    ap.add_argument('--out', default='data/covf_v93_runs/CANONICAL_DATASET_WATERFALL.json')
    a = ap.parse_args(argv)

    m = pd.read_csv(a.manifest, low_memory=False)
    # RE-LABEL BEFORE ANY COUNT, so every figure below is over the governing partition rather
    # than being computed and then footnoted.
    gov_note = None
    if a.governing_assignment:
        m, gov_note = apply_governing(m, a.governing_assignment)
        print('GOVERNING ASSIGNMENT: %s (verified by hash)' % a.governing_assignment)
        print('  rows by split, re-run -> governing:')
        for k in sorted(set(gov_note['before_rerun_assignment']) |
                        set(gov_note['after_governing'])):
            print('    %-12s %7s -> %7s' % (k, gov_note['before_rerun_assignment'].get(k, 0),
                                            gov_note['after_governing'].get(k, 0)))
        print()
    out = {'manifest': a.manifest, 'manifest_rows': len(m),
            'sentinel_excluded': EMPTY_SHA_16,
            'sentinel_width_note': ('stored at 16 chars in this manifest; comparing against '
                                    'the full 64-char sha256 matched NOTHING and made the '
                                    'completeness test pass all 138,904 rows'),
            'sentinel_note': ('notna() passes the empty-string sha on every row; excluding '
                              'it is what makes these counts trustworthy'),
            'test_policy': 'COUNTS ONLY -- no test outcome, value or text is read',
            'stages': []}

    complete5 = present(m[FIVE[0]])
    for f in FIVE[1:]:
        complete5 &= present(m[f])
    broad = m['population_broad'].astype(str).isin(('1', 'True', 'true'))
    proxy = m['population_proxy_filtered'].astype(str).isin(('1', 'True', 'true'))

    stages = [
        ('manifest rows', pd.Series(True, index=m.index), None),
        ('population_broad', broad, None),
        ('all five X/G/H/S/Y present', complete5, 15462),
        ('broad AND complete', broad & complete5, 13885),
        ('proxy-filtered AND complete', proxy & complete5, 12489),
    ]
    print('CANONICAL DATASET WATERFALL   (sentinel %s EXCLUDED, 16-char form)'
          % EMPTY_SHA_16)
    print()
    print('%-34s %8s %8s %10s %7s %9s  %s'
          % ('stage', 'train', 'valid', 'test', 'total', 'reviewer', 'agrees'))
    print('-' * 100)
    for name, mask, expect in stages:
        sub = m.loc[mask]
        sp = by_split(sub)
        tot = len(sub)
        agree = '' if expect is None else ('EXACT' if tot == expect
                                           else 'differs by %+d' % (tot - expect))
        print('%-34s %8d %8d %10d %7d %9s  %s'
              % (name, sp['train'], sp['validation'], sp['test'], tot,
                 expect if expect else '--', agree))
        out['stages'].append({'stage': name, 'rows': tot, 'by_partition': sp,
                              'reviewer_figure': expect,
                              'agrees_exactly': (expect is not None and tot == expect)})

    # ---- the built panel, and what separates it from 12,489 -----------------------
    panel = [json.loads(l) for l in open(a.panel) if l.strip()]
    puids = {r['pair_uid'] for r in panel}
    canon = m.loc[proxy & complete5]
    canon_train = canon[canon['partition'].astype(str) == 'train']
    in_panel = set(canon_train['pair_uid']) & puids
    print()
    print('FROM proxy-filtered-complete TRAIN (%d) TO THE BUILT PANEL (%d):'
          % (len(canon_train), len(panel)))
    print('  of those train pair_uids, present in the panel : %d' % len(in_panel))
    print('  panel pair_uids NOT in that train set          : %d' % len(puids - set(canon_train['pair_uid'])))
    print('  train pair_uids NOT in the panel               : %d' % len(set(canon_train['pair_uid']) - puids))
    out['panel'] = {'rows': len(panel),
                    'canonical_train_rows': len(canon_train),
                    'panel_uids_in_canonical_train': len(in_panel),
                    'panel_uids_outside_canonical_train':
                        len(puids - set(canon_train['pair_uid'])),
                    'canonical_train_uids_absent_from_panel':
                        len(set(canon_train['pair_uid']) - puids)}

    # ---- the two awkward reconciliations, STATED ---------------------------------
    ghs = present(m['hypothesis_hash']) & present(m['strategy_hash']) & present(m['objective_hash'])
    struct = (m['structures_resolved'].astype(str) == '1') & (m['null_edit'].astype(str) == '0')
    out['reconciliations'] = {
        'pairs_with_G_H_S_branch': {
            'rows': int((ghs & struct).sum()),
            'recorded_figure': 15504,
            'note': ('15,504 is complete reasoning on the STRUCTURAL population BEFORE the '
                     'proxy filter, so it sits on a DIFFERENT BRANCH from 12,489 rather '
                     'than above it. Stated, not reconciled by picking a side.')},
        'our_12460_vs_recorded_12489': {
            'note': ('our earlier broad-population pass landed reasoning-complete at 12,460 '
                     'because it applied the STRUCTURAL gate and the quarantine but NOT the '
                     'programme proxy filter. Different populations that land near each '
                     'other; the stage above applies the proxy filter and is the comparable '
                     'figure.')}}
    print()
    print('STATED, NOT RECONCILED BY PICKING A SIDE:')
    print('  pairs_with_G_H_S branch (structural, pre-proxy) : %d  against the recorded 15,504'
          % out['reconciliations']['pairs_with_G_H_S_branch']['rows'])
    print('  -> a DIFFERENT BRANCH from 12,489, not a stage above it')

    # ---- SEVEN UNITS PER SPLIT. Test counted from HASHES: no text is read at all. -----
    C = m.loc[proxy & complete5].copy()
    units = [('rows_pairs', 'pair_uid'), ('publications', 'paper_id'),
             ('prompts_M2', 'prompt_group_M2'), ('plans', 'plan_group'),
             ('distinct_hypotheses', 'hypothesis_hash'),
             ('distinct_strategies', 'strategy_hash'),
             ('distinct_products', 'product_hash')]
    out['seven_units'] = {'_test_counted_from_hashes_no_text_read': True}
    print()
    print('SEVEN UNITS ON THE CANONICAL POPULATION (%d rows). Test from HASHES only.' % len(C))
    print('%-24s %9s %11s %9s %9s' % ('unit', 'train', 'validation', 'test', 'TOTAL'))
    print('-' * 68)
    for label, col in units:
        per = {sp: int(C[C['partition'].astype(str) == sp][col].nunique()) for sp in SPLITS}
        per['TOTAL'] = int(C[col].nunique())
        out['seven_units'][label] = per
        print('%-24s %9d %11d %9d %9d'
              % (label, per['train'], per['validation'], per['test'], per['TOTAL']))

    # ---- THE PARTITION DISAGREEMENT, which is the one real finding here --------------
    sa_path = os.path.join(os.path.dirname(a.manifest), 'SPLIT_ASSIGNMENT.json')
    # (that path is the RE-RUN artifact; the governing one is handled above, before any count)
    agree = None
    if os.path.exists(sa_path):
        asg = json.load(open(sa_path)).get('assignment', {})
        mapped = C['paper_id'].map(asg)
        agree = {'rows_compared': len(C),
                 'rows_where_manifest_and_SPLIT_ASSIGNMENT_disagree':
                     int((C['partition'].astype(str) != mapped.astype(str)).sum()),
                 'papers_absent_from_assignment': int(mapped.isna().sum())}
    out['governing_assignment'] = {
        'path': a.governing_assignment or None,
        'verified_by': 'sha256 (load_historical), not by path',
        'relabel': gov_note,
        'note': ('all figures in this artifact are over the GOVERNING partition. The published '
                 'totals 15,462 / 13,885 / 12,489 are partition-independent and are unchanged; '
                 'only the per-split breakdown moves.')} if a.governing_assignment else None
    out['partition_sources'] = {
        'our_two_sources': agree,
        'ours': {sp: int((C['partition'].astype(str) == sp).sum()) for sp in SPLITS},
        'reviewer': {'train': 9398, 'validation': 1124, 'test': 1967},
        'FINDING': ('the TOTAL agrees exactly at 12,489 and the PARTITION does not. Our two '
                    'independent sources -- the manifest partition column and '
                    'SPLIT_ASSIGNMENT.json -- agree on every row with 0 papers unassigned, '
                    'and BOTH differ from the reviewer, who has more test and fewer train. '
                    'Two agreeing sources make our side internally consistent, NOT right. '
                    'Since the canonical split is now the main population, a disagreement '
                    'about which publications are in TEST is a disagreement about the '
                    'sealed benchmark, and it must be settled before any figure below is '
                    'final.')}

    # ---- supervision EVENTS, the unit the optimizer sees -----------------------------
    T = C[C['partition'].astype(str) == 'train']
    def _retained(keys, cap=2):
        c = collections.Counter(keys)
        return int(sum(min(v, cap) for v in c.values())), int(sum(c.values()))
    kt, tot = _retained(T['hypothesis_hash'])
    kp, _ = _retained(list(zip(T['prompt_group_M2'], T['plan_group'])))
    out['supervision_events_cap2'] = {
        'retained_text_keyed': kt, 'retained_prompt_plan_keyed': kp,
        'total_events_one_pass': tot,
        'reviewer_text_keyed': 2220, 'reviewer_prompt_plan_keyed': 3605,
        'note': ('events, not rows: what the optimizer saw. The gap between the two keys is '
                 'the whole point -- these are substantially different experiments.')}
    hc = collections.Counter(T['hypothesis_hash'])
    hv = sorted(hc.values())
    ten = [k for k, n in hc.items() if n >= 10]
    out['repetition_canonical_train'] = {
        'distinct_hypotheses': len(hv), 'occurrences': int(sum(hv)),
        'mean': round(sum(hv) / len(hv), 2), 'median': hv[len(hv) // 2], 'max': max(hv),
        'hypotheses_repeated_10plus': len(ten),
        'records_covered_by_those': int(sum(hc[k] for k in ten)),
        'records_covered_pct': round(100.0 * sum(hc[k] for k in ten) / sum(hv), 1),
        'reviewer': {'distinct': 1233, 'median': 5, 'max': 106,
                     'repeated_10plus': 312, 'records_covered': 6020, 'pct': 64.1}}
    print()
    print('SUPERVISION EVENTS, cap 2, one pass over canonical train (%d events):' % tot)
    print('  text-keyed       retained %5d   (reviewer 2,220)' % kt)
    print('  prompt-plan-keyed retained %4d   (reviewer 3,605)' % kp)
    print()
    print('PARTITION: our two sources agree on %d of %d rows, %d papers unassigned;'
          % (agree['rows_compared'] - agree['rows_where_manifest_and_SPLIT_ASSIGNMENT_disagree']
             if agree else 0, len(C),
             agree['papers_absent_from_assignment'] if agree else -1))
    print('  ours %s' % out['partition_sources']['ours'])
    print('  reviewer %s' % out['partition_sources']['reviewer'])
    print('  -> TOTAL agrees, SPLIT does not. See FINDING in the artifact.')

    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print()
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
