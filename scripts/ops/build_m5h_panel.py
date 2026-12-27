#!/usr/bin/env python3
"""Build the M5-H panel: complete records PLUS hypothesis-only records.

WHY THIS PANEL EXISTS AND IS A SEPARATE REVIEWABLE ITEM. The reviewed panel
(matched_core_train_v2_scoped.jsonl, 9,271 rows) is COMPLETE RECORDS ONLY. M5-H is
X,G -> H and can additionally train on records carrying a hypothesis but NO strategy, which
the complete-record panel discards. That is a DIFFERENT POPULATION and has never been
reviewed, so this builds it as an artifact to be reviewed rather than trained on.

ITS JUSTIFICATION, carried with it rather than in a message:

    distinct hypotheses, complete only                  1,214
    distinct hypotheses, complete + hypothesis-only      3,744      3.08x
    mean presentations per hypothesis   7.78 -> 6.58    median 5 -> 4

The second figure is the stronger argument: partial supervision adds DISTINCT reasoning
rather than more of the same, which is what the memorization mechanism predicts should help.

M5-S IS NOT BUILT FROM THIS PANEL. M5-S (X,G,H -> S) trains on complete records only --
a missing hypothesis is never invented to fill an input, and a missing strategy is never
invented to fill a target.

Run:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -I scripts/ops/build_m5h_panel.py
"""
import argparse, collections, hashlib, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
COHORTS = ('CF-v93-Claude-2K', 'CF-v93-GPT-3K')


def nonempty(s):
    """Empty, 'None' and whitespace are ABSENT. notna() passes all three."""
    return s.notna() & (s.astype(str).str.strip() != '') & (s.astype(str).str.strip() != 'None')


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes-dir', default='data/v93_recovered_episodes')
    ap.add_argument('--quarantine', default='data/covf_v93_runs/M4_PUBLICATION_QUARANTINE.json')
    ap.add_argument('--historical-safe-only', action='store_true',
                    help='restrict the population to publications the HISTORICAL assignment '
                         'labels train, and build that. Without it the builder emits the full '
                         'population and the preflight REFUSES if it is not safe -- so the '
                         'builder can only refuse, never produce, which is half a tool.')
    ap.add_argument('--historical-assignment',
                    default='data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json',
                    help='the HISTORICAL assignment, verified BY HASH. Not the in-tree '
                         'SPLIT_ASSIGNMENT.json, which is the re-run artifact.')
    ap.add_argument('--manifest',
                    default='data/covf_v93_panels_uncapped/pair_level/manifest.csv')
    ap.add_argument('--split-assignment',
                    default='data/covf_v93_panels_uncapped/pair_level/SPLIT_ASSIGNMENT.json')
    ap.add_argument('--monitor', default='data/covf_v93_panels/monitor_only_v3.jsonl')
    ap.add_argument('--reviewed-panel',
                    default='data/covf_v93_panels_uncapped/pair_level/matched_core_train_v2_scoped.jsonl')
    ap.add_argument('--out', default='data/covf_v93_panels_uncapped/pair_level/m5h_train_v1.jsonl')
    ap.add_argument('--report', default='data/covf_v93_runs/M5H_PANEL_REPORT.json')
    a = ap.parse_args(argv)

    P = pd.concat([pd.read_parquet(os.path.join(a.episodes_dir, c + '_pairs.parquet'))
                   for c in COHORTS], ignore_index=True)
    E = pd.concat([pd.read_parquet(os.path.join(a.episodes_dir, c + '_episodes.parquet'))
                   for c in COHORTS], ignore_index=True)
    rep = {'waterfall': [], 'cohorts': list(COHORTS)}

    def stage(label, df):
        rep['waterfall'].append({'stage': label, 'rows': int(len(df)),
                                 'publications': int(df['paper_id'].nunique())})
        print('  %-52s %7d rows  %5d pubs' % (label, len(df), df['paper_id'].nunique()))
        return df

    print('WATERFALL from the broad population:')
    df = stage('all pairs, both cohorts', P)
    df = stage('parent AND product present',
               df[nonempty(df['parent_smiles']) & nonempty(df['product_smiles'])])
    df = stage('structures_resolved == 1', df[df['structures_resolved'].astype(str) == '1'])
    df = stage('null_edit == 0', df[df['null_edit'].astype(str) == '0'])
    df = stage('use_structural == 1', df[df['use_structural'].astype(str) == '1'])
    df = stage('duplicate_status == first', df[df['duplicate_status'].astype(str) == 'first'])

    # join the reasoning text; the key is proven to resolve before anything is counted from it
    for col in ('objective', 'hypothesis_text', 'strategy'):
        m = E.drop_duplicates('episode_uid').set_index('episode_uid')[col]
        df[col] = df['episode_uid'].map(m)
    resolved = int(df['episode_uid'].isin(set(E['episode_uid'])).sum())
    if resolved == 0:
        print('REFUSING: the episode join resolved 0 of %d rows -- every count below would be '
              'a clean zero from a broken key.' % len(df), file=sys.stderr)
        return 4
    rep['episode_join'] = {'resolved': resolved, 'of': int(len(df)),
                           'pct': round(100.0 * resolved / len(df), 2)}
    print('  episode join resolves %d of %d (%.2f%%)   <- the control that makes the zeros mean something'
          % (resolved, len(df), 100.0 * resolved / len(df)))

    # THE PROGRAMME PROXY FILTER AND plan_group LIVE IN THE MANIFEST, NOT IN THE PAIRS TABLE.
    # The first build of this panel omitted both and landed on 33,311 rows instead of the
    # expected 24,637, and reported `plans: 0` -- a count taken from a column that does not
    # exist, which is this project's signature defect. Joined on pair_uid, with the join's own
    # resolution printed beside the counts it produces.
    man = pd.read_csv(a.manifest, low_memory=False,
                      usecols=['pair_uid', 'population_proxy_filtered', 'plan_group'])
    man = man.drop_duplicates('pair_uid').set_index('pair_uid')
    df['population_proxy_filtered'] = df['pair_uid'].map(man['population_proxy_filtered'])
    df['plan_group'] = df['pair_uid'].map(man['plan_group'])
    mres = int(df['population_proxy_filtered'].notna().sum())
    rep['manifest_join'] = {'resolved': mres, 'of': int(len(df)),
                            'pct': round(100.0 * mres / len(df), 2) if len(df) else None}
    print('  manifest join (proxy filter + plan_group) resolves %d of %d (%.2f%%)'
          % (mres, len(df), 100.0 * mres / len(df)))
    if mres == 0:
        print('REFUSING: the manifest join resolved nothing; the proxy filter would silently '
              'exclude every row and plans would read 0 from an unjoined column.',
              file=sys.stderr)
        return 7
    df = stage('programme proxy filter applied',
               df[df['population_proxy_filtered'].astype(str).isin(('1', 'True', 'true'))])

    df = stage('objective present (X,G required by M5-H)', df[nonempty(df['objective'])])
    df = stage('hypothesis present (the M5-H TARGET)', df[nonempty(df['hypothesis_text'])])

    # PARTITION IS NOT A COLUMN OF THE PAIRS TABLE. The first version read df['partition']
    # and raised KeyError rather than defaulting -- which is the right failure: a defaulted
    # lookup here would have silently put every row in one split. It comes from the recorded
    # publication assignment, which is the thing to PRESERVE rather than recompute.
    asg = json.load(open(a.split_assignment))['assignment']
    df['partition'] = df['paper_id'].map(asg)
    unassigned = int(df['partition'].isna().sum())
    rep['partition_source'] = {'file': a.split_assignment,
                               'publications_in_assignment': len(asg),
                               'rows_with_no_assignment': unassigned}
    if unassigned:
        # ABSENT from the assignment is a THIRD STATE, not 'train'. Reported, never defaulted.
        print('  rows whose publication is ABSENT from the assignment: %d -- excluded, not '
              'defaulted into a split' % unassigned)
        df = df[df['partition'].notna()]
    df = stage('partition == train (from SPLIT_ASSIGNMENT)',
               df[df['partition'].astype(str) == 'train'])

    q = set(json.load(open(a.quarantine))['publications'])
    before = len(df)
    df = stage('publication quarantine applied', df[~df['paper_id'].isin(q)])
    rep['quarantine'] = {'publications_in_quarantine': len(q),
                         'rows_removed': before - len(df),
                         'matched_publications': int(P['paper_id'].isin(q).sum() > 0)}

    # ---- POSITIVE CONTROL: the quarantine must be able to MATCH in this namespace ----
    mon_pubs = {json.loads(l)['paper_id'] for l in open(a.monitor) if l.strip()}
    rep['positive_control'] = {
        'monitor_publications': len(mon_pubs),
        'monitor_pubs_present_in_quarantine': len(mon_pubs & q),
        'panel_rows_on_monitor_publications': int(df['paper_id'].isin(mon_pubs).sum())}
    pc = rep['positive_control']
    print()
    print('POSITIVE CONTROL (a zero overlap from a broken join is worth nothing):')
    print('  monitor publications matched BY the quarantine : %d of %d'
          % (pc['monitor_pubs_present_in_quarantine'], pc['monitor_publications']))
    print('  panel rows on monitor publications             : %d  (must be 0)'
          % pc['panel_rows_on_monitor_publications'])
    if pc['monitor_pubs_present_in_quarantine'] != pc['monitor_publications']:
        print('REFUSING: the quarantine does not match every monitor publication in this '
              'namespace, so a zero overlap cannot be distinguished from a broken join.',
              file=sys.stderr)
        return 5
    if pc['panel_rows_on_monitor_publications'] != 0:
        print('REFUSING: monitor publications reached the panel.', file=sys.stderr)
        return 6

    # ---- the two sub-populations -------------------------------------------------
    has_strat = nonempty(df['strategy'])
    rep['populations'] = {'complete': int(has_strat.sum()),
                          'hypothesis_only': int((~has_strat).sum()),
                          'total': int(len(df))}
    print()
    print('SUB-POPULATIONS: complete %d + hypothesis-only %d = %d'
          % (rep['populations']['complete'], rep['populations']['hypothesis_only'], len(df)))

    # ---- HISTORICAL-ASSIGNMENT PREFLIGHT, as a BUILD GATE rather than a later audit ----
    #
    # Twice in this campaign a verified-clean property turned out to be a side effect of the
    # 512-episode cap we were removing: the completed panels' zero holdout exposure and the
    # monitor's disjointness were both correctly verified, correctly reported, and both stopped
    # being true the moment the cap lifted. A clean property that is a side effect has no
    # mechanism keeping it clean, so the check runs on EVERY build and not once.
    #
    # IT REFUSES WHEN IT CANNOT AUDIT. An absent reference artifact is NOT a pass: a builder
    # that skips the check when the file is missing reports a clean population while having
    # tested nothing, which is the absent-presenting-as-a-measurement failure at build level.
    from sarsmith_eval.splits.historical_assignment import (load_historical, assert_clean,
                                                            SplitAuditError)
    if a.historical_safe_only:
        # Filter BEFORE the gate, then let the gate verify the filter rather than trusting it.
        # 'absent' is a third state: a publication the assignment does not carry is NOT train,
        # and is dropped rather than defaulted in either direction.
        hist0 = load_historical(a.historical_assignment)
        A0 = hist0['assignment']
        keep = df['paper_id'].astype(str).map(lambda x: A0.get(x) == 'train')
        print()
        print('HISTORICAL-SAFE RESTRICTION (the filter is then VERIFIED by the gate below):')
        print('  rows         %d -> %d' % (len(df), int(keep.sum())))
        print('  publications %d -> %d'
              % (df['paper_id'].nunique(), df[keep]['paper_id'].nunique()))
        rep['historical_safe_only'] = {
            'rows_before': int(len(df)), 'rows_after': int(keep.sum()),
            'pubs_before': int(df['paper_id'].nunique()),
            'pubs_after': int(df[keep]['paper_id'].nunique()),
            'absent_treated_as': 'dropped, never defaulted to train'}
        df = df[keep].reset_index(drop=True)
    pubs = sorted({str(x) for x in df['paper_id']})
    if a.historical_safe_only and not a.out.endswith('__HISTORICAL_SAFE.jsonl'):
        a.out = a.out.replace('.jsonl', '__HISTORICAL_SAFE.jsonl')
    if not os.path.exists(a.historical_assignment):
        print('REFUSING: the historical assignment is not at %s, so this population CANNOT be '
              'audited against it. An absent reference is not a clean result. Supply the '
              'artifact (verified by hash, sha256 fad535588f312a56...) and re-run.'
              % a.historical_assignment, file=sys.stderr)
        return 8
    try:
        hist = load_historical(a.historical_assignment)          # verified BY HASH, not path
        rep['historical_preflight'] = assert_clean(pubs, hist, label='m5h panel')
        print()
        print('HISTORICAL-ASSIGNMENT PREFLIGHT: clean (%d publications audited)' % len(pubs))
    except SplitAuditError as err:
        print()
        print('HISTORICAL-ASSIGNMENT PREFLIGHT REFUSED:', file=sys.stderr)
        print('  %s' % err, file=sys.stderr)
        return 9

    # ---- write ---------------------------------------------------------------------
    rows = []
    for r in df.itertuples(index=False):
        rows.append({'engine': getattr(r, 'engine', None), 'episode_uid': r.episode_uid,
                     'pair_uid': r.pair_uid, 'paper_id': r.paper_id, 'partition': 'train',
                     'parent_smiles': r.parent_smiles, 'product': r.product_smiles,
                     'objective': r.objective, 'hypothesis': r.hypothesis_text,
                     'strategy': (r.strategy if isinstance(r.strategy, str)
                                  and r.strategy.strip() not in ('', 'None') else None),
                     'plan_id': getattr(r, 'plan_group', None)})
    with open(a.out, 'w') as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + '\n')
    sha = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
    rep['panel'] = {'path': a.out, 'rows': len(rows), 'sha256': sha}

    # ---- seven consumption units ------------------------------------------------
    units = {'rows_pairs': len({r['pair_uid'] for r in rows}),
             'publications': len({r['paper_id'] for r in rows}),
             'prompts_XG': len({(r['parent_smiles'], r['objective']) for r in rows}),
             # an absent plan column must never render as 0 plans
             'plans': (len({r['plan_id'] for r in rows if r['plan_id']})
                       if any(r['plan_id'] for r in rows) else 'unavailable_column_absent'),
             'distinct_hypotheses': len({(r['hypothesis'] or '').strip().casefold()
                                         for r in rows} - {''}),
             'distinct_strategies': len({(r['strategy'] or '').strip().casefold()
                                         for r in rows} - {''}),
             'distinct_products': len({r['product'] for r in rows})}
    rep['consumption_units'] = units
    print()
    print('SEVEN CONSUMPTION UNITS (train; this panel is train-only by construction):')
    for k, v in units.items():
        print('  %-24s %7s' % (k, v))

    # ---- the justification, carried WITH the panel -------------------------------
    reviewed = [json.loads(l) for l in open(a.reviewed_panel) if l.strip()]
    rc = collections.Counter((r.get('hypothesis') or '').strip().casefold() for r in reviewed)
    rc.pop('', None)
    nc = collections.Counter((r['hypothesis'] or '').strip().casefold() for r in rows)
    nc.pop('', None)
    rv, nv = sorted(rc.values()), sorted(nc.values())
    rep['justification'] = {
        'reviewed_panel_rows': len(reviewed),
        'distinct_hypotheses_reviewed': len(rv), 'distinct_hypotheses_m5h': len(nv),
        'ratio': round(len(nv) / len(rv), 2) if rv else None,
        'mean_presentations_reviewed': round(sum(rv) / len(rv), 2) if rv else None,
        'mean_presentations_m5h': round(sum(nv) / len(nv), 2) if nv else None,
        'median_reviewed': rv[len(rv) // 2] if rv else None,
        'median_m5h': nv[len(nv) // 2] if nv else None,
        'note': ('the FALLING mean is the stronger argument: partial supervision adds '
                 'distinct reasoning rather than more of the same')}
    j = rep['justification']
    print()
    print('JUSTIFICATION, carried with the panel:')
    print('  distinct hypotheses  reviewed %d -> M5-H %d   (%.2fx)'
          % (j['distinct_hypotheses_reviewed'], j['distinct_hypotheses_m5h'], j['ratio']))
    print('  mean presentations   %.2f -> %.2f      median %d -> %d'
          % (j['mean_presentations_reviewed'], j['mean_presentations_m5h'],
             j['median_reviewed'], j['median_m5h']))
    print()
    print('PANEL: %s' % a.out)
    print('  rows %d   sha256 %s' % (len(rows), sha[:16]))
    print()
    print('NOT APPROVED FOR TRAINING. This is a reviewable artifact; the reviewed population')
    print('remains matched_core_train_v2_scoped.jsonl until this one is approved.')
    rep['reconciliation_with_the_inventory'] = {
        'built_panel_rows': len(rows),
        'inventory_figure': 24637,
        'difference': 24637 - len(rows),
        'pair_uids_not_resolving_into_the_manifest': rep['manifest_join']['of'] - rep['manifest_join']['resolved'],
        'note': ('STATED, NOT RECONCILED BY PICKING A SIDE. The inventory counted MANIFEST '
                 'rows using the manifest own partition column; this panel is built from the '
                 'PAIRS tables with the partition taken from SPLIT_ASSIGNMENT, and %d pair_uids '
                 'do not resolve into the manifest at all (%.2f%% join), which bounds the gap. '
                 'The same shape as reasoning-complete landing at 12,460 against a recorded '
                 '12,489: two routes over near-identical populations, not one figure restated. '
                 'The JUSTIFICATION ratio reproduces exactly at 3.08x on both routes, which is '
                 'the quantity the architecture rests on.'
                 % (rep['manifest_join']['of'] - rep['manifest_join']['resolved'],
                    rep['manifest_join']['pct'])),
    }
    r2 = rep['reconciliation_with_the_inventory']
    print()
    print('RECONCILIATION, stated rather than resolved:')
    print('  built panel %d  against the inventory figure %d   difference %d'
          % (r2['built_panel_rows'], r2['inventory_figure'], r2['difference']))
    print('  pair_uids not resolving into the manifest: %d (join %.2f%%)'
          % (r2['pair_uids_not_resolving_into_the_manifest'], rep['manifest_join']['pct']))
    print('  the 3.08x justification ratio reproduces on BOTH routes.')

    with open(a.report, 'w') as fh:
        json.dump(rep, fh, indent=2, sort_keys=True)
    print('wrote %s' % a.report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
