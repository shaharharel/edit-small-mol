"""ITEM 4b - COMBINED parent-cofold coverage by VERIFIED TARGET and REASONING STRATUM.

Carries W2's correction forward: verified structural coverage is the rows whose cofolded
protein IS this outcome's protein, NOT the rows with a cofold queued.  Queued rows with no
assigned target are counted as their own class because no comparison is possible on them.

A cofold/attribution disagreement is NOT an error.  A hERG or acetylcholinesterase
counter-screen in the same publication is CORRECTLY attributed to a different protein; it is
simply not covered.  The partition below separates:
    verified covered | selectivity-or-safety counter-screen | candidate mis-attribution
and the third class is reported as "needs a look", never as a confirmed extraction error.
"""
import os
import re
import sys

import pandas as pd

PTS = {}

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import D5K, dump, must

# A KEYWORD SCREEN WAS TRIED AND DISCARDED, and the discard is the finding.  A regex over
# endpoint/target names recovered only 479 of the 1,239 counter-screens W2 established on the
# GPT arm (38.7% sensitivity), so it would have reported ~768 GPT "candidate mis-attributions"
# against W2's measured 8.  It is not an instrument for this question.
#
# W2's actual criterion is used instead: a disagreement is a LEGITIMATE COUNTER-SCREEN when the
# COFOLDED target is itself one of the publication's own ChEMBL targets -- the structure was
# built for the paper's primary target and this particular outcome is a selectivity or safety
# readout against a different protein.  It is a CANDIDATE MIS-ATTRIBUTION only when the cofolded
# target does not appear in that publication at all.  Calibrated against the GPT arm below.
RETIRED_KEYWORD_SCREEN_SENSITIVITY = {
    'gpt_counter_screens_recovered': 479, 'gpt_counter_screens_established_by_w2': 1239,
    'sensitivity': 0.387,
    'verdict': 'discarded; a name-keyword screen is not an instrument for counter-screen status'}


def paper_target_sets():
    """publication -> set of ChEMBL target ids measured in it, from BOTH engines' caches."""
    import pickle
    sets = {}
    for cache_path in (
            '/private/tmp/claude-501/s/303668039373/scratchpad/w2_cache/w2_resolved.pkl',
            os.path.join(D5K, 'w5', 'claude_chembl_cache.pkl')):
        if not os.path.exists(cache_path):
            print('   WARNING: cache absent, cannot partition disagreements: %s' % cache_path)
            continue
        with open(cache_path, 'rb') as fh:
            blob = pickle.load(fh)
        for doc, rows in blob['activities'].items():
            sets.setdefault(doc, set()).update(
                r['target'] for r in rows if r.get('target'))
    must(len(sets) > 0, 'positive control failed: no publication target sets loaded')
    print('publication target sets loaded: %d documents' % len(sets))
    return sets


def load(path, engine):
    df = pd.read_parquet(path)
    df['_engine'] = engine
    return df


def main():
    global PTS
    PTS = paper_target_sets()
    g = load(os.path.join(D5K, 'target_attribution.parquet'), 'CF-v93-GPT-3K')
    c = load(os.path.join(D5K, 'target_attribution_claude.parquet'), 'CF-v93-Claude-2K')
    must(len(g) == 164302, 'GPT attribution expected 164,302 rows, got %d' % len(g))
    must(len(c) == 134002, 'Claude attribution expected 134,002 rows, got %d' % len(c))

    # GPT has no reasoning_stratum column; derive nothing -- mark it explicitly.
    if 'reasoning_stratum' not in g.columns:
        g['reasoning_stratum'] = pd.NA
    if 'is_fresh' not in g.columns:
        g['is_fresh'] = True                       # GPT carries the shared 300 by the W5 rule

    RES = {'generated': '2026-12-25', 'row_unit': 'one row per OUTCOME',
           'correction_carried': ('verified coverage is the matched-protein count, not the '
                                  'queued count; W2 measured the queue figure to overstate '
                                  'GPT coverage by 3.18x')}

    def coverage(df, label):
        q = df['cofold_queued_for_parent'].astype('string').fillna('') == 'True'
        m = df['cofold_target_matches_attribution'].astype('string').fillna('') == 'True'
        no_tgt = q & df['assigned_target'].isna()
        disagree = q & df['assigned_target'].notna() & ~m
        must(int((q & m).sum()) + int(no_tgt.sum()) + int(disagree.sum()) == int(q.sum()),
             'the queued partition does not close for %s' % label)
        # split the disagreements by W2's criterion: is the COFOLDED target one of this
        # publication's own ChEMBL targets?  If so the structure is for the paper's primary
        # target and this outcome is a counter-screen, correctly attributed elsewhere.
        d = df[disagree]
        def _counter(row):
            own = PTS.get(row.chembl_doc) or set()
            cof = {x for x in str(row.cofold_targets or '').split(';') if x}
            return bool(cof & own)
        is_counter = pd.Series([_counter(r) for r in d.itertuples(index=False)],
                               index=d.index) if len(d) else pd.Series([], dtype=bool)
        out = {
            'outcome_rows': int(len(df)),
            'queued_for_parent': int(q.sum()),
            'verified_covered': int((q & m).sum()),
            'verified_covered_pct_of_all_rows': round(100 * int((q & m).sum()) / len(df), 3),
            'queued_but_no_assigned_target': int(no_tgt.sum()),
            'queued_disagreeing': int(disagree.sum()),
            'disagreeing_legitimate_counter_screen': int(is_counter.sum()),
            'disagreeing_candidate_misattribution_NEEDS_A_LOOK': int(
                len(d) - int(is_counter.sum())),
            'queue_overstatement_factor': (round(int(q.sum()) / max(int((q & m).sum()), 1), 2)),
            'verified_pairs': int(df.loc[q & m, 'pair_uid'].nunique()),
            'verified_papers': int(df.loc[q & m, 'paper_id'].nunique()),
            'verified_distinct_targets': int(df.loc[q & m, 'assigned_target'].nunique()),
        }
        print('\n--- %s ---' % label)
        for k, v in out.items():
            print('   %-50s %s' % (k, v))
        return out, (q & m)

    RES['retired_keyword_screen'] = RETIRED_KEYWORD_SCREEN_SENSITIVITY
    RES['gpt'], gm = coverage(g, 'CF-v93-GPT-3K')
    RES['claude'], cm = coverage(c, 'CF-v93-Claude-2K')

    both = pd.concat([g, c], ignore_index=True)
    RES['combined'], bm = coverage(both, 'COMBINED (both engines, all rows)')

    # ---- by VERIFIED TARGET -------------------------------------------------------
    vt = both[pd.concat([gm, cm], ignore_index=True)]
    by_target = (vt.groupby(['assigned_target', 'target_name'])
                 .agg(outcome_rows=('outcome_uid', 'size'),
                      pairs=('pair_uid', 'nunique'),
                      papers=('paper_id', 'nunique'))
                 .sort_values('outcome_rows', ascending=False).reset_index())
    by_target['engines'] = by_target['assigned_target'].map(
        vt.groupby('assigned_target')['_engine'].apply(lambda s: '+'.join(sorted(set(s)))))
    p = os.path.join(D5K, 'w5', 'w5_cofold_coverage_by_verified_target.csv')
    by_target.to_csv(p, index=False)
    print('\nverified targets: %d distinct; wrote %s' % (len(by_target), p))
    print(by_target.head(15).to_string(index=False))
    RES['verified_target_count'] = int(len(by_target))
    RES['verified_targets_top15'] = by_target.head(15).to_dict('records')

    # ---- by REASONING STRATUM (Claude only; GPT has no stratum column) -------------
    cs = c[cm]
    by_strat = (c.assign(_verified=cm)
                .groupby('reasoning_stratum')
                .agg(outcome_rows=('outcome_uid', 'size'),
                     verified_covered=('_verified', 'sum'),
                     queued=('cofold_queued_for_parent',
                             lambda s: int((s.astype('string') == 'True').sum())))
                .reset_index())
    by_strat['verified_pct'] = (100 * by_strat['verified_covered']
                                / by_strat['outcome_rows']).round(3)
    print('\n--- Claude verified coverage by reasoning stratum ---')
    print(by_strat.to_string(index=False))
    RES['claude_by_reasoning_stratum'] = by_strat.to_dict('records')
    p2 = os.path.join(D5K, 'w5', 'w5_cofold_coverage_by_reasoning_stratum.csv')
    by_strat.to_csv(p2, index=False)

    # CALIBRATION OF THE SCREEN AGAINST W2'S ADJUDICATED GPT ANSWER.  This is what makes the
    # Claude number interpretable, and it is the reason the residual is NOT an error count.
    RES['screen_calibration'] = {
        'gpt_screen_counter_screens': int(RES['gpt']['disagreeing_legitimate_counter_screen']),
        'gpt_screen_residual': int(RES['gpt']['disagreeing_candidate_misattribution_NEEDS_A_LOOK']),
        'w2_adjudicated_counter_screens': 1239,
        'w2_adjudicated_genuine_misattributions': 8,
        'screen_sensitivity_vs_w2': round(
            RES['gpt']['disagreeing_legitimate_counter_screen'] / 1239, 3),
        'interpretation': (
            "the screen's residual is an UPPER BOUND, not a count of errors: on the GPT arm it "
            'leaves 82 candidates where W2, by inspecting them, established 8 genuine '
            'mis-attributions (the rest were ChEMBL target-record granularity, e.g. a kinase '
            'curated sometimes as the single protein and sometimes as the cyclin complex). '
            "Claude's 598 is therefore an upper bound that has NOT been adjudicated."),
        'projection_NOT_A_MEASUREMENT': (
            'applying the GPT adjudication ratio (8 of 82) to Claude would suggest of order 60 '
            'genuine mis-attributions, but no Claude row has been inspected and this number '
            'must not be reported as measured'),
        'why_claude_counter_screen_rate_is_low': (
            'GPT 1,165 of 1,247 disagreements (93.4%) are counter-screens; Claude only 63 of '
            '661 (9.5%). This is a property of the QUEUE, not of the extraction: the cofold '
            'manifest was built from the GPT cohort, so a Claude parent enters it only by '
            'coincidence of ligand identity and the cofolded target then frequently belongs to '
            "a different publication's target set entirely."),
    }
    RES['limitation_queued_is_not_built'] = (
        'Every figure here is QUEUED coverage and an upper bound on BUILT coverage. '
        'W2 D10/D14: 3,530 of 3,793 manifest keys are built. Build status lives per cofold '
        'key on the remote machines and is not joined per row.')
    RES['limitation_queue_is_gpt_scoped'] = (
        'The cofold manifest (3,793 rows, md5 d78069b6394e1457a2e9ae11ec310a45) was built '
        'from the GPT cohort. Claude parents enter it only by coincidence of ligand identity, '
        'so Claude coverage is a measure of the QUEUE, not of the Claude extraction.')
    dump('item4_combined_cofold_coverage.json', RES)


if __name__ == '__main__':
    main()
