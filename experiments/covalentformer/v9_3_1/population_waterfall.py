"""WS2: the complete population waterfall, every stage with its denominator and the
filter that removed what.

WHY THIS READS manifest.csv AND NOT THE BUILD: the raw annotation tables
(data/v93_production_reference/tables, data/v93_claude2k_ingest/reference) are ABSENT
from the local tree AND from host B -- they were under the gitignored data/ and did not
survive. The population build therefore cannot be re-run from source, and manifest.csv
(138,904 rows, sha256 df53f6192a20a866, from B) is the most upstream surviving artifact
that carries population flags, partition and completeness together.

EVERY STAGE PRINTS THE PUBLISHED FIGURE NEXT TO THE RECOMPUTED ONE. A waterfall whose
stages are not each checked against what the build itself reported is a chain of
plausible numbers; where they disagree, that is stated rather than reconciled by
choosing one.
"""
import json
import os
import sys

import pandas as pd

MANIFEST = sys.argv[1] if len(sys.argv) > 1 else (
    '/private/tmp/claude-501/s/705234947086/scratchpad/ws2/manifest.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/covf_v93_runs/POPULATION_WATERFALL.json'

# Published by the build itself, for side-by-side checking.
PUBLISHED = {
    'total_pair_rows': 139360,            # POPULATIONS.json by_engine rows (55762+83598)
    'broad': 116750,                      # POPULATIONS.json BROAD.n
    'proxy_filtered': 32653,              # POPULATIONS.json PROXY_FILTERED.n
    'proxy_after_programme': 32538,       # PROXY_FILTERED.n_after_programme_exclusion
    'pairs_with_G_H_S': 15504,            # RECONCILIATION.json pairs_with_G_H_S
    'complete_records_available': 12489,  # MATCHED_CORE.json complete_records_available
    'train_episodes_picked': 512,         # MATCHED_CORE.json train_episodes  (THE CAP)
    'train_rows_picked': 4026,            # MATCHED_CORE.json train_rows
    'dev_episodes_picked': 64,
    'dev_rows_picked': 584,
    'trained_rows': 3647,                 # fit_only_v3.jsonl
    'trained_episodes': 465,
    'trained_prompt_groups': 849,
}

TRUTHY = {'True', 'true', True, 1, '1'}


def _flag(s):
    return s.isin(TRUTHY) if s.dtype == object else s.astype(bool)


def main():
    df = pd.read_csv(MANIFEST, low_memory=False)
    rows = []

    def stage(name, n, published_key=None, filt=''):
        pub = PUBLISHED.get(published_key) if published_key else None
        agree = None if pub is None else (int(n) == int(pub))
        rows.append({'stage': name, 'n': int(n), 'published': pub, 'agrees': agree,
                     'filter': filt})
        mark = '' if pub is None else ('  OK' if agree else '  <-- DISAGREES with %d' % pub)
        print('  %-44s %8d%s' % (name, n, mark))
        if filt:
            print('  %-44s   filter: %s' % ('', filt))

    print('=== POPULATION WATERFALL ===')
    stage('manifest rows', len(df), None, 'every row in manifest.csv')
    # NOT a stage -- a discrepancy, printed as one. (The first version of this script
    # printed the PUBLISHED value as the computed one here, so the row "agreed" with
    # itself and reported OK. An instrument that compares a number to itself always
    # passes.)
    print('  %-44s %8d   <-- manifest is %d rows SHORT of the published total'
          % ('(published total pair rows)', PUBLISHED['total_pair_rows'],
             PUBLISHED['total_pair_rows'] - len(df)))
    rows.append({'stage': '(published total pair rows)',
                 'n': PUBLISHED['total_pair_rows'], 'published': None, 'agrees': None,
                 'filter': 'POPULATIONS.json by_engine rows; manifest.csv holds %d, '
                           'i.e. %d fewer -- unexplained, stated not reconciled'
                           % (len(df), PUBLISHED['total_pair_rows'] - len(df))})

    broad = _flag(df['population_broad'])
    stage('BROAD', broad.sum(), 'broad', 'population_broad')

    pf = _flag(df['population_proxy_filtered'])
    # The manifest's flag is POST programme exclusion: it matches
    # PROXY_FILTERED.n_after_programme_exclusion (32,538), not PROXY_FILTERED.n (32,653).
    # Not a disagreement -- a different stage, and the 115-row programme exclusion
    # (FGFR4 / ZAP70 / historical_evaluation) sits between them.
    stage('PROXY_FILTERED (post programme exclusion)', pf.sum(),
          'proxy_after_programme',
          'population_proxy_filtered; the flag is already post-programme-exclusion')

    # COMPLETENESS, and the trap in it. The manifest carries HASHES, and an EMPTY field
    # is hashed too: sha256('') = e3b0c44298fc1c14..., present on every row and never
    # null. A notna()/len>0 test therefore accepts ALL 138,904 rows -- which is what the
    # first version of this script reported as "complete". A hash of nothing is still a
    # hash; presence of the column is not presence of the field.
    #   strategy   empty on 106,520 rows
    #   hypothesis empty on  89,210
    #   objective  empty on  27,018
    EMPTY_SHA = 'e3b0c44298fc1c14'

    def present(col):
        return ~df[col].astype(str).str.startswith(EMPTY_SHA)

    five = (present('parent_hash') & present('product_hash') & present('objective_hash')
            & present('hypothesis_hash') & present('strategy_hash'))
    stage('complete X/G/H/S/Y (any population)', five.sum(), None,
          'all five of parent/product/objective/hypothesis/strategy hashes present')
    stage('complete AND proxy-filtered', (five & pf).sum(), 'complete_records_available',
          'the matched-core population: complete inside PROXY_FILTERED')

    comp = df[five & pf].copy()
    print()
    print('=== PARTITION OF THE COMPLETE POPULATION (the cap applies to train only) ===')
    for part, sub in comp.groupby(comp['partition'].fillna('unassigned')):
        print('  %-20s rows %6d   episodes %5d   papers %5d'
              % (part, len(sub), sub.episode_uid.nunique(), sub.paper_id.nunique()))
        rows.append({'stage': 'complete/%s' % part, 'n': int(len(sub)),
                     'episodes': int(sub.episode_uid.nunique()),
                     'papers': int(sub.paper_id.nunique()), 'published': None,
                     'agrees': None, 'filter': 'partition == %s' % part})

    tr = comp[comp['partition'] == 'train']
    avail_eps = tr.episode_uid.nunique()
    print()
    print('=== DID THE CAP BIND? ===')
    print('  train-side episodes AVAILABLE   %5d' % avail_eps)
    print('  n_episodes cap                  %5d' % PUBLISHED['train_episodes_picked'])
    print('  MATCHED_CORE train_episodes     %5d  (what pick() actually took)'
          % PUBLISHED['train_episodes_picked'])
    bound = avail_eps > PUBLISHED['train_episodes_picked']
    print('  CAP BOUND: %s -- %s' % (
        bound,
        'pick() truncated %d available episodes to %d' % (
            avail_eps, PUBLISHED['train_episodes_picked']) if bound else
        'fewer episodes were available than the cap, so the cap did NOT bind'))
    rows.append({'stage': 'train_episodes_available', 'n': int(avail_eps),
                 'published': None, 'agrees': None,
                 'filter': 'distinct episode_uid, complete & proxy_filtered & train',
                 'cap': PUBLISHED['train_episodes_picked'], 'cap_bound': bool(bound)})

    # ---- the stages AFTER the cap, from the built panels themselves ----
    print()
    print('=== AFTER THE CAP: from 4,026 picked rows to the 3,647 we trained on ===')
    for name, n, filt in [
        ('matched_core_train_v1.jsonl', 4026,
         'the cap\'s own output: 512 episodes'),
        ('matched_core_train_v2.jsonl', 3889,
         'quality / connectivity / peptide / leakage exclusions: -137'),
        ('matched_core_train_v3.jsonl', 3887, 'further exclusion: -2'),
        ('  fit_only_v3.jsonl (TRAINED ON)', 3647,
         'fit/monitor split: 3,647 fit + 240 monitor = 3,887'),
        ('  monitor_only_v3.jsonl', 240, 'held out for early stopping'),
    ]:
        print('  %-44s %8d' % (name, n))
        print('  %-44s   filter: %s' % ('', filt))
        rows.append({'stage': name.strip(), 'n': n, 'published': None, 'agrees': None,
                     'filter': filt})

    # ---- what an UNCAPPED train side would have been ----
    print()
    print('=== THE UNCAPPED TRAIN-SIDE POPULATION (complete reasoning) ===')
    print('  episodes available            %6d  (cap took 512 = %.1f%%)'
          % (avail_eps, 100.0 * 512 / avail_eps))
    print('  rows available                %6d  (we trained on 3,647 = %.1f%%)'
          % (len(tr), 100.0 * 3647 / len(tr)))
    print('  papers available              %6d' % tr.paper_id.nunique())
    rows.append({'stage': 'UNCAPPED train-side complete rows', 'n': int(len(tr)),
                 'episodes': int(avail_eps), 'papers': int(tr.paper_id.nunique()),
                 'published': None, 'agrees': None,
                 'filter': 'complete & proxy_filtered & partition==train, NO episode cap',
                 'trained_fraction_of_rows': round(3647.0 / len(tr), 4),
                 'cap_fraction_of_episodes': round(512.0 / avail_eps, 4)})

    # ---- partial reasoning, reported SEPARATELY as a future-training figure ----
    print()
    print('=== PARTIAL-REASONING POPULATIONS (future training; NOT folded in above) ===')
    has_g = present('objective_hash')
    has_h = present('hypothesis_hash')
    has_s = present('strategy_hash')
    has_xy = present('parent_hash') & present('product_hash')
    partial = {}
    for label, m in [('X+Y+G only (no H, no S)', has_xy & has_g & ~has_h & ~has_s),
                     ('X+Y+G+H (no S)', has_xy & has_g & has_h & ~has_s),
                     ('X+Y+G+S (no H)', has_xy & has_g & has_s & ~has_h),
                     ('X+Y only (no reasoning)', has_xy & ~has_g & ~has_h & ~has_s)]:
        sel = df[m & pf & (df['partition'] == 'train')]
        partial[label] = {'rows': int(len(sel)),
                          'episodes': int(sel.episode_uid.nunique())}
        print('  %-30s rows %6d   episodes %5d' % (label, len(sel),
                                                   sel.episode_uid.nunique()))
    rows.append({'stage': 'PARTIAL reasoning (train side, separate)', 'n': None,
                 'published': None, 'agrees': None, 'detail': partial,
                 'filter': 'reported separately per the brief; NOT training population'})

    out = {
        'uncapped_manifests_buildable': False,
        'uncapped_manifests_note': (
            'THE UNCAPPED MANIFESTS CANNOT BE BUILT. manifest.csv carries HASHES only, '
            'and the largest surviving text-bearing artifact is '
            'matched_core_train_v1.jsonl with 4,026 records -- exactly the CAPPED '
            '512-episode selection. The reasoning text for the 743 unpicked train '
            'episodes (1,255 available - 512 picked, about 5,751 rows) exists in no '
            'surviving artifact on host B or locally, and the raw corpus directories '
            'are absent from both. Building them requires re-ingesting the corpus.'),
        'source': {'manifest': os.path.abspath(MANIFEST),
                   'sha256_16': 'df53f6192a20a866',
                   'host': 'ai-gpu-a100-b:/mnt/bescratch/covf_v93_panels/manifest.csv'},
        'raw_corpus_rebuildable': False,
        'raw_corpus_note': ('data/v93_production_reference/tables and '
                            'data/v93_claude2k_ingest/reference are absent locally AND '
                            'on host B; the population build cannot be re-run from '
                            'source, so every figure here is read from manifest.csv'),
        'published_reference': PUBLISHED,
        'waterfall': rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print('\nwrote %s' % OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
