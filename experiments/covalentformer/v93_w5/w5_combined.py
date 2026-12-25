"""W5 PROPER + ITEM 5 - the provisional combined dataset's availability view.

RULES ENFORCED IN CODE, not in prose:
  * A publication is counted ONCE in headline yield.  The 300 shared publications are
    carried by their ORIGINAL GPT PRIMARY reading.  Claude's reading of those same 300 is
    retained as a separate LINKED record and is excluded from every headline count.  No
    per-paper selection of the richer extraction is performed.
  * Duplicate readings (GPT 149, Claude 75) are retained and linked, never in headline yield.
  * author_stated and objective_met_basis are EXCLUDED from default supervision and RETAINED
    as their own rows/columns.
  * Recorded arithmetic direction (observed_direction) is kept separate from biological
    desirability (desired_direction / objective_met).
  * No modelling split is frozen.  A split-safety key is emitted so shared papers and
    duplicate readings CANNOT cross splits, but no split is assigned.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import (CLAUDE_TABLES, D5K, GPT_TABLES, dump, flag, load_claude_pairs,
                    load_gpt_pairs, must)

RES = {'generated': '2026-12-25', 'dataset': 'CF-v93-Combined5K (PROVISIONAL)',
       'splits_frozen': False}


def load(engine, name):
    if engine == 'gpt':
        return pd.read_parquet(os.path.join(GPT_TABLES, '%s.parquet' % name))
    return pd.read_csv(os.path.join(CLAUDE_TABLES, '%s.csv' % name), low_memory=False)


def s(df, col):
    """NA-safe string view.  Never compare a raw object column to a literal."""
    return df[col].astype('string').fillna('')


def main():
    T = {e: {t: load(e, t) for t in
             ('papers', 'readings', 'pairs', 'episodes', 'outcomes', 'pair_hypotheses',
              'hypotheses')}
         for e in ('gpt', 'claude')}
    must(len(T['gpt']['pairs']) == 91073, 'GPT pairs row count wrong')
    must(len(T['claude']['pairs']) == 66395, 'Claude pairs row count wrong')

    # ---------------- cohort partition -------------------------------------------
    gpt_papers = set(T['gpt']['papers']['paper_id'])
    cla_papers = set(T['claude']['papers']['paper_id'])
    shared = gpt_papers & cla_papers
    print('GPT papers %d | Claude papers %d | shared %d' % (len(gpt_papers), len(cla_papers),
                                                            len(shared)))
    must(len(shared) == 300, 'shared publications are %d, expected 300' % len(shared))
    fresh = cla_papers - gpt_papers
    must(len(fresh) + len(shared) == len(cla_papers), 'Claude partition does not close')
    RES['cohort_partition'] = {'gpt_papers': len(gpt_papers), 'claude_papers': len(cla_papers),
                               'shared_publications': len(shared),
                               'claude_fresh_publications': len(fresh),
                               'union_publications': len(gpt_papers | cla_papers),
                               'rule': ('shared 300 carried by the GPT primary reading; '
                                        "Claude's 300 retained as linked records, excluded "
                                        'from headline yield')}

    # ---------------- row universes ----------------------------------------------
    def primary_passing(e, restrict=None):
        p = T[e]['pairs']
        m = (s(p, 'reading_role') == 'primary') & (s(p, 'checker_status') == 'passed')
        if restrict is not None:
            m = m & p['paper_id'].isin(restrict)
        return p[m].copy()

    gp = primary_passing('gpt')
    cp_fresh = primary_passing('claude', fresh)
    cp_shared = primary_passing('claude', shared)
    print('GPT primary passing pair rows: %d (papers %d)' % (len(gp), gp['paper_id'].nunique()))
    print('Claude FRESH primary passing pair rows: %d (papers %d)'
          % (len(cp_fresh), cp_fresh['paper_id'].nunique()))
    print('Claude SHARED primary passing pair rows (LINKED, not headline): %d (papers %d)'
          % (len(cp_shared), cp_shared['paper_id'].nunique()))
    must(len(gp) > 0 and len(cp_fresh) > 0, 'positive control failed: an arm is empty')

    RES['row_universes'] = {
        'gpt_primary_passing_pairs': len(gp), 'gpt_primary_passing_papers': int(gp['paper_id'].nunique()),
        'claude_fresh_primary_passing_pairs': len(cp_fresh),
        'claude_fresh_primary_passing_papers': int(cp_fresh['paper_id'].nunique()),
        'claude_shared_linked_pairs': len(cp_shared),
        'headline_pair_rows': len(gp) + len(cp_fresh),
        'headline_publications_with_at_least_one_pair_row': int(
            gp['paper_id'].nunique() + cp_fresh['paper_id'].nunique())}

    # TWO publication denominators exist and must not be collapsed (W1 established the same
    # distinction for yield).  A publication can PASS the checker and record no pair at all --
    # a valid zero, not a failure.  The reviewer's 4,886 is the reading-level denominator.
    def pp_readings(e, restrict=None):
        r = T[e]['readings']
        m = (s(r, 'reading_role') == 'primary') & (s(r, 'checker_status') == 'passed')
        if restrict is not None:
            m = m & r['paper_id'].isin(restrict)
        return r[m]

    g_rd = pp_readings('gpt')
    c_rd = pp_readings('claude', fresh)
    RES['publication_denominators'] = {
        'A_publications_with_a_primary_passing_reading': {
            'gpt': int(g_rd['paper_id'].nunique()),
            'claude_fresh': int(c_rd['paper_id'].nunique()),
            'combined': int(g_rd['paper_id'].nunique() + c_rd['paper_id'].nunique())},
        'B_publications_contributing_at_least_one_pair_row': {
            'gpt': int(gp['paper_id'].nunique()),
            'claude_fresh': int(cp_fresh['paper_id'].nunique()),
            'combined': int(gp['paper_id'].nunique() + cp_fresh['paper_id'].nunique())},
        'zero_yield_publications_A_minus_B': {
            'gpt': int(g_rd['paper_id'].nunique() - gp['paper_id'].nunique()),
            'claude_fresh': int(c_rd['paper_id'].nunique() - cp_fresh['paper_id'].nunique())},
        'note': ('A is the eligible-publication denominator and includes valid zero-yield '
                 'papers; B is the denominator for any per-pair availability figure. The '
                 'availability table below reports B, because every other row in it is a '
                 'pair or outcome count.')}
    print('publications with a primary passing READING: gpt %d + claude_fresh %d = %d'
          % (g_rd['paper_id'].nunique(), c_rd['paper_id'].nunique(),
             g_rd['paper_id'].nunique() + c_rd['paper_id'].nunique()))

    # ---------------- component availability, per arm -----------------------------
    def components(e, pairs):
        """Attach objective / hypothesis / strategy / mechanism / constraints per pair row."""
        ep = T[e]['episodes'].set_index('episode_uid')
        ph = T[e]['pair_hypotheses']
        idx = pairs['episode_uid']
        g = lambda c: idx.map(ep[c]) if c in ep.columns else pd.Series('', index=pairs.index)
        out = pd.DataFrame(index=pairs.index)
        out['objective'] = g('objective').astype('string').fillna('').str.strip().ne('')
        out['hypothesis_ep'] = g('hypothesis_text').astype('string').fillna('').str.strip().ne('')
        out['strategy'] = g('strategy').astype('string').fillna('').str.strip().ne('')
        out['n_constraints'] = pd.to_numeric(g('n_constraints'), errors='coerce').fillna(0)
        out['constraints'] = out['n_constraints'] > 0
        out['hyp_assoc'] = pairs['pair_uid'].isin(set(ph['pair_uid']))
        out['mechanism'] = s(pairs, 'mechanism_quote').str.strip().ne('')
        # QUARANTINED, retained.  author_stated is objective_met_basis == 'author_stated' on an
        # OUTCOME, rolled up to the pair (shared300/extract.py:218).  An earlier draft read it
        # off episodes.hypothesis_role and returned 0 for both engines -- a BROKEN MATCH
        # reading as a legitimate empty result.  Positive control below.
        oc = T[e]['outcomes']
        oc = oc[oc['pair_uid'].isin(set(pairs['pair_uid']))]
        as_pairs = set(oc.loc[s(oc, 'objective_met_basis') == 'author_stated', 'pair_uid'])
        must(len(as_pairs) > 0,
             'positive control failed: no %s pair has an author_stated outcome, but the '
             'corpus is known to carry the class' % e)
        out['author_stated'] = pairs['pair_uid'].isin(as_pairs)
        return out

    ROWS = [
        ('publications', 'paper'), ('primary passing readings', 'reading'),
        ('episodes', 'episode'), ('pair rows (raw)', 'pair'),
        ('pairs structural (use_structural)', 'pair'),
        ('pairs quantitative (use_quantitative)', 'pair'),
        ('pairs design-reasoning (use_design_reasoning)', 'pair'),
        ('pairs with an objective', 'pair'),
        ('pairs with a hypothesis association', 'pair'),
        ('pairs with a strategy', 'pair'),
        ('pairs with a mechanism quote', 'pair'),
        ('pairs with >=1 constraint', 'pair'),
        ('pairs quantitative + objective', 'pair'),
        ('pairs quantitative + objective + hypothesis', 'pair'),
        ('pairs quantitative + objective + hypothesis + strategy', 'pair'),
        ('pairs with author_stated [QUARANTINED, retained]', 'pair'),
        ('outcomes with objective_met_basis [QUARANTINED, retained]', 'outcome'),
    ]
    must(len(ROWS) == 17, 'the availability table must have exactly 17 rows, has %d' % len(ROWS))

    def arm_table(e, pairs, label):
        c = components(e, pairs)
        uq = flag(pairs, 'use_quantitative') == 1
        us = flag(pairs, 'use_structural') == 1
        ud = flag(pairs, 'use_design_reasoning') == 1
        oc = T[e]['outcomes']
        oc = oc[oc['pair_uid'].isin(set(pairs['pair_uid']))]
        omb = s(oc, 'objective_met_basis').str.strip().ne('').sum()
        vals = [
            int(pairs['paper_id'].nunique()),
            int(pairs['reading_uid'].nunique()),
            int(pairs['episode_uid'].nunique()),
            len(pairs),
            int(us.sum()), int(uq.sum()), int(ud.sum()),
            int(c['objective'].sum()), int(c['hyp_assoc'].sum()), int(c['strategy'].sum()),
            int(c['mechanism'].sum()), int(c['constraints'].sum()),
            int((uq & c['objective']).sum()),
            int((uq & c['objective'] & c['hyp_assoc']).sum()),
            int((uq & c['objective'] & c['hyp_assoc'] & c['strategy']).sum()),
            int(c['author_stated'].sum()),
            int(omb),
        ]
        print('\n--- %s ---' % label)
        for (n, u), v in zip(ROWS, vals):
            print('   %-56s %8d  [%s]' % (n, v, u))
        return vals, c, uq

    gv, gc, guq = arm_table('gpt', gp, 'CF-v93-GPT-3K (primary passing)')
    cv, cc, cuq = arm_table('claude', cp_fresh, 'CF-v93-Claude-2K FRESH (primary passing)')

    # combined = sum, which is legitimate ONLY because the two populations are disjoint
    # by publication (shared 300 are in the GPT arm only).  Asserted:
    must(len(set(gp['paper_id']) & set(cp_fresh['paper_id'])) == 0,
         'the two headline arms share a publication - headline yield would double-count')
    comb = [a + b for a, b in zip(gv, cv)]

    RES['availability_table'] = [
        {'row': n, 'unit': u, 'gpt': a, 'claude_fresh': b, 'combined': c}
        for (n, u), a, b, c in zip(ROWS, gv, cv, comb)]
    print('\n--- COMBINED (disjoint by publication, asserted) ---')
    for (n, u), v in zip(ROWS, comb):
        print('   %-56s %8d  [%s]' % (n, v, u))

    # ---------------- ITEM 5: the four denominators on the complete cell ----------
    print('\n=== ITEM 5: multiplicity of the complete quantitative-reasoning cell ===')
    cells = {}
    for arm, e, pairs, c, uq in (('gpt', 'gpt', gp, gc, guq),
                                 ('claude_fresh', 'claude', cp_fresh, cc, cuq)):
        m = uq & c['objective'] & c['hyp_assoc'] & c['strategy']
        sel = pairs[m]
        ep = T[e]['episodes'].set_index('episode_uid')
        hyp = sel['episode_uid'].map(ep['hypothesis_text']).astype('string').fillna('')
        # publication-scoped hypothesis text: the SAME sentence in two papers is two texts
        hkey = sel['paper_id'].astype(str) + '\x1f' + hyp.str.strip().str.lower()
        cells[arm] = {
            'pair_rows': int(len(sel)),
            'distinct_episodes': int(sel['episode_uid'].nunique()),
            'distinct_publication_scoped_hypothesis_texts': int(
                hkey[hyp.str.strip() != ''].nunique()),
            'distinct_parent_structure_strings': int(
                s(sel, 'parent_smiles').replace('', pd.NA).dropna().nunique()),
            'distinct_publications': int(sel['paper_id'].nunique()),
        }
        print('   %s: %s' % (arm, cells[arm]))
    tot = {k: cells['gpt'][k] + cells['claude_fresh'][k] for k in cells['gpt']}
    # parent structures and hypothesis texts can RECUR ACROSS ARMS; recount on the union
    gm = guq & gc['objective'] & gc['hyp_assoc'] & gc['strategy']
    cm = cuq & cc['objective'] & cc['hyp_assoc'] & cc['strategy']
    gsel, csel = gp[gm], cp_fresh[cm]
    union_parent = set(s(gsel, 'parent_smiles')) | set(s(csel, 'parent_smiles'))
    union_parent.discard('')
    gep = T['gpt']['episodes'].set_index('episode_uid')
    cep = T['claude']['episodes'].set_index('episode_uid')
    gh = (gsel['paper_id'].astype(str) + '\x1f'
          + gsel['episode_uid'].map(gep['hypothesis_text']).astype('string').fillna('')
          .str.strip().str.lower())
    ch = (csel['paper_id'].astype(str) + '\x1f'
          + csel['episode_uid'].map(cep['hypothesis_text']).astype('string').fillna('')
          .str.strip().str.lower())
    union_hyp = {x for x in set(gh) | set(ch) if not x.endswith('\x1f')}
    combined_cell = {
        'pair_rows': tot['pair_rows'],
        'distinct_episodes': tot['distinct_episodes'],
        'distinct_publication_scoped_hypothesis_texts': len(union_hyp),
        'distinct_parent_structure_strings': len(union_parent),
        'distinct_publications': tot['distinct_publications'],
        'sum_of_arms_parent_strings': tot['distinct_parent_structure_strings'],
        'note': ('episodes and publications are disjoint across arms so they sum; parent '
                 'SMILES and hypothesis texts can recur across arms, so they are counted '
                 'on the UNION and are smaller than the sum of arms')}
    combined_cell['effective_multiplicity_pairs_per_episode'] = round(
        tot['pair_rows'] / max(tot['distinct_episodes'], 1), 3)
    RES['item5_complete_cell'] = {'per_arm': cells, 'combined': combined_cell}
    print('   COMBINED: %s' % combined_cell)

    # ---------------- seven distributions -----------------------------------------
    print('\n=== seven distributions ===')
    allp = pd.concat([gp.assign(_arm='gpt'), cp_fresh.assign(_arm='claude_fresh')],
                     ignore_index=True)
    allo = pd.concat([T['gpt']['outcomes'][T['gpt']['outcomes']['pair_uid'].isin(set(gp['pair_uid']))]
                      .assign(_arm='gpt'),
                      T['claude']['outcomes'][T['claude']['outcomes']['pair_uid']
                                              .isin(set(cp_fresh['pair_uid']))].assign(_arm='claude_fresh')],
                     ignore_index=True)

    def dist(name, series, top=12):
        vc = series.value_counts(dropna=False)
        d = {'n': int(vc.sum()), 'distinct': int(len(vc)),
             'top': {str(k): int(v) for k, v in vc.head(top).items()}}
        print('   %-38s n=%-8d distinct=%-6d top=%s'
              % (name, d['n'], d['distinct'], list(d['top'].items())[:4]))
        return d

    def numdist(name, series):
        x = pd.to_numeric(series, errors='coerce').dropna()
        d = {'n': int(len(x)), 'mean': round(float(x.mean()), 3),
             'median': float(x.median()), 'p90': float(x.quantile(0.9)),
             'max': float(x.max()), 'min': float(x.min())}
        print('   %-38s n=%-8d mean=%-8.3f median=%-6.1f p90=%-6.1f max=%.0f'
              % (name, d['n'], d['mean'], d['median'], d['p90'], d['max']))
        return d

    D = {}
    D['1_pairs_per_publication'] = numdist('1 pairs per publication',
                                           allp.groupby('paper_id').size())
    D['2_outcomes_per_pair'] = numdist('2 outcomes per pair', allo.groupby('pair_uid').size())
    D['3_episodes_per_publication'] = numdist('3 episodes per publication',
                                              allp.groupby('paper_id')['episode_uid'].nunique())
    D['4_pairs_per_episode'] = numdist('4 pairs per episode', allp.groupby('episode_uid').size())
    D['5_relationship_type'] = dist('5 relationship_type', s(allp, 'relationship_type'))
    D['6_recorded_arithmetic_direction'] = dist('6 observed_direction (ARITHMETIC)',
                                                s(allo, 'observed_direction'))
    D['7_endpoint_vocabulary'] = dist('7 endpoint vocabulary', s(allo, 'endpoint'), top=15)
    # kept strictly apart from distribution 6, per the standing constraint
    D['_separate_biological_desirability'] = {
        'desired_direction': dist('  desired_direction (BIOLOGICAL)', s(allo, 'desired_direction')),
        'objective_met': dist('  objective_met (BIOLOGICAL)', s(allo, 'objective_met')),
        'note': ('recorded arithmetic direction is distribution 6 and is NOT combined with '
                 'these; a value going DOWN is not by itself an improvement')}
    RES['seven_distributions'] = D

    # ---------------- split-safety key, WITHOUT freezing a split -------------------
    # Every row that must travel together gets the same group id: a publication read by both
    # engines, and every duplicate reading of it, share one group.
    grp = {}
    for e in ('gpt', 'claude'):
        for pid in set(T[e]['pairs']['paper_id']):
            grp.setdefault(pid, pid)
    RES['split_safety'] = {
        'key': 'paper_id',
        'groups': len(grp),
        'rule': ('group by paper_id across BOTH engines and ALL reading roles; a shared '
                 'publication and every duplicate reading of it fall in one group and '
                 'therefore cannot cross a split'),
        'shared_publication_groups': len(shared),
        'frozen': False}
    print('\nsplit-safety groups: %d (shared-publication groups %d) - NO SPLIT ASSIGNED'
          % (len(grp), len(shared)))

    dump('w5_combined.json', RES)
    rows = pd.DataFrame(RES['availability_table'])
    p = os.path.join(D5K, 'w5', 'w5_availability_table.csv')
    rows.to_csv(p, index=False)
    print('wrote %s' % p)


if __name__ == '__main__':
    main()
