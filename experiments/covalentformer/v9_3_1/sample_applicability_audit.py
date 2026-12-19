#!/usr/bin/env python3
"""Sample the bounded pair-level hypothesis-APPLICABILITY audit (v9.3 decisive experiment).

The question is NOT whether a pair has its own hypothesis (uniqueness) but whether the episode's
hypothesis APPLIES to this modification. One hypothesis legitimately motivating many designs is the
intended modelling task, so singleton-ness is irrelevant here.

Stratified by episode size (how many pairs share the hypothesis) x enumeration class, because the
worry is specifically that applicability decays as an episode grows. Reported per pair AND per
parent-episode combination, since pairs within one parent-episode are not independent.
"""
import argparse, collections, csv, json, random

PRO = {'design_motivation', 'prior_knowledge_applied'}
SIZE_BINS = [(1, 1, 'single'), (2, 3, 'small'), (4, 10, 'medium'), (11, 30, 'large'),
             (31, 10**9, 'xlarge')]


def t(r, k): return (r.get(k) or '').strip()


def size_bin(n):
    for lo, hi, lab in SIZE_BINS:
        if lo <= n <= hi: return lab
    return 'xlarge'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--seed', type=int, default=20261219)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.pairs_csv)))

    pool = [r for r in rows
            if t(r, 'hypothesis_text') and t(r, 'parent_smiles') and t(r, 'product_smiles')
            and t(r, 'hypothesis_role') in PRO
            and t(r, 'direction_basis') == 'explicit_design_progression'
            and t(r, 'synthesis_status') != 'proposed']
    ep_size = collections.Counter((t(r, 'paper_id'), t(r, 'episode_id')) for r in pool)
    eps = set(ep_size)
    pe = {(t(r, 'paper_id'), t(r, 'episode_id'), t(r, 'parent_label')) for r in pool}
    print('candidate pool: %d pairs | %d episodes | %d parent-episode combinations'
          % (len(pool), len(eps), len(pe)))

    strata = collections.defaultdict(list)
    for r in pool:
        k = (size_bin(ep_size[(t(r, 'paper_id'), t(r, 'episode_id'))]),
             t(r, 'enumeration_class') or 'unclear')
        strata[k].append(r)
    print('\n%-10s %-26s %7s' % ('ep size', 'enumeration', 'pairs'))
    for k in sorted(strata): print('%-10s %-26s %7d' % (k[0], k[1], len(strata[k])))

    # proportional-with-a-floor: every stratum that exists gets at least 6, so applicability can be
    # compared ACROSS episode sizes -- which is the whole point. A stratum smaller than the floor is
    # taken whole.
    rng = random.Random(a.seed)
    floor, sel = 6, []
    for k in sorted(strata):
        want = max(floor, round(a.n * len(strata[k]) / len(pool)))
        take = min(want, len(strata[k]))
        chosen = rng.sample(strata[k], take)
        for r in chosen:
            n_ep = ep_size[(t(r, 'paper_id'), t(r, 'episode_id'))]
            sel.append({
                'item_id': 'A%03d' % (len(sel) + 1),
                'pair_uid': t(r, 'pair_uid'), 'paper_id': t(r, 'paper_id'),
                'episode_id': t(r, 'episode_id'),
                'episode_size': n_ep, 'episode_size_bin': k[0], 'enumeration_class': k[1],
                'parent_episode': '%s|%s|%s' % (t(r, 'paper_id'), t(r, 'episode_id'),
                                                t(r, 'parent_label')),
                'p_include': take / len(strata[k]),
                'weight': len(strata[k]) / take,
                'parent_label': t(r, 'parent_label'), 'product_label': t(r, 'product_label'),
                'parent_smiles': t(r, 'parent_smiles'), 'product_smiles': t(r, 'product_smiles'),
                'objective_text': t(r, 'objective_text'),
                'hypothesis_text': t(r, 'hypothesis_text'),
                'hypothesis_quote': t(r, 'hypothesis_quote'),
                'strategy_text': t(r, 'strategy_text'),
                'change_quote': t(r, 'change_quote'),
                'mechanism_quote': t(r, 'mechanism_quote'),
                'hypothesis_role': t(r, 'hypothesis_role'),
                'endpoints': t(r, 'endpoints'), 'values_before': t(r, 'values_before'),
                'values_after': t(r, 'values_after'), 'units': t(r, 'units'),
                'observed_direction': t(r, 'observed_direction'),
                'objective_met': t(r, 'objective_met'),
                'doi': t(r, 'doi'),
            })
    rng.shuffle(sel)
    json.dump({'seed': a.seed, 'n': len(sel),
               'pool': {'pairs': len(pool), 'episodes': len(eps), 'parent_episodes': len(pe)},
               'pool_definition':
                   'hypothesis_text non-empty AND both structures resolved AND hypothesis_role in '
                   '{design_motivation, prior_knowledge_applied} (prospective, excludes '
                   'post_hoc_explanation and background_only) AND '
                   'direction_basis == explicit_design_progression AND synthesis_status != proposed',
               'strata': {'%s|%s' % k: len(v) for k, v in sorted(strata.items())},
               'items': sel}, open(a.out, 'w'), indent=1)
    print('\ndrew %d items over %d strata -> %s' % (len(sel), len(strata), a.out))
    bysz = collections.Counter(s['episode_size_bin'] for s in sel)
    byen = collections.Counter(s['enumeration_class'] for s in sel)
    print('  by episode size: %s' % dict(bysz))
    print('  by enumeration:  %s' % dict(byen))
    print('  distinct parent-episode combinations in sample: %d'
          % len({s['parent_episode'] for s in sel}))


if __name__ == '__main__':
    main()
