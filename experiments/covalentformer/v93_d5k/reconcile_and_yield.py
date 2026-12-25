#!/usr/bin/env python3
"""The W1 reconciliation: manifest -> staged -> delivered -> passed/failed/excluded, plus yield.

Every number here is computed from the tables and the manifests, never copied from a note, and
every one is re-runnable by running this file. Definitions are applied IDENTICALLY to both
cohorts; where a cohort cannot supply an input the cell says so rather than borrowing the other
cohort's value.

THE TWO DISTINCTIONS THIS FILE EXISTS TO KEEP
---------------------------------------------
1. A VALID ZERO-YIELD PAPER IS NOT AN EXTRACTION FAILURE. They have been conflated before.

     zero-yield (honest zero): a reading that was DELIVERED and PASSED the checker and recorded
       no design episode, or episodes but no pair. `claude_470/doc_21514` is the verified
       anchor: 0 episodes, 0 pairs, with a paper_note explaining it is a CoMSIA re-analysis of
       70 already-published compounds whose authors designed and made nothing. That is a
       CORRECT extraction of a paper with no design episode.
     extraction failure: a reading that never produced a usable submission -- never staged,
       excluded under a safeguard, or delivered but still carrying checker errors.

   A zero-yield paper belongs in the denominator of "papers read" and contributes 0 to the
   numerator. A failure belongs in neither: it is an unanswered question, not a measured zero.

2. TWO YIELD DENOMINATORS, BOTH REPORTED, NEVER BLENDED.

     yield over ALL ELIGIBLE PUBLICATIONS  = pairs / every paper with a primary passing reading,
       zero-yield papers included. This is what a campaign planner needs: it answers "if I read
       N papers, how many pairs do I get", and it is depressed by papers that contain no design
       episode at all.
     yield over PUBLICATIONS CONTAINING A DESIGN EPISODE = pairs / papers with >= 1 episode.
       This is what an extraction-quality question needs: it answers "when a paper does describe
       design, how much do we get out of it", and it is NOT diluted by papers that had nothing
       to give.

   Reporting one alone misattributes the literature's sparsity to the extractor, or the other
   way round. Blending them produces a number that answers neither question.
"""
import argparse, collections, csv, glob, json, os, datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
PASSING = {'pass', 'passed', 'ok', 'clean'}


def load(p):
    return list(csv.DictReader(open(p, encoding='utf-8'))) if os.path.exists(p) else []


def tables(root):
    """Read a merged reference dir, from parquet if present else csv."""
    out = {}
    for t in ('readings', 'papers', 'episodes', 'pairs', 'outcomes',
              'hypotheses', 'pair_hypotheses'):
        pq = os.path.join(root, 'tables', '%s.parquet' % t)
        cs = os.path.join(root, '%s.csv' % t)
        if os.path.exists(pq):
            import pandas as pd
            out[t] = pd.read_parquet(pq).to_dict('records')
        else:
            out[t] = load(cs)
    return out


def truthy(v):
    return str(v).strip().lower() in {'1', 'true', 't', 'yes', 'y'}


def analyse(T, label):
    """Reading-level status, paper-level yield. Identical code for both engines."""
    R = T['readings']
    status = collections.Counter(str(r.get('checker_status', 'unknown')) for r in R)
    roles = collections.Counter(str(r.get('reading_role', '')) for r in R)

    # ---- the primary passing readings: the population every yield below is over ----
    prim_pass = {r['reading_uid'] for r in R
                 if str(r.get('reading_role')) == 'primary'
                 and str(r.get('checker_status', '')).lower() in PASSING}
    paper_of = {r['reading_uid']: r['paper_id'] for r in R}
    papers_pp = {paper_of[u] for u in prim_pass}

    eps_by_paper = collections.Counter()
    for e in T['episodes']:
        if e.get('reading_uid') in prim_pass:
            eps_by_paper[e['paper_id']] += 1
    pairs_by_paper = collections.Counter()
    for p in T['pairs']:
        if p.get('reading_uid') in prim_pass:
            pairs_by_paper[p['paper_id']] += 1

    n_pairs = sum(pairs_by_paper.values())
    n_eps = sum(eps_by_paper.values())
    papers_with_ep = {p for p in papers_pp if eps_by_paper[p] > 0}
    papers_with_pair = {p for p in papers_pp if pairs_by_paper[p] > 0}

    # ---- zero-yield, split by WHERE the zero happens -------------------------------
    zero_no_episode = papers_pp - papers_with_ep
    zero_ep_no_pair = papers_with_ep - papers_with_pair

    # eligibility views, on primary passing readings only
    views = {}
    for k in ('use_structural', 'use_quantitative', 'use_design_reasoning'):
        rows = [p for p in T['pairs'] if p.get('reading_uid') in prim_pass and truthy(p.get(k))]
        views[k] = dict(pairs=len(rows), papers=len({p['paper_id'] for p in rows}))

    return dict(
        cohort=label,
        readings_total=len(R),
        reading_roles=dict(roles),
        checker_status=dict(status),
        primary_passing_readings=len(prim_pass),
        papers_with_a_primary_passing_reading=len(papers_pp),
        episodes_on_primary_passing=n_eps,
        pairs_on_primary_passing=n_pairs,
        outcomes_total=len(T['outcomes']),
        papers_containing_a_design_episode=len(papers_with_ep),
        papers_containing_at_least_one_pair=len(papers_with_pair),
        zero_yield=dict(
            papers_with_no_design_episode=len(zero_no_episode),
            papers_with_episodes_but_no_pair=len(zero_ep_no_pair),
            total_zero_pair_papers=len(zero_no_episode) + len(zero_ep_no_pair),
            note=('these READ CORRECTLY and produced no pair. They are NOT failures and they '
                  'stay in the all-eligible denominator.')),
        yield_over_ALL_eligible_publications=dict(
            denominator=len(papers_pp),
            pairs_per_paper=round(n_pairs / len(papers_pp), 3) if papers_pp else None,
            episodes_per_paper=round(n_eps / len(papers_pp), 3) if papers_pp else None),
        yield_over_publications_WITH_a_design_episode=dict(
            denominator=len(papers_with_ep),
            pairs_per_paper=round(n_pairs / len(papers_with_ep), 3) if papers_with_ep else None,
            episodes_per_paper=round(n_eps / len(papers_with_ep), 3) if papers_with_ep else None),
        eligibility_views_on_primary_passing=views,
    )


def claude_manifest_reconciliation(cohort):
    """Design -> staged -> delivered, from the assignment manifest's own declared totals."""
    A = json.load(open(os.path.join(cohort, 'ASSIGNMENT_CLAUDE.json'), encoding='utf-8'))
    D = json.load(open(os.path.join(cohort, 'DRAW_CLAUDE_COHORT.json'), encoding='utf-8'))
    sched_by_ws = {s['session']: list(s['papers']) for s in A['sessions']}
    sched = collections.Counter(p for ps in sched_by_ws.values() for p in ps)

    staged_by_ws = collections.defaultdict(set)
    staged = collections.Counter()
    for f in glob.glob(os.path.join(cohort, 'workspaces/*/tasks/*.json')):
        ws, pid = f.split(os.sep)[-3], os.path.basename(f)[:-5]
        staged_by_ws[ws].add(pid); staged[pid] += 1

    delivered = collections.Counter()
    for f in glob.glob(os.path.join(cohort, 'workspaces/*/answers/*.json')):
        if f.endswith('.meta.json'):
            continue
        delivered[os.path.basename(f)[:-5]] += 1

    never_staged = {ws: sorted(set(ps) - staged_by_ws[ws])
                    for ws, ps in sched_by_ws.items() if set(ps) - staged_by_ws[ws]}
    strata = {k: {p['paper_id'] if isinstance(p, dict) else p for p in D[k]}
              for k in ('fresh', 'shared_gpt_double_read', 'shared_remaining')}
    strata['internal_duplicates'] = set(D['internal_duplicates'])

    sg = json.load(open(os.path.join(cohort, 'SAFEGUARD_BLOCKED_PAPERS.json'), encoding='utf-8'))
    excluded = sorted({c['doc_id'] for c in sg.get('cases', [])} - set(delivered))

    def stratum_of(p):
        for k in ('fresh', 'shared_gpt_double_read', 'shared_remaining'):
            if p in strata[k]:
                return 'fresh' if k == 'fresh' else 'shared'
        return 'unknown'

    missing = sorted(p for ps in never_staged.values() for p in ps)
    return dict(
        declared_by_the_manifest=dict(
            readings=A['readings'], distinct_papers=A['distinct_papers'],
            internal_duplicates=A['internal_duplicates'],
            sessions=A['n_sessions'], per_session=A['per_session'],
            sessions_entries_sum_to=sum(sched.values())),
        design_strata=dict(fresh=len(strata['fresh']),
                           shared_gpt_double_read=len(strata['shared_gpt_double_read']),
                           shared_remaining=len(strata['shared_remaining']),
                           shared_total=len(strata['shared_gpt_double_read'] |
                                            strata['shared_remaining']),
                           internal_duplicate_readings=len(strata['internal_duplicates'])),
        staged=dict(packets=sum(staged.values()), distinct_papers=len(staged),
                    papers_staged_twice=sum(1 for v in staged.values() if v == 2),
                    papers_staged_3plus=sum(1 for v in staged.values() if v > 2)),
        delivered=dict(submissions=sum(delivered.values()),
                       distinct_papers=len(delivered),
                       papers_delivered_twice=sum(1 for v in delivered.values() if v == 2)),
        departures_from_design=dict(
            never_staged=dict(count=len(missing), by_workspace=never_staged,
                              strata={p: stratum_of(p) for p in missing}),
            excluded_no_submission=dict(count=len(excluded), papers=excluded,
                                        strata={p: stratum_of(p) for p in excluded}),
            arithmetic=('%d scheduled - %d never staged = %d staged; '
                        '- %d excluded = %d deliverable'
                        % (A['readings'], len(missing), sum(staged.values()),
                           len(excluded), sum(staged.values()) - len(excluded))),
            deliverable=sum(staged.values()) - len(excluded),
            delivered_against_deliverable='%d / %d' % (
                sum(delivered.values()), sum(staged.values()) - len(excluded))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--claude-ref', default='data/v93_claude2k_ingest/reference')
    ap.add_argument('--gpt-ref', default='data/v93_production_reference')
    ap.add_argument('--cohort', default='data/v93_claude_cohort')
    ap.add_argument('--out', default='data/v93_d5k/W1_RECONCILIATION_AND_YIELD.json')
    a = ap.parse_args()

    rep = dict(
        generated=datetime.datetime.now().isoformat(timespec='seconds'),
        command='python experiments/covalentformer/v93_d5k/reconcile_and_yield.py',
        dataset_names=dict(
            CF_v93_GPT_3K='the external GPT cohort, authoritative corpus',
            CF_v93_Claude_2K="this campaign's fresh Claude cohort",
            CF_v93_Shared300='the 300 shared publications',
            CF_v93_Combined5K='PROVISIONAL combined dataset'),
        manifest_reconciliation_CF_v93_Claude_2K=claude_manifest_reconciliation(a.cohort),
        yield_CF_v93_Claude_2K=analyse(tables(a.claude_ref), 'CF-v93-Claude-2K'),
        yield_CF_v93_GPT_3K=analyse(tables(a.gpt_ref), 'CF-v93-GPT-3K'),
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, 'w'), indent=1)

    m = rep['manifest_reconciliation_CF_v93_Claude_2K']
    print('=== CF-v93-Claude-2K manifest reconciliation ===')
    print('  ' + m['departures_from_design']['arithmetic'])
    print('  delivered / deliverable: ' + m['departures_from_design']['delivered_against_deliverable'])
    for k in ('yield_CF_v93_Claude_2K', 'yield_CF_v93_GPT_3K'):
        y = rep[k]
        print()
        print('=== %s ===' % y['cohort'])
        print('  readings %d  (%s)' % (y['readings_total'], y['checker_status']))
        print('  primary passing readings           %d' % y['primary_passing_readings'])
        print('  papers w/ a primary passing reading %d' % y['papers_with_a_primary_passing_reading'])
        print('  papers containing a design episode %d' % y['papers_containing_a_design_episode'])
        print('  ZERO-YIELD: no episode %d | episodes but no pair %d'
              % (y['zero_yield']['papers_with_no_design_episode'],
                 y['zero_yield']['papers_with_episodes_but_no_pair']))
        print('  pairs %d | episodes %d | outcomes %d'
              % (y['pairs_on_primary_passing'], y['episodes_on_primary_passing'],
                 y['outcomes_total']))
        print('  yield / ALL eligible pubs      %s pairs per paper (n=%d)'
              % (y['yield_over_ALL_eligible_publications']['pairs_per_paper'],
                 y['yield_over_ALL_eligible_publications']['denominator']))
        print('  yield / pubs WITH an episode   %s pairs per paper (n=%d)'
              % (y['yield_over_publications_WITH_a_design_episode']['pairs_per_paper'],
                 y['yield_over_publications_WITH_a_design_episode']['denominator']))
        print('  views: %s' % {k2: v['pairs'] for k2, v in
                               y['eligibility_views_on_primary_passing'].items()})
    print()
    print('-> %s' % a.out)


if __name__ == '__main__':
    main()
