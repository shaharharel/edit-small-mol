#!/usr/bin/env python3
"""FIX 4 impact: every statistic stratified on `enumeration_class`, old field vs contract field.

CONTRACT.md rule 9e makes `pair_basis` the only place the explicit-versus-enumerated distinction
is recorded, with a fixed and total mapping, and says nothing downstream may re-derive it from the
text. `export_review_package.py` re-derived it anyway. On the v9.3 run cohort the re-derivation
disagreed with the contract on 914 of 3,021 pairs (30.3%) across 86 of 100 papers.

This script does not fix anything. It recomputes, side by side, every statistic in the project that
is stratified on `enumeration_class`, so that each is either corrected with a measured number or
declared UNAVAILABLE. It is read-only over the cohorts and the audit tables.

THE 914-NOT-1,604 TRAP. Two independent readers counted 1,604 violations by including the 690
`stated_series` -> `systematically_enumerated` rows. Those are contract-COMPLIANT:
`stated_series` maps to `systematically_enumerated`. The violation count is 914.

Usage:
    python3 experiments/covalentformer/v9_3_1/enumeration_restrat_report.py \
        --out data/v9_3_1/ENUMERATION_RESTRATIFICATION.json
"""
import argparse, collections, csv, glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import integrity as IG                                                        # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'v931_export', os.path.join(HERE, 'export_review_package.py'))
EXP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EXP)


def classes_by_uid(cohort):
    """pair_uid -> (pair_basis, contract class, old derived class) for one cohort. Read-only."""
    files = sorted(glob.glob(os.path.join(cohort, 'workspaces/*/out/*__a.json')))
    IG.require_nonempty(files, 'cohort glob under %s' % cohort)
    out = {}
    for f in files:
        pid = os.path.basename(f).split('__')[0]
        rec = json.load(open(f))
        for ei, ep in enumerate(rec.get('episodes') or []):
            for pj, p in enumerate(ep.get('pair_changes') or []):
                out['%s/e%d/p%d' % (pid, ei, pj)] = (
                    p.get('pair_basis'), EXP.enumeration_class(p),
                    EXP.legacy_derived_enumeration_class(p, ep))
    IG.require_nonempty(out, 'pair classes for %s' % cohort)
    return out


def _rate(num, den):
    return {'n': num, 'd': den, 'pct': (round(100.0 * num / den, 1) if den else None)}


def band_table(rows, cls_of, label_of, weight_of=None):
    """A statistic banded by enumeration class: count, rate and (optionally) design-weighted rate."""
    band = collections.defaultdict(lambda: collections.Counter())
    wts = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        c = cls_of(r)
        band[c][label_of(r)] += 1
        if weight_of:
            wts[c][label_of(r)] += weight_of(r)
    out = {}
    for c in sorted(band):
        tot = sum(band[c].values())
        out[c] = {'n_pairs': tot, 'counts': dict(band[c].most_common())}
        if weight_of:
            wt = sum(wts[c].values())
            out[c]['weighted_pct'] = {k: (round(100.0 * v / wt, 1) if wt else None)
                                      for k, v in sorted(wts[c].items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-cohort', default='data/v9_3_run_cohort')
    ap.add_argument('--v92-cohort', default='data/v9_repr100')
    ap.add_argument('--audit200', default='data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv')
    ap.add_argument('--applicability-sample', default='data/v9_3_applicability/AUDIT_SAMPLE.json')
    ap.add_argument('--pairs-csv', default='data/v9_3_1/export_v93_run_fix45/v9_2_all_pairs.csv',
                    help='the FIXED export, used only to count the contract-gap candidates')
    ap.add_argument('--out', default='data/v9_3_1/ENUMERATION_RESTRATIFICATION.json')
    a = ap.parse_args()

    rep = {'contract_rule': 'CONTRACT.md 9e -- pair_basis is the only record of the '
                            'explicit-vs-enumerated distinction; the mapping is fixed and total; '
                            'nothing downstream re-derives it from the text.',
           'contract_mapping': IG.ENUMERATION_CLASS_BY_PAIR_BASIS,
           'cohorts': {}, 'restratified_statistics': {}, 'unavailable_statistics': {}}

    # ----------------------------------------------------------------- the two cohorts
    run = classes_by_uid(a.run_cohort)
    viol = {u: v for u, v in run.items() if v[0] and v[1] != v[2]}
    comp = {u: v for u, v in run.items() if v[0] and v[1] == v[2]}
    rep['cohorts']['v9_3_run'] = {
        'path': a.run_cohort, 'n_pairs': len(run),
        'n_papers': len({u.split('/')[0] for u in run}),
        'pair_basis_populated': sum(1 for v in run.values() if v[0]),
        'dist_pair_basis': dict(collections.Counter(str(v[0]) for v in run.values()).most_common()),
        'n_contradicting_contract': len(viol),
        'pct_contradicting_contract': round(100.0 * len(viol) / len(run), 1),
        'n_papers_affected': len({u.split('/')[0] for u in viol}),
        'by_direction': dict(collections.Counter(
            '%s: %s -> %s' % (v[0], v[2], v[1]) for v in viol.values()).most_common()),
        'compliant_by_direction': dict(collections.Counter(
            '%s: %s' % (v[0], v[1]) for v in comp.values()).most_common()),
        'trap_note': ('%d compliant stated_series -> systematically_enumerated rows must NOT be '
                      'counted as violations; %d + %d = %d is the wrong figure two readers reached'
                      % (sum(1 for v in comp.values() if v[0] == 'stated_series'), len(viol),
                         sum(1 for v in comp.values() if v[0] == 'stated_series'),
                         len(viol) + sum(1 for v in comp.values() if v[0] == 'stated_series'))),
    }
    v92 = classes_by_uid(a.v92_cohort)
    rep['cohorts']['v9_2_repr100'] = {
        'path': a.v92_cohort, 'n_pairs': len(v92),
        'n_papers': len({u.split('/')[0] for u in v92}),
        'pair_basis_populated': sum(1 for v in v92.values() if v[0]),
        'restratifiable': False,
        'why': ('pair_basis is the field v9.3 ADDS (rule 4e/9e). It is absent on all %d pairs of '
                'this cohort, so the contract class cannot be computed for any of them. Every '
                'statistic stratified on the old derived field for this cohort is UNAVAILABLE and '
                'must not be back-filled from a proxy.' % len(v92)),
    }

    # -------------------------------------------- 1. the exported class distribution (v9.3 run)
    rep['restratified_statistics']['dist_enumeration_class_v9_3_run'] = {
        'consumer': 'manuscript/tables/sup_numbers.json :: dist_enumeration_class',
        'old_derived': dict(collections.Counter(v[2] for v in run.values()).most_common()),
        'new_contract': dict(collections.Counter(v[1] for v in run.values()).most_common()),
    }

    # ------------------------------------------- 2. the 200-pair audit, banded by enumeration
    # SECONDARY ANALYSIS, and it must be labelled as one: the 200 pairs were stratified on the
    # identity-fault PREDICTION, not on enumeration class, so the design weights estimate the
    # population under that design and an enumeration band cuts across it. Reported with the
    # weighted rate as well as the raw one, and with the per-band n, so a thin band is visible.
    if os.path.exists(a.audit200):
        rows = [r for r in csv.DictReader(open(a.audit200)) if r.get('pair_uid') in run]
        joined = len(rows)
        tot = sum(1 for _ in csv.DictReader(open(a.audit200)))
        IG.require_join([r['pair_uid'] for r in csv.DictReader(open(a.audit200))],
                        run.keys(), 'audit200 pair_uid vs run cohort', min_hit_rate=1.0)
        w = lambda r: float(r.get('design_weight') or 0)
        rep['restratified_statistics']['applicability_by_enumeration_v9_3_run'] = {
            'source': a.audit200, 'n_audited_pairs': joined, 'n_audit_rows': tot,
            'design_note': ('the 200-pair audit is stratified on matched/fresh x '
                            'predicted_clean/predicted_faulty, NOT on enumeration class; this '
                            'band is a secondary analysis of that sample'),
            'old_derived': band_table(rows, lambda r: run[r['pair_uid']][2],
                                      lambda r: r['applicability'], w),
            'new_contract': band_table(rows, lambda r: run[r['pair_uid']][1],
                                       lambda r: r['applicability'], w),
        }
        rep['restratified_statistics']['joint_usable_by_enumeration_v9_3_run'] = {
            'source': a.audit200,
            'old_derived': band_table(rows, lambda r: run[r['pair_uid']][2],
                                      lambda r: r['joint_usable'] or 'blank', w),
            'new_contract': band_table(rows, lambda r: run[r['pair_uid']][1],
                                       lambda r: r['joint_usable'] or 'blank', w),
        }
        rep['unavailable_statistics']['firm_applicability_by_enumeration_v9_3_run'] = (
            'The "FIRM" (confidence 4-5) split of E47-bis has no analogue here: '
            'AUDIT_CONSOLIDATED_200.csv records no per-verdict confidence. Unavailable.')

    # ------------------------------- 3. E47-bis, the 98%-applicable / 79%-firm band: UNAVAILABLE
    if os.path.exists(a.applicability_sample):
        smp = json.load(open(a.applicability_sample))
        items = smp.get('items') or []
        in_v92 = sum(1 for i in items if i.get('pair_uid') in v92)
        rep['unavailable_statistics']['e47bis_applicability_bands'] = {
            'claim': ('explicitly_discussed 30/34=88% applicable, 29/34=85% FIRM; '
                      'systematically_enumerated 89/91=98% applicable, 72/91=79% FIRM '
                      '(DATA_GENERATION_AUDIT.md E47-bis)'),
            'status': 'UNAVAILABLE -- cannot be restratified',
            'sample': a.applicability_sample, 'n_items': len(items),
            'n_items_in_v9_2_cohort': in_v92, 'n_items_in_v9_3_run_cohort':
                sum(1 for i in items if i.get('pair_uid') in run),
            'why': ('every item is a v9.2 pilot pair, and the v9.2 cohort records no pair_basis, '
                    'so the contract class does not exist for any of the 125 items. The bands were '
                    'computed on the re-derived field that contradicts the contract on 30.3% of '
                    'pairs where both can be compared. They must be reported as unavailable: '
                    'neither the 98%/79% figures nor any correction of them can be stated for '
                    'this sample. Re-running the audit on the v9.3 run cohort is the only way to '
                    'recover the estimand; back-filling pair_basis from the text would reinstate '
                    'exactly the re-derivation rule 9e forbids.'),
            'band_sizes_as_sampled': dict(collections.Counter(
                i.get('enumeration_class') for i in items).most_common()),
        }

    # --------------------------------- 4. the applicability sampling strata, on the v9.3 export
    # The sampler bins the eligible pool by episode size x enumeration class; the bin populations
    # ARE a statistic stratified on the field, and they decide how many items each band gets.
    for name, cohort, cls_i in (('v9_3_run', run, 1),):
        pool_old = collections.Counter(v[2] for v in cohort.values())
        pool_new = collections.Counter(v[1] for v in cohort.values())
        rep['restratified_statistics']['applicability_sampler_bins_%s' % name] = {
            'consumer': 'experiments/covalentformer/v9_3_1/sample_applicability_audit.py',
            'note': ('bin populations over ALL pairs of the cohort, before the sampler\'s '
                     'eligibility filter; the filter is unchanged by Fix 4'),
            'old_derived': dict(pool_old.most_common()),
            'new_contract': dict(pool_new.most_common()),
            'n_pairs_moving_band': sum(1 for v in cohort.values() if v[0] and v[1] != v[2]),
        }

    # ------------------------------------------------- the contract gap, for workstream D
    # There is no `pair_basis` value for "the change is stated at SERIES level in prose, and the
    # row-to-row mapping is taken from a table". Such a pair has neither a sentence naming both
    # compounds (so not `explicit`) nor a stated common parent (so not `stated_series`), and gets
    # filed as `systematic` -- which the contract documents as a table/naming-convention mapping
    # with no per-pair sentence. Recorded, with a count, NOT fixed here: the contract is
    # workstream D's file.
    rep['contract_gaps_for_workstream_D'] = {
        'gap': ('no pair_basis value covers "change stated at series level in PROSE with the row '
                'mapping taken from a TABLE"; such pairs are filed as `systematic`'),
        'measured_upper_bound': ('pairs recorded as pair_basis=systematic whose own pair_source is '
                                 'prose, i.e. a table-style basis with prose evidence'),
        'owner': 'workstream D (CONTRACT.md); NOT changed by this workstream',
    }
    if os.path.exists(a.pairs_csv):
        pr = list(csv.DictReader(open(a.pairs_csv, newline='', encoding='utf-8')))
        cand = [r for r in pr if r['pair_basis'] == 'systematic' and r['pair_source'] == 'prose']
        rep['contract_gaps_for_workstream_D'].update({
            'n_candidate_pairs': len(cand),
            'n_candidate_papers': len({r['paper_id'] for r in cand}),
            'crosstab_pair_basis_x_pair_source': {
                '%s | %s' % k: v for k, v in sorted(collections.Counter(
                    (r['pair_basis'], r['pair_source']) for r in pr).items(), key=lambda x: str(x))},
        })

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
    c = rep['cohorts']['v9_3_run']
    print('\nv9.3 run: %d pairs, %d contradict the contract (%.1f%%) over %d papers'
          % (c['n_pairs'], c['n_contradicting_contract'], c['pct_contradicting_contract'],
             c['n_papers_affected']))
    for k, v in c['by_direction'].items():
        print('   %-62s %5d' % (k, v))
    print('   TRAP: %s' % c['trap_note'])
    ap_key = 'applicability_by_enumeration_v9_3_run'
    if ap_key in rep['restratified_statistics']:
        r = rep['restratified_statistics'][ap_key]
        for side in ('old_derived', 'new_contract'):
            print('\n applicability band, %s:' % side)
            for band, d in r[side].items():
                n_ok = d['counts'].get('implements_or_tests', 0)
                print('   %-32s %3d pairs, implements_or_tests %3d (%.1f%% raw, %.1f%% weighted)'
                      % (band, d['n_pairs'], n_ok, 100.0 * n_ok / d['n_pairs'],
                         d['weighted_pct'].get('implements_or_tests', 0.0)))
    print('\n UNAVAILABLE: %s' % ', '.join(sorted(rep['unavailable_statistics'])))


if __name__ == '__main__':
    main()
