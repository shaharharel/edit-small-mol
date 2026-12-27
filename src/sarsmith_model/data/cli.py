"""Build every panel artifact under ``data/covf_v93_panels/``.

    conda activate quris
    python -m sarsmith_model.data.cli            # everything
    python -m sarsmith_model.data.cli --fast     # skip the fanout/token pass

Artifacts, one canonical path each:

    RECONCILIATION.json      every handoff target recomputed, with its delta and cause
    LOAD_DIAGNOSTICS.json    input hashes, enum surprises, join match rates, null discipline
    QUARANTINE.json          the 31 proposed corrections resolved to excluded records
    POPULATIONS.json         BROAD / PROXY_FILTERED / AUDITED with every exclusion count
    DISCLOSURE_CALIBRATION.json  the leakage proxy measured against the W4 panel labels
    SPLITS.json              provisional 75/10/15, closures, overlap measurements
    manifest.csv             one row per headline pair row (the compact manifest)
    MATCHED_CORE.json        the identical X/G/H/S/Y subset for M1/M2/M3 + dev examples
    OVERFIT_RECORDS.json     8-16 short unambiguous training-only records
    DEV_QUERIES.json         8-16 exact matched dev queries with reference sets
    DEV_QUERY_INPUTS.json    inputs-only projection of the above, hash-stamped
    FANOUT.json              the pre-training one-to-many report
    INSPECTION_SAMPLE.json   the 12 records read by hand
    PANEL_MANIFEST.json      the index: inputs, hashes, counts, every artifact
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict

# The GOVERNING assignment, verified BY HASH inside load_historical -- never by path. The
# in-tree SPLIT_ASSIGNMENT.json is the RE-RUN artifact and differs in 35.7% of publications
# while carrying the same seed and the same marginals, so the two cannot be told apart by shape.
GOVERNING_ASSIGNMENT = 'data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json'

import pandas as pd

from . import loader, manifest as manifest_mod, panels, splits as splits_mod
from .loader import OUT_DIR, ROOT, write_json


def _git_rev() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return 'unknown'


def _records_for_fanout(ann: pd.DataFrame, mask):
    # The GOVERNING assignment, verified BY HASH (committed 2026-12-27). A population that
    # touches historical test, validation or absent is REFUSED here rather than built and
    # audited afterwards -- the 9,271-row panel was built and verified under the assignment
    # live at the time, and what was missing was a mechanism, not care.
    #
    # To rebuild a KNOWN-EXPOSED population deliberately -- base-owner preserved the unsafe
    # panel precisely so the comparison against what the stopped arms consumed stays possible
    # -- pass --allow-exposed, which states the reason instead of silencing the check.
    if getattr(a, 'allow_exposed', False):
        return panels.to_records(ann, mask, unaudited_reason=a.allow_exposed)
    return panels.to_records(ann, mask, historical_assignment=GOVERNING_ASSIGNMENT)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true',
                    help='skip the fanout report and token percentiles')
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--allow-exposed', default=None, metavar='REASON',
                    help='rebuild a KNOWN-EXPOSED population, stating why. Takes a REASON '
                         'string rather than being a bare flag, so the exposure is recorded '
                         'at the point of the decision instead of silencing the check. The '
                         'unsafe panel is preserved deliberately -- the comparison against '
                         'what the stopped arms consumed needs it -- so this path must exist, '
                         'but it must never be reachable by omission.')
    # THE CAP IS NOW REACHABLE FROM THE COMMAND LINE.
    #
    # CONFIG_CONTRACT['max_train_episodes'] = 512 existed while this function called
    # matched_core(...) with NO n_episodes, so the function default did the work and the
    # contract key could not change the build -- a claim with no mechanism. Verified by
    # mechanism rather than by reading the key: the parameter binds (n_episodes 50 gives
    # 50 episodes and 150 rows, 10 gives 10 and 30) and no call site passed it (checked
    # with ast, not grep, because a grep that finds nothing proves only that the string is
    # absent from the files searched).
    #
    # 0 means UNCAPPED and is passed as a number larger than any possible episode count,
    # because matched_core slices `order[:k]` and None would raise. The built figure is
    # echoed next to the requested one, so "uncapped" is a measured outcome in the report
    # rather than an assertion in a flag.
    ap.add_argument('--quarantine-fallback', default=None,
                    help='path to a quarantine fallback built by '
                         'scripts/ops/quarantine_fallback.py. Use ONLY when '
                         'data/v93_d5k/PROPOSED_CORRECTIONS.jsonl is absent. The report '
                         'records it as a named substitution; it is never a silent '
                         'reconstruction of the missing input.')
    ap.add_argument('--max-train-episodes', type=int,
                    default=panels.CONFIG_CONTRACT['max_train_episodes'],
                    help='cap TRAIN episodes in the matched core; 0 = uncapped. The '
                         'default is the config contract value, which until now could not '
                         'reach the build at all.')
    args = ap.parse_args(argv)
    out = args.out
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    written: Dict[str, str] = {}

    def w(name, obj):
        p = write_json(os.path.join(out, name), obj)
        written[name] = os.path.relpath(p, ROOT)
        print('wrote %s' % written[name])
        return p

    print('=' * 78)
    print('CF-v93 panels | git %s' % _git_rev())
    print('=' * 78)
    corpus = loader.load_corpus()

    print('\n=== RECONCILIATION (recomputed; targets never forced) ===')
    recon = loader.reconcile(corpus)
    w('RECONCILIATION.json', recon)

    w('LOAD_DIAGNOSTICS.json', {
        'inputs': corpus.inputs,
        'cohort_partition': {
            'gpt_papers': len(corpus.gpt_papers),
            'claude_papers': len(corpus.fresh_claude_papers) + len(corpus.shared_papers),
            'shared_publications': len(corpus.shared_papers),
            'claude_fresh_publications': len(corpus.fresh_claude_papers),
            'rule': ('the 300 shared publications are carried by their ORIGINAL GPT '
                     'PRIMARY reading; Claude\'s reading of the same papers is retained '
                     'as a linked record and excluded from every headline count')},
        'enum_diagnostics': corpus.enum_diagnostics,
        'join_diagnostics': corpus.join_diagnostics,
        'null_discipline': {
            'all_clean': all(d['clean'] for d in corpus.null_diagnostics),
            'violations': [d for d in corpus.null_diagnostics if not d['clean']],
            'claim_tested': ('W5 measured true NULL only -- zero empty strings, zero '
                             'whitespace-only -- in both engines; asserted here, not trusted')},
    })

    print('\n=== QUARANTINE ===')
    if args.quarantine_fallback:
        # THE NAMED SUBSTITUTION. PROPOSED_CORRECTIONS.jsonl is absent and cannot be
        # reconstructed: the surviving QUARANTINE.json is the RESOLVED artifact, it no
        # longer carries the `applied` field load_quarantine's guard checks, and feeding
        # its resolved_pairs back would hand the stage its own prior answer.
        #
        # So this does not call load_quarantine at all. It loads a fallback built by
        # scripts/ops/quarantine_fallback.py and says so in the report, rather than
        # synthesising an input and letting the normal path believe it recomputed one.
        # The downstream contract is two keys (panels.py:598-604): per-engine pair_uids,
        # and papers quarantined in both engines.
        _fb = json.load(open(args.quarantine_fallback))
        q = {'quarantined_pair_uids': {e: list(v) for e, v in
                                       (_fb.get('excluded_pair_uids') or {}).items()},
             'quarantined_papers_both_engines': list(_fb.get('excluded_publications') or []),
             'records': _fb.get('structural_records'),
             'IS_A_NAMED_SUBSTITUTION': True,
             'fallback_mode': _fb.get('mode'),
             'fallback_source': args.quarantine_fallback,
             'fallback_controls': _fb.get('controls')}
        for _e in ('gpt', 'claude'):
            q['quarantined_pair_uids'].setdefault(_e, [])
        print('   QUARANTINE FALLBACK (%s): pairs gpt=%d claude=%d; publications=%d'
              % (q['fallback_mode'], len(q['quarantined_pair_uids']['gpt']),
                 len(q['quarantined_pair_uids']['claude']),
                 len(q['quarantined_papers_both_engines'])))
    else:
        q = panels.load_quarantine(corpus)
    if not args.quarantine_fallback:
        print('   %d corrections, %d identity/structural; pairs quarantined gpt=%d claude=%d; '
          'papers=%d' % (q['n_records'], q['n_identity_or_structural'],
                         len(q['quarantined_pair_uids']['gpt']),
                         len(q['quarantined_pair_uids']['claude']),
                         len(q['quarantined_papers_both_engines'])))
    w('QUARANTINE.json', q)

    ann = panels.annotate(corpus, q)
    pops = panels.build_populations(ann)

    print('\n=== disclosure proxy vs the adjudicated W4 labels ===')
    cal = panels.calibrate_disclosure_proxy(ann)
    for k, v in cal.items():
        if isinstance(v, dict) and 'sensitivity' in v:
            print('   %-44s sens=%-6s spec=%-6s panel+=%s'
                  % (k, v['sensitivity'], v['specificity'], v['panel_positive_rate']))
    w('DISCLOSURE_CALIBRATION.json', cal)
    pops.report['disclosure_proxy_calibration'] = cal
    w('POPULATIONS.json', pops.report)

    print('\n=== SPLITS (closures recomputed on D5K BEFORE sampling) ===')
    sp = splits_mod.build_splits(ann, corpus)
    ann = sp['ann']
    # the held-out programme rows left the frame; every mask must follow it
    pops_full, pops = pops, panels.restrict(pops, ann.index)
    pops.report['held_out_programme_rows_removed_after_population_build'] = int(
        len(pops_full.broad) - len(pops.broad))
    pops.report['PROXY_FILTERED']['n_after_programme_exclusion'] = int(
        pops.proxy_filtered.sum())
    w('POPULATIONS.json', pops.report)
    w('SPLITS.json', dict(sp['report'], assignment_size=len(sp['assignment'])))
    write_json(os.path.join(out, 'SPLIT_ASSIGNMENT.json'),
               {'status': 'PROVISIONAL', 'seed': splits_mod.SEED,
                'assignment': sp['assignment'], 'forced_reservations': sp['forced']})
    written['SPLIT_ASSIGNMENT.json'] = 'data/covf_v93_panels/SPLIT_ASSIGNMENT.json'
    print('wrote data/covf_v93_panels/SPLIT_ASSIGNMENT.json')

    print('\n=== matched core / overfit records / dev queries ===')
    _cap = args.max_train_episodes if args.max_train_episodes > 0 else 10 ** 9
    core = panels.matched_core(ann, pops.proxy_filtered, sp['assignment'],
                               n_episodes=_cap)
    core['report']['max_train_episodes_requested'] = args.max_train_episodes
    core['report']['max_train_episodes_uncapped'] = args.max_train_episodes <= 0
    # REQUESTED vs BUILT, side by side: a cap larger than the supply is not a cap, and the
    # only way to tell is to print the built count next to the asked-for one.
    core['report']['cap_bound'] = (args.max_train_episodes > 0
                                   and core['report']['train_episodes']
                                   >= args.max_train_episodes)
    ofit = panels.overfit_records(ann, pops.proxy_filtered, sp['assignment'])
    dq = panels.dev_queries(ann, pops.proxy_filtered, sp['assignment'])
    print('   matched core: %s' % {k: v for k, v in core['report'].items()
                                   if isinstance(v, int)})
    print('   overfit records: %s' % ofit['report'])
    print('   dev queries: %s' % dq['report'])

    cols = ['engine', 'paper_id', 'episode_uid', 'pair_uid', 'parent_smiles',
            'product_smiles', 'objective', 'hypothesis', 'strategy', 'partition',
            'pair_basis', 'relationship_type', 'use_quantitative',
            'objective_met_states', 'proxy_edit_revealing', 'unit_contradiction_state']

    def dump_rows(rows):
        return json.loads(ann.loc[rows, cols].to_json(orient='records'))

    w('MATCHED_CORE.json', {
        'report': core['report'],
        'train': dump_rows(core['train_rows']),
        'dev_held_out': dump_rows(core['dev_rows']),
    })
    w('OVERFIT_RECORDS.json', {'report': ofit['report'], 'records': dump_rows(ofit['rows'])})
    w('DEV_QUERIES.json', dq)
    # inputs-only projection: DEV_QUERIES.json carries gold and cannot be the input
    w('DEV_QUERY_INPUTS.json', panels.dev_query_inputs(dq))
    # Preflight panel evidence (REPORTING.md bullet 2). Built from the artifacts above so
    # it cannot describe a panel other than the one just written.
    try:
        from . import preflight as _pf
        _mon = os.environ.get('SARSMITH_MONITOR_PAPERS')
        _mon = sorted(json.loads(open(_mon).read())['monitor_papers']) if _mon else None
        _ev = _pf.build_preflight_evidence(
            str(out), supplied_fit_rows=3671, supplied_monitor_rows=240,
            monitor_papers=_mon)
        w('PREFLIGHT_PANEL_EVIDENCE.json', _ev)
        with open(os.path.join(str(out), 'PREFLIGHT_PANEL_EVIDENCE.md'), 'w') as _fh:
            _fh.write(_pf.render_markdown(_ev))
    except Exception as _exc:
        print('   preflight evidence NOT built: %s: %s' % (type(_exc).__name__, _exc))

    # the file load_queries actually consumes: flat JSONL, one query per line
    panels.write_query_inputs_jsonl(
        os.path.join(str(out), 'dev_query_inputs_v1.jsonl'),
        panels.dev_query_input_rows(dq))
    print('   dev-query eligibility: %d scorable, %d papers dropped as unscorable %s'
          % (dq['report']['n'], dq['report']['n_papers_excluded_as_unscorable'],
             dq['report']['papers_excluded_as_unscorable']))
    print('      references %d total, %d recoverable | excluded: salt %d, '
          'multi-fragment %d'
          % (dq['report']['total_references'],
             dq['report']['total_recoverable_references'],
             dq['report']['excluded_references_salt_or_counterion'],
             dq['report']['excluded_references_multiple_substantive_fragments']))
    conn = panels.connectivity_report(ann, list(core['train_rows']) + list(core['dev_rows']))
    w('CONNECTIVITY.json', conn)
    print('   matched-core connectivity: product ok %d / salt %d / multi-frag %d ; '
          'parent ok %d / salt %d / multi-frag %d (parent FLAGGED not excluded)'
          % (conn['product']['ok'], conn['product']['salt_or_counterion'],
             conn['product']['multiple_substantive_fragments'],
             conn['parent']['ok'], conn['parent']['salt_or_counterion'],
             conn['parent']['multiple_substantive_fragments']))

    # JSONL in tasks.Record's own key set, so these files drop straight into the
    # trainer in place of the hand-written stopgap panels.
    o2m = panels.onetomany_panel(ann, pops.proxy_filtered, sp['assignment'])
    jsonl = {
        'overfit_v1.jsonl': panels.write_records_jsonl(
            ann, ofit['rows'], os.path.join(out, 'overfit_v1.jsonl')),
        'matched_core_train_v1.jsonl': panels.write_records_jsonl(
            ann, core['train_rows'], os.path.join(out, 'matched_core_train_v1.jsonl'),
            extra=('partition',)),
        'matched_core_dev_v1.jsonl': panels.write_records_jsonl(
            ann, core['dev_rows'], os.path.join(out, 'matched_core_dev_v1.jsonl'),
            extra=('partition',)),
        'dev_regression_v1.jsonl': panels.write_records_jsonl(
            ann, sp['dev_regression_rows'],
            os.path.join(out, 'dev_regression_v1.jsonl'), extra=('partition',)),
    }
    for k, v in jsonl.items():
        written[k] = 'data/covf_v93_panels/%s' % k
        print('wrote %s (%d records, Record key set)' % (written[k], v['n_records']))
    w('ONETOMANY_PANEL.json', o2m)
    print('   one-to-many: %s' % o2m['report'])
    w('DEV_REGRESSION_PANEL.json', {
        'report': sp['report']['dev_regression_panel'],
        'records': dump_rows(sp['dev_regression_rows'])})

    print('\n=== compact manifest ===')
    man = manifest_mod.build_manifest(ann, pops, sp['assignment'])
    mp = os.path.join(out, 'manifest.csv')
    man.to_csv(mp, index=False)
    written['manifest.csv'] = os.path.relpath(mp, ROOT)
    print('wrote %s (%d rows x %d cols)' % (written['manifest.csv'], len(man), man.shape[1]))

    print('\n=== shared-core measurement (found by hand, not by a predicate) ===')
    core_rep = panels.shared_core_report(ann, pops.proxy_filtered)
    print('   %s' % {k: v for k, v in core_rep.items()
                     if k in ('n_pairs_measured', 'fraction_below_0.40',
                              'fraction_sharing_a_murcko_scaffold')})
    w('SHARED_CORE.json', core_rep)
    pops.report['shared_core'] = core_rep

    print('\n=== 12 hand inspections ===')
    insp = manifest_mod.inspection_sample(ann, pops)
    w('INSPECTION_SAMPLE.json', insp)
    w('POPULATIONS.json', pops.report)

    fan = {'skipped': True, 'reason': '--fast'}
    if not args.fast:
        print('\n=== fanout report (prompt-group level, real tokenizer) ===')
        recs = panels.to_records(
            ann, pops.proxy_filtered,
            unaudited_reason=a.allow_exposed) if getattr(a, 'allow_exposed', False) else \
            panels.to_records(ann, pops.proxy_filtered,
                              historical_assignment=GOVERNING_ASSIGNMENT)
        clean = panels.assert_prompt_clean(recs)
        print('   prompt-cleanliness: %d prompts rendered and checked'
              % clean['prompts_rendered_and_checked'])
        fan = manifest_mod.fanout_report(
            recs, partition_of=sp['assignment'])
        fan['prompt_cleanliness'] = clean
        print('   %-6s %-7s %-34s %-5s %-6s | rows-per-target p50/p90/p99/max  '
              '>=10rows  top1%%rows' % ('task', 'groups', 'completions-per-prompt',
                                        'maxfo', 'c/plan'))
        for task, d in (fan.get('all') or {}).items():
            tr = d['target_repetition']
            r = tr['raw_rows_per_distinct_target']
            print('   %-6s %-7d %-34s %-5d %-6.2f | %4d/%4d/%4d/%4d      %6d    %6.1f%%'
                  % (task, d['n_groups'],
                     str({k: round(v, 3) for k, v in d['fanout_fractions'].items()}),
                     d['max_fanout'], d['mean_completions_per_plan'],
                     r['p50'], r['p90'], r['p99'], r['max'],
                     tr['n_targets_answering_10_or_more_rows'],
                     100 * tr['fraction_of_rows_on_the_top_1pct_of_targets']))
    w('FANOUT.json', fan)

    w('PANEL_MANIFEST.json', {
        'dataset': 'CF-v93-Combined5K panels (PROVISIONAL)',
        'generated': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'git_rev': _git_rev(),
        'seed': splits_mod.SEED,
        'python': sys.version.split()[0],
        'pandas': pd.__version__,
        'elapsed_seconds': round(time.time() - t0, 1),
        'inputs': corpus.inputs,
        'reconciliation': {k: {'measured': v['measured'], 'target': v['target'],
                               'delta': v['delta']}
                           for k, v in recon.items() if isinstance(v, dict)},
        'populations': {'BROAD': pops.report['BROAD']['n'],
                        'PROXY_FILTERED': pops.report['PROXY_FILTERED']['n'],
                        'PROXY_FILTERED_unknown': pops.report['PROXY_FILTERED']['n_unknown'],
                        'AUDITED': pops.report['AUDITED']['n']},
        'split': sp['report']['assign_report']['counts'],
        'artifacts': written,
        'standing_caveats': [
            'PROXY_FILTERED is built from mechanical proxies. A quote match is not '
            'scientific validation.',
            'AUDITED is the only view backed by human reading and is tiny; it is not a '
            'validated scalable rule.',
            'Splits are PROVISIONAL. Final split ownership is unresolved.',
            'unit_self_contradiction is a DETECTOR WARNING and is three-state; the GPT '
            'arm has no such column at all.',
            'Identity agreement between engines tests the shared mapper, not the '
            'extractors; mapping accuracy is never inferred from it.',
        ],
    })
    print('\ndone in %.1fs' % (time.time() - t0))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
