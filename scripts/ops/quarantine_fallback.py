#!/usr/bin/env python3
"""The NAMED quarantine fallback, for when the W4 inputs are absent.

WHY THIS EXISTS. `load_quarantine()` resolves `PROPOSED_CORRECTIONS.jsonl` into concrete
exclusions. That input is absent (see data/v93_d5k/README_WHY_THIS_IS_NOT_THE_INPUT.md) and
cannot be reconstructed: the surviving `QUARANTINE.json` is the RESOLVED artifact, it no
longer carries the `applied` field the guard checks, and feeding its `resolved_pairs` back
would hand the stage its own prior answer. So this is a SUBSTITUTION, named and recorded,
never a reconstruction of the input.

TWO MODES, AND NO DEFAULT. The difference is not a detail: it is 23 pair rows against 797,
and zero sealed-benchmark publications against eleven.

  pair_level  (what the ORIGINAL RUN ACTUALLY DID)
      Replays the recorded per-engine pair_uid exclusions verbatim: claude 13 + gpt 10 = 23.
      Every one of the 17 structural records carries resolution 'pair-level quarantine',
      and `quarantined_papers_both_engines` is EMPTY -- the original run escalated to
      paper level for NOTHING. The documented escalation rule fires only "where neither
      resolves", and all 23 resolve.
      Touches NO publication, so the sealed benchmark's composition is UNCHANGED.

  publication_level  (the conservative option approved 2026-12-26)
      Excludes all 14 publications implicated by the 17 structural records.
      MEASURED COST: 797 pair rows to quarantine 23 confirmed defects (34.7x), and by the
      split assignment it removes 11 TEST publications (1.56% of 706) and 2 train (0.06%).
      It is a BENCHMARK POLICY CHANGE, not data hygiene.

Both modes cover BOTH ENGINES, per load_quarantine's own reasoning: the two engines resolve
structures through one shared answer key, so a defect raised against one engine's reading is
a fault in the shared mapping and is excluded from both.

Scope is STRUCTURAL CLASSES ONLY. The other 14 records are unit-label, attribution and
reasoning defects; `NON_IDENTITY_DEFECT_CLASSES` records that a unit label does not make the
structural attempt wrong. An exclusion justified by structure must not carry corrections of
another kind, however much easier bundling all 31 would be.

`doc_123819` is ABSENT from SPLIT_ASSIGNMENT.json -- not unassigned, absent. It is reported
as its own third state and never defaulted into a split.
"""
import argparse
import json
import os
import sys

STRUCTURAL_KEY = 'is_identity_or_structural'
MODES = ('pair_level', 'publication_level')


def _uids(blob):
    """resolved_pairs and quarantined_pair_uids are DICTS KEYED BY ENGINE.

    A list-only reader returns a clean empty set for all 17 records and raises nothing.
    That is exactly what happened on the first pass of this analysis, and a 0 for 17
    records was implausible enough to catch only because the count was printed next to the
    records it came from.
    """
    out = set()
    if isinstance(blob, dict):
        for v in blob.values():
            out |= ({v} if isinstance(v, str) else set(v or ()))
    elif isinstance(blob, list):
        out |= set(blob)
    elif isinstance(blob, str):
        out.add(blob)
    return out


def build(quarantine_path, mode, assignment_path=None):
    if mode not in MODES:
        raise SystemExit('mode must be one of %s' % (MODES,))
    q = json.load(open(quarantine_path))
    recs = q['records']
    struct = [r for r in recs if r.get(STRUCTURAL_KEY)]
    other = [r for r in recs if not r.get(STRUCTURAL_KEY)]
    if not struct:
        raise SystemExit('no structural records found; refusing to emit an empty fallback')

    per_engine = {e: sorted(_uids({e: v}))
                  for e, v in (q.get('quarantined_pair_uids') or {}).items()}
    from_records = set()
    for r in struct:
        from_records |= _uids(r.get('resolved_pairs'))
    recorded = set().union(*[set(v) for v in per_engine.values()]) if per_engine else set()
    pubs = sorted({r['paper_id'] for r in struct})

    out = {
        'is_a_substitution_not_a_reconstruction': True,
        'mode': mode,
        'source_artifact': os.path.relpath(quarantine_path),
        'missing_input': 'data/v93_d5k/PROPOSED_CORRECTIONS.jsonl',
        'structural_records': len(struct),
        'non_structural_records_EXCLUDED_FROM_SCOPE': len(other),
        'publications_implicated': pubs,
        'quarantined_pair_uids': per_engine,
        'n_quarantined_pair_uids': len(recorded),
        'controls': {
            # The records and the recorded list are two routes to the same set. Agreement
            # is a genuine cross-check here because one is per-record resolution and the
            # other is the run's aggregated output.
            'record_uids_match_recorded_list': sorted(from_records) == sorted(recorded),
            'n_from_records': len(from_records),
            'all_applied_false_attested': q.get('all_applied_false'),
            'original_run_quarantined_papers': q.get('quarantined_papers_both_engines'),
            'every_structural_record_resolved_pair_level': all(
                r.get('resolution') == 'pair-level quarantine' for r in struct),
        },
    }
    if mode == 'pair_level':
        out['excluded_pair_uids'] = per_engine
        out['excluded_publications'] = []
        out['benchmark_composition_changed'] = False
        out['rationale'] = (
            'Replays the recorded resolution verbatim. All %d structural records resolved '
            'pair-level and the original run quarantined ZERO publications, so this is '
            'what the absent input would have produced.' % len(struct))
    else:
        out['excluded_pair_uids'] = per_engine
        out['excluded_publications'] = pubs
        out['benchmark_composition_changed'] = True
        out['rationale'] = (
            'Conservative publication-level exclusion approved 2026-12-26. Removes whole '
            'publications rather than the %d confirmed defective pairs.' % len(recorded))

    if assignment_path and os.path.exists(assignment_path):
        asg = json.load(open(assignment_path))
        amap = asg.get('assignment') if isinstance(asg, dict) else asg
        if isinstance(amap, dict):
            split_of = {}
            for p in pubs:
                # ABSENT and present-with-None are different states; .get(default) tells
                # them apart only by accident, so absence is recorded explicitly.
                split_of[p] = amap[p] if p in amap else '__ABSENT_FROM_ASSIGNMENT__'
            counts = {}
            for v in split_of.values():
                counts[v] = counts.get(v, 0) + 1
            out['split_impact'] = {'per_publication': split_of, 'counts': counts,
                                   'assignment_size': len(amap)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--quarantine', default='data/covf_v93_panels/QUARANTINE.json')
    ap.add_argument('--assignment', default='data/covf_v93_panels/SPLIT_ASSIGNMENT.json')
    # NO DEFAULT. The two modes differ by 34x in pair rows and by eleven sealed-benchmark
    # publications; neither should ever be selected by omission.
    ap.add_argument('--mode', required=True, choices=MODES)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if not os.path.exists(a.quarantine):
        raise SystemExit('missing %s' % a.quarantine)
    blob = build(a.quarantine, a.mode, a.assignment)
    json.dump(blob, open(a.out, 'w'), indent=1, sort_keys=True)
    c = blob['controls']
    print('mode                         : %s' % blob['mode'])
    print('structural records in scope  : %d  (of %d; %d other classes excluded)'
          % (blob['structural_records'], blob['structural_records']
             + blob['non_structural_records_EXCLUDED_FROM_SCOPE'],
             blob['non_structural_records_EXCLUDED_FROM_SCOPE']))
    print('excluded pair_uids           : %d %s'
          % (blob['n_quarantined_pair_uids'],
             {e: len(v) for e, v in blob['quarantined_pair_uids'].items()}))
    print('excluded publications        : %d' % len(blob['excluded_publications']))
    print('benchmark composition changed: %s' % blob['benchmark_composition_changed'])
    print('CONTROL record uids == recorded list : %s (%d)'
          % (c['record_uids_match_recorded_list'], c['n_from_records']))
    print('CONTROL original run quarantined papers: %r' % (c['original_run_quarantined_papers'],))
    print('CONTROL every record resolved pair-level: %s'
          % c['every_structural_record_resolved_pair_level'])
    if 'split_impact' in blob:
        print('split impact                 : %s' % blob['split_impact']['counts'])
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
