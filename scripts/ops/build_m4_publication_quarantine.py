#!/usr/bin/env python3
"""ONE publication quarantine for M4, applied to Stage A AND Stage B.

ONE LIST, APPLIED TWICE -- not two lists that could drift. Stage A is broad transformation
supervision and Stage B continues the same adapter on M2's reasoning task; if each stage
computed its own exclusions, a publication could enter A and be held out of B, and the arm
would be selected on data an earlier stage trained on. The drift would be invisible in both
stages' own logs.

WHY THE MONITOR IS IN HERE AT ALL, which was not obvious until it was measured: every monitor
row carries `partition: train`. The monitor was never a held-out PARTITION -- it was a held-out
SELECTION that happened to be disjoint because the 512-episode cap never reached those papers.
On the uncapped population 18 of its 24 publications are in the training panel, so a quarantine
built from the partition field alone would have left the monitor contaminated.

THE TEST PARTITION IS INCLUDED AND IS NEVER READ. Listing its publications here requires no
access to test CONTENT: the quarantine stores publication ids so they can be EXCLUDED, which is
the opposite of consulting them. The sealed set stays sealed.
"""
import argparse, hashlib, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


def papers_of_jsonl(path):
    out = set()
    for line in open(path):
        if line.strip():
            p = json.loads(line).get('paper_id')
            if p:
                out.add(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--monitor', default='data/covf_v93_panels/monitor_only_v3.jsonl')
    ap.add_argument('--dev', default='data/covf_v93_panels_uncapped/pair_level/'
                                    'matched_core_dev_v1.jsonl')
    ap.add_argument('--splits',
                    default='data/covf_v93_panels_uncapped/pair_level/SPLITS.json',
                    help='SPLITS.json -- carries the `closures` key build_reserve needs. '
                         'NOT SPLIT_ASSIGNMENT.json, which has no closures and makes the '
                         'reserve read as empty.')
    ap.add_argument('--split-assignment',
                    default='data/covf_v93_panels_uncapped/pair_level/SPLIT_ASSIGNMENT.json')
    ap.add_argument('--out', default='data/covf_v93_runs/M4_PUBLICATION_QUARANTINE.json')
    a = ap.parse_args(argv)

    src = {}
    src['monitor'] = sorted(papers_of_jsonl(a.monitor))
    src['dev'] = sorted(papers_of_jsonl(a.dev))

    # test + validation from the recorded assignment. Read as IDS ONLY.
    test = val = []
    if os.path.exists(a.split_assignment):
        sa = json.load(open(a.split_assignment))
        asg = sa.get('assignment') or sa
        if isinstance(asg, dict):
            test = sorted(k for k, v in asg.items() if v == 'test')
            val = sorted(k for k, v in asg.items() if v == 'validation')
    src['test_partition'] = test
    src['validation_partition'] = val

    # RESERVED PROGRAMMES -- FGFR4 and ZAP70, which must stay untouched.
    #
    # THE RESERVE IS READ FROM SPLITS.json, NOT FROM SPLIT_ASSIGNMENT.json. The first
    # version of this script passed the assignment file; `build_reserve` reads a `closures`
    # key that only SPLITS.json carries, so it raised ReserveUnavailable -- whose message is
    # literally "an empty reserve is never an all-clear" -- and the handler below wrote an
    # EMPTY list into the union. A quarantine reporting `reserved_programmes: 0` would have
    # read as "no reserved publications exist" when it meant "I passed the wrong file", and
    # FGFR4/ZAP70 publications could have entered M4 Stage A.
    #
    # So an unavailable reserve now REFUSES rather than defaulting. The module says an empty
    # reserve is never an all-clear; honouring that is the whole point of it saying so.
    from sarsmith_model.data import reserve as rs
    if not os.path.exists(a.splits):
        raise SystemExit('REFUSING: %s is absent, so the programme reserve cannot be read. '
                         'An empty reserve is never an all-clear -- publishing a quarantine '
                         'without it could let FGFR4/ZAP70 publications into Stage A.'
                         % a.splits)
    try:
        r = rs.build_reserve(json.load(open(a.splits)))
        c = r.counts()
    except Exception as exc:
        raise SystemExit('REFUSING: the programme reserve is UNAVAILABLE (%s: %s). That is '
                         'not the same as empty, and the reserve module says so itself.'
                         % (type(exc).__name__, exc))
    # THE PUBLICATIONS ARE ON `papers`, AND THERE IS NO `publications` KEY AT ALL. A second
    # version of this script guessed `counts()['publications']`, fell through to an else
    # branch, and returned an EMPTY SET for the same cell -- the same defect twice in one
    # builder, one key apart. counts() exposes {'molecule_keys', 'pair_uids', 'papers',
    # 'per_programme', 'programmes'}.
    #
    # SO THE EXTRACTED SIZE IS ASSERTED AGAINST THE RESERVE'S OWN DECLARED COUNT rather than
    # trusted. That is the control that caught the peptide catch writing an empty list
    # (177 == 177); guessing a key is how both zeros were produced, and only a cross-check
    # against an independently stated total can refuse one.
    reserved = sorted(r.papers)
    declared = c.get('papers')
    if declared is None:
        raise SystemExit('REFUSING: the reserve declares no paper count, so the extracted '
                         'list cannot be reconciled against it.')
    if len(reserved) != declared:
        raise SystemExit('REFUSING: extracted %d reserved publications but the reserve '
                         'declares %d. An unreconciled reserve list is how FGFR4/ZAP70 '
                         'publications would enter Stage A.' % (len(reserved), declared))
    if not reserved:
        raise SystemExit('REFUSING: the reserve is EMPTY, and the reserve module states that '
                         'an empty reserve is never an all-clear.')
    src['_reserve_counts'] = c
    src['_reserve_reconciled'] = '%d extracted == %d declared' % (len(reserved), declared)
    src['reserved_programmes'] = reserved

    union = sorted(set().union(*[set(v) for k, v in src.items()
                                 if not k.startswith('_') and isinstance(v, list)]))
    payload = {
        'publications': union,
        'n_publications': len(union),
        'sources': {k: (len(v) if isinstance(v, list) else v) for k, v in src.items()},
        'source_lists': {k: v for k, v in src.items() if not k.startswith('_')},
        'applies_to': ['M4_stage_A', 'M4_stage_B'],
        'rule': ('ONE list, applied to BOTH stages. Two lists could drift, and a publication '
                 'entering A while held out of B would select the arm on data an earlier '
                 'stage trained on -- invisible in either stage\'s own log.'),
        'test_note': ('test publication IDS are listed so they can be EXCLUDED. No test '
                      'content is read; the sealed set stays sealed.'),
        'monitor_note': ('the monitor is included because every monitor row carries '
                         'partition: train -- it was a held-out SELECTION, not a held-out '
                         'PARTITION, and a quarantine built from the partition field alone '
                         'would have left it contaminated on the uncapped population.'),
    }
    with open(a.out, 'w') as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    h = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()[:16]
    print('M4 PUBLICATION QUARANTINE -- one list, both stages')
    for k, v in sorted(src.items()):
        if not k.startswith('_'):
            print('  %-22s %5d' % (k, len(v)))
    print('  %-22s %5d  (union, deduplicated)' % ('TOTAL', len(union)))
    print('  sha256                 %s' % h)
    print('  wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
