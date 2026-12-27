#!/usr/bin/env python3
"""Freeze the fixed development generation probe: the same queries at every checkpoint.

THE QUESTION. Product contributes 2.4-12.4% of the validation loss reduction across all four
arms, the monitor plateaus early, and NOTHING in this project establishes that teacher-forced
validation cross-entropy predicts autonomous generation quality at all. Every checkpoint
selection we have made rests on that assumption. This probe tests it directly by generating from
a FIXED query set across the curve.

WHY THE MONITOR'S OWN PROMPTS. The probe is built from `monitor_only_v3.jsonl` -- the very rows
whose teacher-forced CE produced every monitor value. Generation and CE are then measured on the
SAME population, so a divergence between them is a property of the two METRICS. Any other query
set would confound the metric with the population, and the whole point is to compare metrics.

WHAT "FIXED" MEANS MECHANICALLY. The query set is written ONCE to a file and carries its own
sha256. Every checkpoint reads that file. A probe that re-derived its queries per checkpoint
could silently drift -- and a comparison across checkpoints on different queries is worthless, so
the driver refuses to run against a query file whose hash does not match the manifest.

ONE QUERY PER (parent, objective). The monitor holds 240 rows over 39 distinct prompts, and
generation is prompt-level: issuing the same prompt several times because several reference rows
share it would weight those prompts more heavily for no reason.
"""
import argparse, collections, hashlib, json, os, sys

PARSE_POLICY = 'contract'   # declared ONCE, applied to EVERY checkpoint, early ones included


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--monitor', default='data/covf_v93_panels/monitor_only_v3.jsonl')
    ap.add_argument('--out-dir', default='data/covf_v93_dev_probe')
    ap.add_argument('--k', type=int, default=20, help='declared K, identical at every checkpoint')
    ap.add_argument('--max-queries', type=int, default=0, help='0 = all distinct prompts')
    a = ap.parse_args(argv)

    rows = [json.loads(l) for l in open(a.monitor) if l.strip()]
    by_prompt = collections.OrderedDict()
    for r in rows:
        key = (r.get('parent_smiles'), r.get('objective'))
        if not key[0] or not key[1]:
            raise ValueError('monitor row lacks parent_smiles or objective; refusing to build a '
                             'query from a record that cannot form a prompt')
        by_prompt.setdefault(key, []).append(r)

    queries = []
    for i, (key, group) in enumerate(by_prompt.items()):
        # Deterministic representative: the lowest pair_uid, so the choice does not depend on
        # file order and is reproducible from the panel alone.
        rep = sorted(group, key=lambda r: r.get('pair_uid') or '')[0]
        queries.append({
            'query_index': i,
            'query_id': 'devprobe_%s' % hashlib.sha256(
                ('%s|%s' % key).encode()).hexdigest()[:16],
            'parent_smiles': key[0],
            'objective': key[1],
            'paper_id': rep.get('paper_id'),
            'pair_uid': rep.get('pair_uid'),
            'n_monitor_rows_sharing_this_prompt': len(group),
            # every reference product for this prompt, so scoring is not limited to the
            # representative row -- the representative selects the PROMPT, not the answer
            'reference_pair_uids': sorted(r.get('pair_uid') for r in group),
        })
    if a.max_queries:
        queries = queries[:a.max_queries]

    os.makedirs(a.out_dir, exist_ok=True)
    qpath = os.path.join(a.out_dir, 'dev_probe_queries_v1.jsonl')
    with open(qpath, 'w') as fh:
        for q in queries:
            fh.write(json.dumps(q, sort_keys=True) + '\n')
    qhash = hashlib.sha256(open(qpath, 'rb').read()).hexdigest()

    man = {
        'queries_path': qpath,
        'queries_sha256': qhash,
        'n_queries': len(queries),
        'k': a.k,
        'parse_policy': PARSE_POLICY,
        'source_monitor': a.monitor,
        'source_monitor_sha256': hashlib.sha256(open(a.monitor, 'rb').read()).hexdigest()[:16],
        'source_monitor_rows': len(rows),
        'source_publications': len({r.get('paper_id') for r in rows}),
        'attempts_per_checkpoint': len(queries) * a.k,
        'invariants': [
            'the SAME query file (by sha256) is read at every checkpoint',
            'K is identical at every checkpoint',
            'ONE parse policy for every checkpoint -- no looser rule for an early one',
            'decoding settings identical at every checkpoint',
            'built from the monitor panel, so generation and teacher-forced CE are measured '
            'on the SAME population and a divergence is a property of the metrics',
        ],
        'what_a_divergence_would_mean': (
            'if generation keeps improving after the monitor plateaus, checkpoint selection on '
            'validation CE has been discarding real gains; if generation plateaus with it, CE '
            'selection is vindicated on this panel. Either is a result.'),
    }
    json.dump(man, open(os.path.join(a.out_dir, 'DEV_PROBE_MANIFEST.json'), 'w'),
              indent=1, sort_keys=True)
    print('queries           : %d (from %d monitor rows over %d publications)'
          % (len(queries), len(rows), man['source_publications']))
    print('K                 : %d' % a.k)
    print('attempts/checkpoint: %d' % man['attempts_per_checkpoint'])
    print('parse policy      : %s (ONE policy, every checkpoint)' % PARSE_POLICY)
    print('queries sha256    : %s' % qhash[:16])
    print('wrote %s' % qpath)
    return 0


if __name__ == '__main__':
    sys.exit(main())
