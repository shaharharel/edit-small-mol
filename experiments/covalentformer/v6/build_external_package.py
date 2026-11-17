#!/usr/bin/env python3
"""Build the EXTERNAL hand-out package for the g_labeled_intent round.

    python experiments/covalentformer/v6/build_external_package.py
    python experiments/covalentformer/v6/build_external_package.py --dry-run

WHAT IT DOES
Takes the two frozen pools of this round -- `labelling_task_g_labeled_intent` (3,135 pages,
GI#####) and `labelling_task_g_leaked_supp` (547 pages, GL#####) -- and re-deals every page into
one neutral pool for an external labelling team:

  * one id space, `P000001`..`P003682`, assigned AFTER a seeded shuffle over both pools
  * 32 batch files, each MIXING both pools and both provenances, so no batch is source-pure
  * every page byte-identical to its source page except the `PAIR` header line, which is the
    only place an id appears.  `GI00001` and `P000001` are both 7 characters, so the column
    alignment of the header is preserved exactly.

WHY THE RENUMBER.  `GL` means "cut for benchmark leakage".  A labeller cannot act on that, and a
two-prefix id space tells them which of two pools a page came from -- a provenance tell of exactly
the kind this round spent a day eliminating when it stopped rendering `source_key` on pages.

WHY NOT KEY ANYTHING ON THE NEW SERIAL.  Same reason the round's own HANDOFF.md gives: a serial is
a property of the POOL, `source_key` is a property of the PAIR.  Re-cutting the pool moved serials
twice and silently destroyed `heldout_join.json` both times, mis-joining all 3,135 pairs.  So the
P -> GI/GL map this script writes lives OUTSIDE the package and carries `source_key` beside the
serial, and every rejoin of returned labels goes through `source_key`.

WHAT IS NOT COPIED.  Nothing that is an answer key or a provenance tell: `heldout_join.json`,
`pair_join.json`, `packets.jsonl`, `envelope.json`, `benchmark_leak.json`, `excluded.json`,
`QUALITY_FLAGS.json`, `pool_composition.json`, the `FROZEN` files, and everything under
`label_out/`.  `tools/check_package_clean.py` in the built package proves that, with positive
controls.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
import sys

V6 = os.path.dirname(os.path.abspath(__file__))
FROZEN_POOL = os.path.join(V6, 'labelling_task_g_labeled_intent')
SUPP_POOL = os.path.join(V6, 'labelling_task_g_leaked_supp')
OUT = os.path.join(V6, 'covalentformer_labelling_task')
IDMAP = os.path.join(V6, 'EXTERNAL_PKG_IDMAP.json')

SEED = 7
N_BATCHES = 32
ID_FMT = 'P%06d'

# The pools, in a FIXED order.  `Random(seed).shuffle` is deterministic only in the order it is
# given, which is build-sarlit's lesson in make_batches.py: two sources concatenated in whichever
# order they were typed makes "same seed" stop meaning "same batches".  So the sources are listed
# here and every page is sorted on (pool index, source id) before the shuffle.
POOLS = (('frozen', FROZEN_POOL, 'GI'), ('supp', SUPP_POOL, 'GL'))

# The target field is NOT one token -- six pages of the frozen pool read `target not resolved`,
# and a one-token header regex silently merges those pages into their predecessor, costing the
# absorbed page its whole atom table.  Found by split_batch_packets.py's own losslessness check.
HEADER = re.compile(r'(?m)^PAIR ((?:GI|GL)\d{5})\s+target (?:.+?)\s+tanimoto [0-9.]+\s*$')
HEADER_COUNT = re.compile(r'(?m)^PAIR (?:GI|GL)\d{5}')
RULE = '=' * 100
BATCH_HEAD = re.compile(r'^LABELLING BATCH \d+ of \d+ -- \d+ analogue pairs,')


def read_pages(pool_dir, prefix):
    """-> ([(src_id, header_line, page_body)], batch_header_lines).

    A page is [the `====` rule line above its PAIR header, the next page's rule line).  The batch
    header is everything above the first rule line.  Verified by reassembly: the header plus every
    page, concatenated, must equal the source file byte for byte.
    """
    man = json.load(open(os.path.join(pool_dir, 'batch_manifest.json')))
    pages, heads = [], set()
    for key in sorted(man):
        path = os.path.join(pool_dir, 'batches', os.path.basename(key))
        text = open(path).read()
        hits = list(HEADER.finditer(text))
        n_lines = len(HEADER_COUNT.findall(text))
        if len(hits) != n_lines:
            raise SystemExit('%s: %d PAIR lines but %d parsed headers -- a header did not match, '
                             'and the unmatched page would be absorbed by its predecessor'
                             % (path, n_lines, len(hits)))
        # The rule line immediately above each PAIR header starts that page.
        starts = []
        for m in hits:
            rule_start = text.rfind(RULE, 0, m.start())
            if rule_start < 0:
                raise SystemExit('%s: no rule line above %s' % (path, m.group(1)))
            starts.append(rule_start)
        batch_header = text[:starts[0]]
        if not BATCH_HEAD.match(batch_header):
            raise SystemExit('%s: unexpected batch header %r' % (path, batch_header[:60]))
        heads.add('\n'.join(batch_header.split('\n')[1:]))      # everything but the count line
        got = []
        for i, m in enumerate(hits):
            end = starts[i + 1] if i + 1 < len(starts) else len(text)
            page = text[starts[i]:end]
            # body = the page with its header LINE replaced by a placeholder, so the only thing
            # this script can change is that line.
            head_line = m.group(0)
            before = page[:m.start() - starts[i]]
            after = page[m.end() - starts[i]:]
            got.append((m.group(1), head_line, before, after))
            pages.append({'pool': prefix, 'src_id': m.group(1), 'src_batch': os.path.basename(key),
                          'head': head_line, 'before': before, 'after': after,
                          'target': re.search(r'target\s+(.+?)\s+tanimoto', head_line).group(1)})
        # reassembly check
        rebuilt = batch_header + ''.join(b + h + a for _, h, b, a in got)
        if rebuilt != text:
            raise SystemExit('%s: page split is not lossless' % path)
        owed = [str(x) for x in man[key]]
        if [g[0] for g in got] != owed:
            raise SystemExit('%s: page ids differ from batch_manifest.json order' % path)
    if len(heads) != 1:
        raise SystemExit('the pools do not share one batch header: %r' % sorted(heads))
    return pages, heads.pop()


def deal(n, k):
    """k batch sizes summing to n, as even as possible.  Larger batches first."""
    base, extra = divmod(n, k)
    return [base + 1] * extra + [base] * (k - extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    pages, batch_header_tail = [], None
    joins = {}
    for prefix, pool_dir, idp in POOLS:
        got, tail = read_pages(pool_dir, idp)
        batch_header_tail = tail if batch_header_tail is None else batch_header_tail
        if tail != batch_header_tail:
            raise SystemExit('batch headers differ between pools')
        pages.extend(got)
        joins[idp] = json.load(open(os.path.join(pool_dir, 'pair_join.json')))
        print('%-8s %-40s %5d pages' % (prefix, os.path.basename(pool_dir), len(got)))
    print('total %d pages' % len(pages))

    pool_rank = {p: i for i, (_, _, p) in enumerate(POOLS)}
    pages.sort(key=lambda p: (pool_rank[p['pool']], p['src_id']))
    if len({p['src_id'] for p in pages}) != len(pages):
        raise SystemExit('a source id appears twice across the two pools')
    random.Random(SEED).shuffle(pages)

    for i, p in enumerate(pages, 1):
        p['pid'] = ID_FMT % i
        j = joins[p['pool']].get(p['src_id'], {})
        p['provenance'] = j.get('source', 'unknown')
        p['source_key'] = j.get('source_key')
        p['mined_key'] = j.get('mined_key')
        p['builder_pair_id'] = j.get('builder_pair_id')

    sizes = deal(len(pages), N_BATCHES)
    batches, cursor = [], 0
    for i, n in enumerate(sizes, 1):
        chunk = pages[cursor:cursor + n]
        for p in chunk:
            p['new_batch'] = 'batch_%04d.txt' % i
        batches.append(chunk)
        cursor += n
    assert cursor == len(pages)

    # ---- the properties that make the renumber worth doing -------------------------------
    bad = []
    for i, b in enumerate(batches, 1):
        pools = collections.Counter(p['pool'] for p in b)
        prov = collections.Counter(p['provenance'] for p in b)
        if len(pools) < 2:
            bad.append('batch %02d is pool-pure: %s' % (i, dict(pools)))
        if len(prov) < 2:
            bad.append('batch %02d is provenance-pure: %s' % (i, dict(prov)))
    half = len(pages) // 2
    for key in ('pool', 'provenance'):
        whole = collections.Counter(p[key] for p in pages)
        first = collections.Counter(p[key] for p in pages[:half])
        second = collections.Counter(p[key] for p in pages[half:])
        for v in whole:
            w, f, s = whole[v] / len(pages), first[v] / half, second[v] / (len(pages) - half)
            print('  %-11s %-11s whole %.3f  id-half-1 %.3f  id-half-2 %.3f' % (key, v, w, f, s))
            if abs(f - w) > 0.03 or abs(s - w) > 0.03:
                bad.append('%s=%s share differs across the id halves (%.3f vs %.3f vs %.3f) -- '
                           'the serial carries ordering information' % (key, v, w, f, s))
    if bad:
        raise SystemExit('REFUSING TO WRITE:\n  ' + '\n  '.join(bad))
    print('  no batch is pool-pure or provenance-pure; serials carry no ordering')

    if a.dry_run:
        print('\ndry run: %d batches, sizes %d-%d' % (len(sizes), min(sizes), max(sizes)))
        return 0

    # ---- write ---------------------------------------------------------------------------
    # This rebuilds the package from scratch, which means it REASSIGNS EVERY SERIAL. Anything
    # already written against the old numbering silently points at a different pair afterwards --
    # that has cost this project two artifacts. So refuse if there is output in the package to
    # lose, and refuse loudly rather than backing it up: a backup beside a regenerated package is
    # how the wrong one gets read.
    existing = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(OUT, 'label_out'))
                for f in fs if f.endswith('.json')]
    if existing:
        raise SystemExit(
            'REFUSING TO REBUILD: %d label file(s) already exist under %s/label_out.\n'
            'A rebuild reassigns every serial, so those labels would silently point at different\n'
            'pairs. Move them out, rejoin them through %s on the OLD map first, and only then\n'
            'rebuild.\nFirst: %s'
            % (len(existing), os.path.basename(OUT), os.path.basename(IDMAP), existing[0]))
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, 'batches'))
    os.makedirs(os.path.join(OUT, 'briefs'))
    os.makedirs(os.path.join(OUT, 'tools'))

    manifest = collections.OrderedDict()
    for i, b in enumerate(batches, 1):
        name = 'batch_%04d.txt' % i
        head = ('LABELLING BATCH %d of %d -- %d analogue pairs, one reasoning per pair.\n%s'
                % (i, N_BATCHES, len(b), batch_header_tail))
        chunks = [head]
        for p in b:
            new_head = p['head'].replace(p['src_id'], p['pid'], 1)
            if len(new_head) != len(p['head']):
                raise SystemExit('header length changed on %s' % p['src_id'])
            chunks.append(p['before'] + new_head + p['after'])
        open(os.path.join(OUT, 'batches', name), 'w').write(''.join(chunks))
        manifest[name] = [p['pid'] for p in b]
    with open(os.path.join(OUT, 'batch_manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=1)
    print('wrote %d batch files, sizes %d-%d' % (len(batches), min(sizes), max(sizes)))

    # briefs, byte-identical
    for name in ('REVIEWER.md', 'CHAIR_FULL.md'):
        src = os.path.join(FROZEN_POOL, 'briefs', name)
        dst = os.path.join(OUT, 'briefs', name)
        shutil.copyfile(src, dst)
        a_b, b_b = open(src, 'rb').read(), open(dst, 'rb').read()
        if a_b != b_b:
            raise SystemExit('%s did not copy byte-identically' % name)
        body = b_b[b_b.find(b'-->') + 3:].lstrip(b'\n') if b_b.startswith(b'<!--') else b_b
        print('  briefs/%-14s whole %s  body %s'
              % (name, hashlib.sha256(b_b).hexdigest()[:12],
                 hashlib.sha256(body).hexdigest()[:12]))

    # the map, OUTSIDE the package
    idmap = {
        '_what': ('P###### -> the id and the stable join keys of the pair behind it. This file is '
                  'deliberately OUTSIDE experiments/covalentformer/v6/covalentformer_labelling_'
                  'task/, because a two-prefix id space and a PDB code are both provenance tells '
                  'on a labeller page.'),
        '_join': ('Rejoin returned labels on `source_key`, never on a serial. A serial is a '
                  'property of the pool and moved twice in this round; `source_key` is a property '
                  'of the pair. For a re-oriented crystal pair `source_key` is the REVERSED id and '
                  '`mined_key` is the id it was mined under, so a lookup spanning the two must '
                  'try both.'),
        '_seed': SEED, '_batches': N_BATCHES, '_pairs': len(pages),
        'pairs': {p['pid']: {'src_id': p['src_id'], 'pool': p['pool'],
                             'provenance': p['provenance'], 'source_key': p['source_key'],
                             'mined_key': p['mined_key'],
                             'builder_pair_id': p['builder_pair_id'],
                             'src_batch': p['src_batch'],
                             'new_batch': p['new_batch']}
                  for p in sorted(pages, key=lambda x: x['pid'])},
    }
    with open(IDMAP, 'w') as fh:
        json.dump(idmap, fh, indent=1, sort_keys=False)
    print('wrote %s (%d pairs)' % (os.path.relpath(IDMAP, V6), len(idmap['pairs'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
