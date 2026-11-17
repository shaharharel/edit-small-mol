#!/usr/bin/env python
"""Fetch every PDB structure referenced by pocket_pairs_v3.jsonl. RESUMABLE.

This is the foundation of the covalent adapter: without the structures there is no reactive
residue, no electrophile atom, no post-covalent geometry and no pocket. 1,284 distinct PDB IDs
across both sides of 5,689 pairs.

RESUMABLE BY CONSTRUCTION -- it skips any id whose file already exists and is non-trivial in
size. Every previous long job in this project that was not resumable had to be restarted from
zero at least once (the A100 self-terminated mid-task; an ssh client timeout orphaned a 51-min
run). A download loop over 1,284 network calls is exactly that shape.

Writes data/pdb/<ID>.pdb and a manifest with per-id status so failures are visible rather than
silently reducing coverage -- the coverage number must come from the manifest, not from an
assumption that every id resolved.
"""
from __future__ import annotations
import os, sys, json, time, argparse, collections
import urllib.request
import urllib.error

URL = 'https://files.rcsb.org/download/%s.pdb'
MIN_BYTES = 2000          # anything smaller is an error page, not a structure


def fetch_one(pid, dst, timeout=30):
    path = os.path.join(dst, '%s.pdb' % pid)
    if os.path.exists(path) and os.path.getsize(path) >= MIN_BYTES:
        return 'cached', os.path.getsize(path)
    try:
        req = urllib.request.Request(URL % pid, headers={'User-Agent': 'covalentformer/1.0'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        return 'http_%d' % e.code, 0
    except Exception as e:
        return 'err_%s' % type(e).__name__, 0
    if len(data) < MIN_BYTES:
        return 'too_small', len(data)
    tmp = path + '.part'
    with open(tmp, 'wb') as fo:
        fo.write(data)
    os.replace(tmp, path)          # atomic: a killed job never leaves a truncated .pdb
    return 'ok', len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='data/instructions/pocket_pairs_v3.jsonl')
    ap.add_argument('--dst', default='data/pdb')
    ap.add_argument('--manifest', default='data/pdb_manifest.json')
    ap.add_argument('--sleep', type=float, default=0.1)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.dst, exist_ok=True)
    ids = set()
    for line in open(a.pairs):
        r = json.loads(line)
        for k in ('pdb_a', 'pdb_b'):
            v = r.get(k)
            if v:
                ids.add(str(v).strip().upper())
    ids = sorted(ids)
    if a.limit:
        ids = ids[:a.limit]
    print('distinct PDB ids: %d' % len(ids)); sys.stdout.flush()

    man = {}
    if os.path.exists(a.manifest):
        try:
            man = json.load(open(a.manifest))
        except Exception:
            man = {}

    stat = collections.Counter()
    t0 = time.time()
    for i, pid in enumerate(ids):
        st, n = fetch_one(pid, a.dst)
        man[pid] = {'status': st, 'bytes': n}
        stat[st] += 1
        if st == 'ok':
            time.sleep(a.sleep)                       # be polite to RCSB only on real fetches
        if (i + 1) % 50 == 0 or i + 1 == len(ids):
            with open(a.manifest, 'w') as fo:         # checkpoint the manifest as we go
                json.dump(man, fo, indent=1)
            el = time.time() - t0
            print('  %4d/%4d  %6.1fs  %s' % (i + 1, len(ids), el, dict(stat)))
            sys.stdout.flush()

    with open(a.manifest, 'w') as fo:
        json.dump(man, fo, indent=1)
    ok = sum(1 for v in man.values() if v['status'] in ('ok', 'cached'))
    print('\nDONE  %d/%d structures available (%.1f%%)' % (ok, len(ids), 100.0 * ok / max(len(ids), 1)))
    print('status breakdown: %s' % dict(stat))
    print('COVERAGE IS FROM THE MANIFEST, not from the id list -- failures above are real gaps.')


if __name__ == '__main__':
    main()
