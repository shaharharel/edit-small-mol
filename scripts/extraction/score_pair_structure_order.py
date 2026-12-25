#!/usr/bin/env python3
"""Was A's structure available before B's was designed? The one test that decides whether a mined
pair is usable as a pocket-conditioned training row.

THE DEFECT THIS REPLACES. Our previous labelling contract asked for a destination residue
("redirect the amide toward LYS369"). It failed independent review because the labeller could see
B's co-crystal, which a model cannot see at inference. Mining the authors' own prose was supposed
to fix that by capturing intent stated "before any structure existed" -- but that premise is wrong.
These sentences are written at manuscript time by authors who already hold B's structure, so the
leak moved from the labeller to the author and `reason_type` grades a sentence's grammar, not its
epistemic status.

THE REFRAME THAT RESCUES IT. A model proposing an edit to A has A's pocket and nothing else. So the
requirement is not that no structure existed -- it is that **B's** structure did not inform the
stated aim. That is checkable: PDB deposition dates are public. A pair where A was deposited before
B is one where the design step ran forward in time, from a pocket the model would also have. A pair
where B is the only deposit, or predates A, is the suspect case.

So each pair gets one of:

  FORWARD        date(A) < date(B)            -- usable: the aim preceded B's structure
  A_ONLY         A deposited, B not           -- usable: no B structure exists to leak
  SAME_DAY       same deposition date         -- a batch deposit; order unknown, treat as suspect
  BACKWARD       date(B) < date(A)            -- suspect: B's pocket existed before the step
  B_ONLY         B deposited, A not           -- suspect: the only structure is the product's
  UNKNOWN        a date could not be resolved

A second, orthogonal purity signal is also reported where the extraction recorded it: an aim the
paper itself contradicts cannot have been back-written, because the manuscript preserves the wrong
prior.

Dates come from the RCSB data API, one request per accession, cached on disk.
"""
import argparse
import collections
import json
import os
import re
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'
API = 'https://data.rcsb.org/rest/v1/core/entry/%s'


def canon_pdb(code):
    if not code:
        return None
    c = re.sub(r'[^0-9A-Za-z]', '', str(code)).upper()
    if len(c) == 8 and c.startswith('0000'):
        c = c[4:]
    return c if re.fullmatch(r'[0-9][0-9A-Z]{3}', c) else None


def load_cache(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def deposit_date(code, cache, pause):
    """-> 'YYYY-MM-DD' or None. Cached, because these never change."""
    if code in cache:
        return cache[code]
    try:
        req = urllib.request.Request(API % code, headers={'User-Agent': UA})
        d = json.load(urllib.request.urlopen(req, timeout=30))
        date = ((d.get('rcsb_accession_info') or {}).get('deposit_date') or '')[:10] or None
    except urllib.error.HTTPError as e:
        date = 'NOTFOUND' if e.code == 404 else None
    except Exception:
        date = None
    cache[code] = date
    time.sleep(pause)
    return date


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xtr', default=os.path.join(PAPERS, 'extracted_full'))
    ap.add_argument('--cache', default=os.path.join(PAPERS, 'pdb_deposit_dates.json'))
    ap.add_argument('--pause', type=float, default=0.08)
    ap.add_argument('--write', action='store_true', help='write the verdict back into each pair')
    a = ap.parse_args()

    rows, files = [], []
    for f in sorted(os.listdir(a.xtr)):
        if f.startswith('batch_') and f.endswith('.json') and 'PENDING' not in f:
            data = json.load(open(os.path.join(a.xtr, f)))
            files.append((f, data))
            rows += data
    print('pairs loaded: %d from %d batches' % (len(rows), len(files)))

    codes = set()
    for r in rows:
        for side in ('a', 'b'):
            c = canon_pdb(r.get('pdb_id_%s' % side))
            if c:
                codes.add(c)
    print('distinct accessions to date: %d' % len(codes))

    cache = load_cache(a.cache)
    need = [c for c in sorted(codes) if c not in cache]
    for i, c in enumerate(need):
        deposit_date(c, cache, a.pause)
        if (i + 1) % 50 == 0:
            json.dump(cache, open(a.cache, 'w'))
            print('  dated %d/%d' % (i + 1, len(need)), flush=True)
    json.dump(cache, open(a.cache, 'w'))
    good = {k: v for k, v in cache.items() if v and v != 'NOTFOUND'}
    print('dates resolved: %d of %d accessions  (%d not found in the PDB)'
          % (len(good), len(codes), sum(1 for c in codes if cache.get(c) == 'NOTFOUND')))

    st = collections.Counter()
    for f, data in files:
        for r in data:
            ca, cb = canon_pdb(r.get('pdb_id_a')), canon_pdb(r.get('pdb_id_b'))
            da, db = good.get(ca), good.get(cb)
            if ca and cb and da and db:
                v = 'FORWARD' if da < db else ('BACKWARD' if db < da else 'SAME_DAY')
            elif ca and da and not cb:
                v = 'A_ONLY'
            elif cb and db and not ca:
                v = 'B_ONLY'
            elif not ca and not cb:
                v = 'NO_ACCESSION'
            else:
                v = 'UNKNOWN'
            st[v] += 1
            if a.write:
                r['structure_order'] = v
        if a.write:
            json.dump(data, open(os.path.join(a.xtr, f), 'w'), indent=1)

    n = len(rows)
    print('\n' + '=' * 68)
    print('WAS A\'S STRUCTURE AVAILABLE BEFORE B\'S?')
    print('=' * 68)
    for k in ('FORWARD', 'A_ONLY', 'SAME_DAY', 'BACKWARD', 'B_ONLY', 'UNKNOWN', 'NO_ACCESSION'):
        print('  %-14s %5d  (%4.1f%% of all pairs)' % (k, st[k], 100.0 * st[k] / n))
    usable = st['FORWARD'] + st['A_ONLY']
    suspect = st['SAME_DAY'] + st['BACKWARD'] + st['B_ONLY']
    print('\n  USABLE   (A preceded B, or no B structure exists) : %d  (%.1f%%)'
          % (usable, 100.0 * usable / n))
    print('  SUSPECT  (B existed first, or same-day batch)      : %d  (%.1f%%)'
          % (suspect, 100.0 * suspect / n))
    print('\n  Of the pairs that carry BOTH accessions: %d forward, %d backward, %d same day'
          % (st['FORWARD'], st['BACKWARD'], st['SAME_DAY']))

    # the orthogonal purity signal: an aim the paper itself contradicts cannot be back-written
    EXPECT = re.compile(r'\b(expected|anticipat|predict|hoped|should|we proposed|reasoned)', re.I)
    ADVERSE = re.compile(r'\b(however|but |weaker|less potent|lost|no improvement|inactive|'
                         r'did not|failed|unexpected|surpris|contrary)', re.I)
    contra = [r for r in rows
              if EXPECT.search(r.get('evidence_quote') or '')
              and ADVERSE.search((r.get('evidence_quote') or '') + ' ' + (r.get('outcome') or ''))]
    print('\n  pairs whose stated aim is contradicted in the paper itself: %d (%.1f%%)'
          % (len(contra), 100.0 * len(contra) / n))
    print('  (highest purity subset -- the manuscript preserves the wrong prior)')
    if not a.write:
        print('\n  re-run with --write to store `structure_order` on each pair')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
