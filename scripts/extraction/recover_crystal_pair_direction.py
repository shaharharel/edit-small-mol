#!/usr/bin/env python3
"""Recover a DESIGN DIRECTION for the crystallographic pair corpus (the g3/g4 7,069).

WHY THIS EXISTS. The crystal corpus was built by pairing two depositions of one protein and then
assigning which molecule is the "input" BY COIN FLIP. The g4 labeller brief says so outright --
"nothing here says which molecule came first ... the direction is assigned by a coin flip, do not
write as though one were an optimisation of the other" -- and that single instruction is why the
corpus carries design intent on 1% of its 7,692 sentences. To ask a labeller for intent, the pair
has to have a direction.

THE RECOVERY, AND THE FREE HALF OF IT. PDB deposition dates are public and a pair's two entries are
both deposited, so date(A) vs date(B) orders every pair whose two entries were not deposited the
same day. Critically, a BACKWARD pair is not a loss: because the original orientation was a coin
flip, a pair whose later-deposited molecule happens to sit in the input slot is simply the same pair
facing the wrong way, and re-orienting it makes it FORWARD. Only SAME_DAY is genuinely undecidable
from dates.

    FORWARD    date(input) < date(analogue)   usable as built
    BACKWARD   date(analogue) < date(input)   usable AFTER re-orientation (swap the two roles)
    SAME_DAY   one batch deposit              direction undecidable from dates
    UNKNOWN    a date did not resolve

WHAT RE-ORIENTATION COSTS. The evidence packet is directional: `MODEL_INPUT.atoms` is the input
molecule's own contact table, and `site_of_change` is computed from input -> analogue. Flipping a
pair therefore needs its packet rebuilt with the roles swapped. The mmCIFs are already in the local
mirror, so that is a compute job and not a data-acquisition one -- but it is not free, and this
script reports the count so the cost is known before it is paid.

A SECOND, WEAKER SIGNAL IS REPORTED BUT NEVER USED TO DECIDE. The primary-citation year of each
entry is collected alongside the date. Where two entries come from different papers, the earlier
paper is more likely the earlier design step -- but same-day deposits are usually one paper, which
is exactly the case dates cannot settle, so citation year rarely rescues a SAME_DAY pair. It is
reported to show that, not to break ties.

    python recover_crystal_pair_direction.py --report
    python recover_crystal_pair_direction.py --write-manifest out.json
"""
import argparse
import collections
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'
API = 'https://data.rcsb.org/rest/v1/core/entry/%s'
EVID = os.path.join(ROOT, 'data', 'pdb_mirror', 'v7_evidence.jsonl')
# Shared with score_pair_structure_order.py on purpose: the literature run and this one need the
# same dates, and an entry's deposit date never changes.
CACHE = os.path.join(ROOT, 'data', 'source_papers', 'pdb_deposit_dates.json')
META = os.path.join(ROOT, 'data', 'source_papers', 'pdb_entry_meta.json')


def canon_pdb(code):
    if not code:
        return None
    c = re.sub(r'[^0-9A-Za-z]', '', str(code)).upper()
    if len(c) == 8 and c.startswith('0000'):
        c = c[4:]
    return c if re.fullmatch(r'[0-9][0-9A-Z]{3}', c) else None


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def fetch(code, dates, meta, pause):
    """One request fills both caches. -> (date|'NOTFOUND'|None, citation_year|None)"""
    if code in dates and code in meta:
        return dates[code], meta[code].get('year')
    date, year = None, None
    try:
        req = urllib.request.Request(API % code, headers={'User-Agent': UA})
        d = json.load(urllib.request.urlopen(req, timeout=30))
        date = ((d.get('rcsb_accession_info') or {}).get('deposit_date') or '')[:10] or None
        cit = d.get('rcsb_primary_citation') or {}
        year = cit.get('year')
    except urllib.error.HTTPError as e:
        date = 'NOTFOUND' if e.code == 404 else None
    except Exception:
        date = None
    dates[code] = date
    meta[code] = {'year': year}
    time.sleep(pause)
    return date, year


def read_pairs(path):
    """-> [(pair_id, input_entry, analogue_entry)]"""
    out = []
    for line in open(path):
        try:
            d = json.loads(line)
        except Exception:
            continue
        pid = d.get('pair')
        if not pid:
            continue
        a = canon_pdb(pid.split()[0])
        b = canon_pdb((d.get('LABEL_ONLY') or {}).get('analogue_pdb'))
        out.append((pid, a, b))
    return out


def classify(da, db):
    if not da or not db or 'NOTFOUND' in (da, db):
        return 'UNKNOWN'
    return 'FORWARD' if da < db else ('BACKWARD' if db < da else 'SAME_DAY')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evidence', default=EVID)
    ap.add_argument('--cache', default=CACHE)
    ap.add_argument('--meta', default=META)
    ap.add_argument('--pause', type=float, default=0.08)
    ap.add_argument('--offline', action='store_true',
                    help='classify from the cache only; fetch nothing')
    ap.add_argument('--write-manifest', default=None)
    a = ap.parse_args()

    pairs = read_pairs(a.evidence)
    print('pairs in the evidence corpus: %d' % len(pairs))
    codes = sorted({c for _p, x, y in pairs for c in (x, y) if c})
    print('distinct PDB entries:          %d' % len(codes))

    dates, meta = load(a.cache), load(a.meta)
    need = [c for c in codes if c not in dates or dates.get(c) is None]
    if a.offline:
        print('offline: %d entries have no cached date and will classify as UNKNOWN' % len(need))
    elif need:
        print('fetching %d deposition dates (cached; one request each)...' % len(need),
              flush=True)
        for i, c in enumerate(need):
            fetch(c, dates, meta, a.pause)
            if (i + 1) % 100 == 0:
                json.dump(dates, open(a.cache, 'w'))
                json.dump(meta, open(a.meta, 'w'))
                print('  %d/%d' % (i + 1, len(need)), flush=True)
        json.dump(dates, open(a.cache, 'w'))
        json.dump(meta, open(a.meta, 'w'))

    good = {k: v for k, v in dates.items() if v and v != 'NOTFOUND'}
    print('dates resolved: %d of %d entries'
          % (sum(1 for c in codes if c in good), len(codes)))

    st = collections.Counter()
    rows = []
    for pid, x, y in pairs:
        v = classify(good.get(x), good.get(y))
        st[v] += 1
        rows.append({'pair': pid, 'input_entry': x, 'analogue_entry': y,
                     'input_date': good.get(x), 'analogue_date': good.get(y),
                     'direction': v,
                     'reorient_required': v == 'BACKWARD',
                     'input_year': (meta.get(x) or {}).get('year'),
                     'analogue_year': (meta.get(y) or {}).get('year')})

    n = max(1, len(pairs))
    print('\n' + '=' * 66)
    print('DESIGN DIRECTION RECOVERED FROM DEPOSITION ORDER')
    print('=' * 66)
    for k in ('FORWARD', 'BACKWARD', 'SAME_DAY', 'UNKNOWN'):
        print('  %-9s %5d  %5.1f%%' % (k, st[k], 100.0 * st[k] / n))
    usable = st['FORWARD'] + st['BACKWARD']
    print('\n  directed (FORWARD + re-orientable BACKWARD): %d  (%.1f%%)'
          % (usable, 100.0 * usable / n))
    print('    usable as built, no rebuild        : %d' % st['FORWARD'])
    print('    need the packet rebuilt role-swapped: %d' % st['BACKWARD'])

    sd = [r for r in rows if r['direction'] == 'SAME_DAY']
    diff = [r for r in sd if r['input_year'] and r['analogue_year']
            and r['input_year'] != r['analogue_year']]
    print('\n  SAME_DAY pairs whose two entries cite DIFFERENT years: %d of %d'
          % (len(diff), len(sd)))
    print('  (reported, never used to decide -- a same-day deposit is usually one paper)')

    if a.write_manifest:
        json.dump(rows, open(a.write_manifest, 'w'), indent=1)
        print('\nwrote %s (%d rows)' % (a.write_manifest, len(rows)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
