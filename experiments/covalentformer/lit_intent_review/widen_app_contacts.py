#!/usr/bin/env python
"""Recompute the contacts list in a built items.json out to 5 A, in place.

The card listed the residues within 4.0 A, capped at 8. That cap was set when the list was a
decoration beside the molecule; now that reviewers are being asked to check a residue claim
against it, two things are wrong with it. The 4.0 A cutoff drops the 4-5 A band, which is 17% of
the residues these reasons correctly name and is ordinary contact distance once you remember the
cofold has no hydrogens. And a cap of 8 silently hides the rest of the pocket, so a residue that
IS in contact can be missing from the list for no reason the reviewer can see.

As with the depictions, only the one field is rewritten and every other field is copied through,
so a card someone has already judged is the same card afterwards.

    python experiments/covalentformer/lit_intent_review/widen_app_contacts.py \
        --items app/items.json --out app/items.json --max-dist 5.0 --cap 18
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def w3():
    spec = importlib.util.spec_from_file_location(
        'w3', os.path.join(ROOT, 'experiments/covalentformer/build_w3_pocket_prompts.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def contacts_for(cif, max_dist, cap, mod):
    import numpy as np
    prot, lig = mod.read_cofold(cif)
    if not prot or not lig:
        return None
    lxyz = np.asarray([L['xyz'] for L in lig])
    res = {}
    for P in prot:
        d = float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']), axis=1)))
        if d <= max_dist:
            k = '%s%s' % (P['res'], P['rn'])
            res[k] = min(res.get(k, 9.9), round(d, 2))
    return sorted(res.items(), key=lambda kv: kv[1])[:cap]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-dist', dest='max_dist', type=float, default=5.0)
    ap.add_argument('--cap', type=int, default=18)
    a = ap.parse_args()

    mod = w3()
    raw = json.load(open(a.items))
    items = raw if isinstance(raw, list) else raw.get('items', [])
    done = skipped = 0
    before = after = 0
    for it in items:
        st = it.get('structure') or {}
        cif = st.get('pose_a')
        if not cif:
            skipped += 1
            continue
        full = cif if os.path.isabs(cif) else os.path.join(ROOT, cif)
        if not os.path.exists(full):
            skipped += 1
            continue
        try:
            c = contacts_for(full, a.max_dist, a.cap, mod)
        except Exception:
            c = None
        if not c:
            skipped += 1
            continue
        before += len(st.get('contacts') or [])
        st['contacts'] = c
        after += len(c)
        done += 1

    tmp = a.out + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(raw, fh)
    os.replace(tmp, a.out)
    print('recomputed %d cards at %.1f A (cap %d), skipped %d -> %s'
          % (done, a.max_dist, a.cap, skipped, a.out))
    print('  listed residues per card: %.1f -> %.1f'
          % (before / max(1, done), after / max(1, done)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
