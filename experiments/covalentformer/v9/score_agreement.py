#!/usr/bin/env python3
"""Inter-extractor agreement for the v9 pilot.

Compares __a.json (primary) against __b.json (independent duplicate) per paper.
Reports, separately and without compositing:
  - episode counts and level occupancy (does the SECOND reader find the same amount of reasoning?)
  - pair selection: Jaccard and F1 over DIRECTION-AGNOSTIC pair identity
  - direction agreement on the shared pairs, cross-tabbed by direction_basis strength
  - linkage-class agreement on the shared pairs

Direction-agnostic matching is deliberate: two readers who find the same chemical relationship but
disagree on which compound is the parent AGREE about the pair and DISAGREE about direction. Scoring
them as a miss conflates the two, which is the C09 error.
"""
import json, glob, os, sys, collections

def load(p):
    try: return json.load(open(p))
    except Exception: return None

def pairs_of(d):
    out = {}
    for e in (d or {}).get('episodes') or []:
        for pc in e.get('pair_changes') or []:
            b = str(pc.get('before') or '').strip().lower()
            a = str(pc.get('after') or '').strip().lower()
            if not b or not a: continue
            key = tuple(sorted((b, a)))          # direction-agnostic identity
            out.setdefault(key, []).append({
                'ordered': (b, a),
                'dir': pc.get('observed_direction'),
                'basis': pc.get('direction_basis'),
                'link': pc.get('intent_pair_link'),
            })
    return out

def level_count(d, k):
    n = 0
    for e in (d or {}).get('episodes') or []:
        v = e.get(k)
        t = (v or {}).get('text') if isinstance(v, dict) else (v if isinstance(v, (str, list)) else None)
        if t: n += 1
    return n

rows, tot_i, tot_u, dir_same, dir_diff, link_same, link_tot = [], 0, 0, 0, 0, 0, 0
strong = {'author_stated', 'explicit_design_progression', 'author_stated_intent'}
cross = collections.Counter()
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else 'data/v9_pilot100/out'
print('scoring %s\n' % OUT_DIR)
for fb in sorted(glob.glob(os.path.join(OUT_DIR, '*__b.json'))):
    pid = os.path.basename(fb).split('__')[0]
    fa = os.path.join(OUT_DIR, '%s__a.json' % pid)
    A, B = load(fa), load(fb)
    if not A or not B: continue
    PA, PB = pairs_of(A), pairs_of(B)
    I = set(PA) & set(PB); U = set(PA) | set(PB)
    tot_i += len(I); tot_u += len(U)
    for k in I:
        a0, b0 = PA[k][0], PB[k][0]
        agree = a0['ordered'] == b0['ordered']
        dir_same += agree; dir_diff += (not agree)
        sa = a0['basis'] in strong and b0['basis'] in strong
        cross[('both strong' if sa else 'one weak', 'same' if agree else 'REVERSED')] += 1
        link_tot += 1; link_same += (a0['link'] == b0['link'])
    rows.append((pid, len(A.get('episodes') or []), len(B.get('episodes') or []),
                 len(PA), len(PB), len(I), len(U)))

if not rows:
    print('no duplicate pairs scored yet'); sys.exit()
print('INTER-EXTRACTOR AGREEMENT  (%d papers with both readings)\n' % len(rows))
print('%-13s %7s %7s %7s %7s %6s %6s' % ('paper','epA','epB','prA','prB','shared','union'))
for r in rows: print('%-13s %7d %7d %7d %7d %6d %6d' % r)
print()
print('PAIR SELECTION (direction-agnostic)')
print('  shared %d / union %d  -> pooled Jaccard %.1f%%' % (tot_i, tot_u, 100*tot_i/max(1,tot_u)))
pa = sum(r[3] for r in rows); pb = sum(r[4] for r in rows)
if pa and pb:
    prec, rec = tot_i/pb, tot_i/pa
    if prec+rec: print('  F1 %.1f%%  (A as reference)' % (100*2*prec*rec/(prec+rec)))
print()
print('DIRECTION, on the %d shared pairs' % (dir_same+dir_diff))
if dir_same+dir_diff:
    print('  same %d (%.1f%%) | reversed %d (%.1f%%)'
          % (dir_same, 100*dir_same/(dir_same+dir_diff), dir_diff, 100*dir_diff/(dir_same+dir_diff)))
    for k in sorted(cross): print('    %-12s %-9s %d' % (k[0], k[1], cross[k]))
print()
if link_tot: print('LINKAGE CLASS agreement on shared pairs: %d/%d (%.1f%%)'
                   % (link_same, link_tot, 100*link_same/link_tot))
print()
for k in ('objective','hypothesis','strategy'):
    a = sum(level_count(load(os.path.join(OUT_DIR, '%s__a.json' % r[0])), k) for r in rows)
    b = sum(level_count(load(os.path.join(OUT_DIR, '%s__b.json' % r[0])), k) for r in rows)
    print('  %-11s A=%d  B=%d' % (k, a, b))
