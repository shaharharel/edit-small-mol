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

UNORDERED AND DIRECTED JACCARD ARE REPORTED SEPARATELY, never blended: the unordered figure is
agreement about WHICH pairs exist, the directed figure folds in agreement about which way round
they go, and one number cannot carry both.

PER-PAPER MEDIAN BESIDE THE POOLED FIGURE. Pooling lets the biggest paper set the number -- in the
v9.3 duplicate set the median paper agrees at 0.82 while the pooled figure is 0.713, because
doc_30775 (reader B found 0 of 30 pairs) and doc_14594 drag the pool down. Both are true; only
reporting the pool makes the typical paper look worse than it is.

EPISODE COUNTS ARE NOT A YIELD OR AGREEMENT METRIC (E42). Episode segmentation is a presentation
choice: readers disagree 27% on episodes against 13% on pairs, and doc_13145 gave 15 episodes
against 11 with exactly 63 pairs both times and a pair Jaccard of 1.000. The episode columns below
are DESCRIPTIVE, and `episode_agreement()` exists only to raise if anyone tries.

AN EMPTY UNION IS UNDEFINED, NOT PERFECT AGREEMENT. Two readers who both found no pairs in a paper
have not agreed about anything; counting that paper as Jaccard 1.00 inflates the median and the
count of papers at perfect agreement out of no observation at all.
"""
import json, glob, os, sys, collections, statistics


class NoObservations(ValueError):
    """An agreement figure was asked for where nothing was observed. 0/0 is not 1.00."""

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

def jaccard(a, b):
    """|A n B| / |A u B|, or None when the union is EMPTY -- undefined, never 1.00."""
    a, b = set(a), set(b)
    u = a | b
    return (len(a & b) / len(u)) if u else None


def pair_sets(d, directed=False):
    """The paper's pairs as a set: unordered labels by default, ORDERED when directed=True."""
    out = set()
    for e in (d or {}).get('episodes') or []:
        for pc in e.get('pair_changes') or []:
            bb = str(pc.get('before') or '').strip().lower()
            aa = str(pc.get('after') or '').strip().lower()
            if not bb or not aa:
                continue
            out.add((bb, aa) if directed else tuple(sorted((bb, aa))))
    return out


def agreement(reading_a, reading_b):
    """Agreement between two readings of ONE paper. Pure; the tests drive this.

    Unordered and directed Jaccard side by side, plus direction agreement computed ONLY over the
    pairs BOTH readers found -- a pair only one reader found is a selection disagreement and
    carries no information about direction. Returns None for a Jaccard whose union is empty.
    """
    ua, ub = pair_sets(reading_a), pair_sets(reading_b)
    da, db = pair_sets(reading_a, directed=True), pair_sets(reading_b, directed=True)
    shared = ua & ub
    oa = {tuple(sorted(p)): p for p in da}
    ob = {tuple(sorted(p)): p for p in db}
    same = sum(1 for k in shared if oa.get(k) == ob.get(k))
    return {
        'n_pairs_a': len(ua), 'n_pairs_b': len(ub),
        'n_shared': len(shared), 'n_union': len(ua | ub),
        'jaccard_unordered': jaccard(ua, ub),
        'jaccard_directed': jaccard(da, db),
        'n_direction_scored': len(shared),
        'n_direction_same': same,
        'direction_agreement': (same / len(shared)) if shared else None,
        'definition': 'unordered Jaccard = agreement on WHICH pairs exist; directed Jaccard also '
                      'requires the same parent/child orientation; direction agreement is scored '
                      'ONLY over pairs both readers found. An empty union is None, not 1.00.',
    }


def pooled_and_median(per_paper):
    """Pooled Jaccard AND the per-paper median, side by side, over a list of agreement() dicts.

    Papers with an empty union are excluded from the median and named, instead of entering it as
    perfect agreement.
    """
    js = [p['jaccard_unordered'] for p in per_paper if p['jaccard_unordered'] is not None]
    si = sum(p['n_shared'] for p in per_paper)
    un = sum(p['n_union'] for p in per_paper)
    if not un:
        raise NoObservations('no pair was found by either reader in any paper; there is no '
                             'agreement to report and 0/0 is not 100% agreement')
    ds = sum(p['n_direction_same'] for p in per_paper)
    dn = sum(p['n_direction_scored'] for p in per_paper)
    return {
        'n_papers': len(per_paper),
        'n_papers_with_no_pairs_either_reader': sum(
            1 for p in per_paper if p['jaccard_unordered'] is None),
        'pooled_jaccard_unordered': si / un,
        'median_jaccard_unordered': statistics.median(js) if js else None,
        'n_papers_at_1.00': sum(1 for j in js if j == 1.0),
        'n_shared': si, 'n_union': un,
        'direction_agreement': (ds / dn) if dn else None,
        'n_direction_same': ds, 'n_direction_scored': dn,
        'definition': 'pooled lets the biggest paper set the number; the median is the typical '
                      'paper. Both, always. Papers where neither reader found a pair are '
                      'excluded from the median, not counted as perfect agreement.',
    }


def episode_agreement(*_a, **_k):
    """Refuses. Episode counts are not an agreement or yield metric (E42)."""
    raise ValueError(
        'episode counts are NOT an agreement or yield metric. Segmentation is a presentation '
        'choice: readers disagree 27% on episodes against 13% on pairs, and doc_13145 gave 15 '
        'episodes against 11 with exactly 63 pairs both times and a pair Jaccard of 1.000. '
        'Score pairs.')


def level_count(d, k):
    n = 0
    for e in (d or {}).get('episodes') or []:
        v = e.get(k)
        t = (v or {}).get('text') if isinstance(v, dict) else (v if isinstance(v, (str, list)) else None)
        if t: n += 1
    return n

def main(argv=None):
    """The report. Kept inside a function so the module can be IMPORTED by the tests
    without executing a scan of the data directory as an import side effect."""
    rows, tot_i, tot_u, dir_same, dir_diff, link_same, link_tot = [], 0, 0, 0, 0, 0, 0
    strong = {'author_stated', 'explicit_design_progression', 'author_stated_intent'}
    cross = collections.Counter()
    argv = sys.argv[1:] if argv is None else argv
    OUT_DIR = argv[0] if argv else 'data/v9_pilot100/out'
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
    print('(epA/epB are DESCRIPTIVE. Episode counts are not an agreement or yield metric -- E42.)')
    print('%-13s %7s %7s %7s %7s %6s %6s' % ('paper','epA','epB','prA','prB','shared','union'))
    for r in rows: print('%-13s %7d %7d %7d %7d %6d %6d' % r)
    print()
    print('PAIR SELECTION (direction-agnostic)')
    if not tot_u:
        raise NoObservations('neither reader found a pair in any paper; 0/0 is not 100%% agreement')
    print('  shared %d / union %d  -> pooled Jaccard %.1f%%' % (tot_i, tot_u, 100*tot_i/tot_u))
    _per = [agreement(load(os.path.join(OUT_DIR, '%s__a.json' % r[0])),
                      load(os.path.join(OUT_DIR, '%s__b.json' % r[0]))) for r in rows]
    _agg = pooled_and_median(_per)
    print('  per-paper median Jaccard %.3f  | %d papers at 1.00 | %d papers where NEITHER reader found'
          ' a pair (undefined, excluded -- not scored as agreement)'
          % (_agg['median_jaccard_unordered'], _agg['n_papers_at_1.00'],
             _agg['n_papers_with_no_pairs_either_reader']))
    _dj = [p['jaccard_directed'] for p in _per if p['jaccard_directed'] is not None]
    if _dj:
        print('  DIRECTED Jaccard (orientation must match too): median %.3f -- reported SEPARATELY '
              'from the unordered figure, never blended' % statistics.median(_dj))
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
    return 0


if __name__ == '__main__':
    sys.exit(main())
