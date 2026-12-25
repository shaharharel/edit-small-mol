#!/usr/bin/env python3
"""Calibrate expected pairs per version B paper against version A, and answer "how many papers
do we need?".

WHY THIS EXISTS. The version B package was ranked by how many structures each paper deposited,
and that ranking was never validated -- it was a guess that more structures means more SAR. It
also used the WRONG field: `n_entries` counts depositions, so five structures of one compound
scores 5, while `n_ligands` counts distinct drug-like ligands and is the quantity a pair needs
two of.

There is a real calibration set. 972 papers appear in BOTH version A's mined corpus and the
version B sweep, so for those we know the ligand count AND the true pair count that the PDB
pipeline extracted. Fitting the second against the first gives expected pairs per paper, which
turns the ranking into a quantity and lets us ask where the cumulative curve crosses 80%.

ONE LIMIT, STATED UP FRONT. Version A's pair counts come from the filtered PDB pipeline
(same-paper, similar-Tanimoto). That filter is exactly what version B exists to escape, so these
numbers are a LOWER BOUND on what a human reading the paper can find -- the model is calibrated
on machine-detectable pairs, not on author-stated SAR. Treat the curve as relative ranking that
happens to carry units, not as a promise of absolute yield.
"""
import argparse
import collections
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')


def load():
    cand = json.load(open(os.path.join(PAPERS, 'v2_candidate_papers.json')))
    exp = json.load(open(os.path.join(PAPERS, 'expected_pairs.json')))
    return cand, exp


def calibrate(cand, exp):
    """-> (bucket -> mean pairs, overall mean), fitted on papers in both corpora."""
    joint = []
    for r in cand:
        pm = str(r.get('pmid') or '')
        if pm in exp:
            joint.append((r.get('n_ligands') or 0, r.get('n_entries') or 0,
                          len(exp[pm].get('pairs') or [])))
    print('calibration papers (in both version A and the version B sweep): %d' % len(joint))

    # bucket by distinct ligand count; the relationship is strongly non-linear so a per-bucket
    # mean beats a single slope
    def table(idx, label):
        buckets = collections.defaultdict(list)
        for row in joint:
            n = row[idx]
            b = (2 if n <= 2 else 3 if n == 3 else 4 if n == 4 else 5 if n <= 6 else
                 7 if n <= 9 else 10 if n <= 19 else 20)
            buckets[b].append(row[2])
        print('\n  %-22s papers   mean pairs   median   zero-pair' % label)
        out = {}
        for b in sorted(buckets):
            v = buckets[b]
            out[b] = statistics.mean(v)
            print('    %-20s %6d %10.2f %8.1f %9.0f%%'
                  % ({2: '<=2', 3: '3', 4: '4', 5: '5-6', 7: '7-9', 10: '10-19',
                      20: '>=20'}[b], len(v), statistics.mean(v), statistics.median(v),
                     100.0 * sum(1 for x in v if x == 0) / len(v)))
        return out

    by_lig = table(0, 'distinct ligands')
    table(1, 'deposited entries')

    # which predictor actually orders papers better: Spearman against true pair count
    def spearman(xs, ys):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                avg = (i + j) / 2.0 + 1
                for k in range(i, j + 1):
                    r[order[k]] = avg
                i = j + 1
            return r
        rx, ry = rank(xs), rank(ys)
        n = len(xs)
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        return num / den if den else 0.0

    truth = [r[2] for r in joint]
    print('\n  ranking quality (Spearman vs true pair count)')
    print('    distinct ligands   %.3f' % spearman([r[0] for r in joint], truth))
    print('    deposited entries  %.3f' % spearman([r[1] for r in joint], truth))
    return by_lig


def bucket_of(n):
    return (2 if n <= 2 else 3 if n == 3 else 4 if n == 4 else 5 if n <= 6 else
            7 if n <= 9 else 10 if n <= 19 else 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v2'))
    ap.add_argument('--targets', default='50,80,90,95')
    a = ap.parse_args()

    cand, exp = load()
    by_lig = calibrate(cand, exp)

    # project onto the version B candidates, and onto the subset actually in the package
    shipped = set()
    ap_path = os.path.join(a.package, 'ASSIGNMENTS.tsv')
    if os.path.exists(ap_path):
        shipped = {r['pmid'] for r in csv.DictReader(open(ap_path), delimiter='\t')}

    rows = []
    for r in cand:
        if r.get('already_mined'):
            continue
        pm = str(r.get('pmid') or '')
        nl = r.get('n_ligands') or 0
        rows.append({'pmid': pm, 'n_ligands': nl, 'n_entries': r.get('n_entries') or 0,
                     'exp_pairs': by_lig.get(bucket_of(nl), 0.0),
                     'shipped': pm in shipped,
                     'journal': r.get('journal'), 'title': r.get('title')})
    rows.sort(key=lambda x: -x['exp_pairs'])

    def curve(sub, label):
        tot = sum(x['exp_pairs'] for x in sub)
        print('\n%s' % label)
        print('  papers %d   expected pairs %.0f   mean %.2f/paper' %
              (len(sub), tot, tot / max(1, len(sub))))
        run, marks = 0.0, [int(t) for t in a.targets.split(',')]
        hit = {}
        for i, x in enumerate(sub, 1):
            run += x['exp_pairs']
            for m in marks:
                if m not in hit and tot and run >= tot * m / 100.0:
                    hit[m] = (i, run)
        for m in marks:
            if m in hit:
                i, run = hit[m]
                print('    %2d%% of the expected pairs: top %5d papers (%4.0f%% of the set, '
                      '%.0f pairs)' % (m, i, 100.0 * i / len(sub), run))
        return tot

    curve(rows, 'ALL version B candidates (ranked by expected pairs)')
    ship = [x for x in rows if x['shipped']]
    if ship:
        total_ship = curve(ship, 'THE SHIPPED PACKAGE (what workers can actually read)')
        print('\n  cut points inside the package')
        run = 0.0
        for n in (250, 500, 1000, 1500, 2000, 3000, len(ship)):
            if n > len(ship):
                continue
            run = sum(x['exp_pairs'] for x in ship[:n])
            print('    top %5d papers -> %6.0f pairs (%2.0f%% of the package total)'
                  % (n, run, 100.0 * run / total_ship))

    out = os.path.join(PAPERS, 'v2_expected_pairs_ranking.json')
    json.dump(rows, open(out, 'w'), indent=1)
    print('\nwrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
