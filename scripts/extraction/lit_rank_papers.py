#!/usr/bin/env python
"""Pick the next batch of papers to fetch, ranked by measured yield predictors.

data/literature_intent_papers_ranked.csv carries no text-derived features -- only doc_id,
doi, journal, year, n_compounds, est_sar_pairs and title -- so selection has to run off
those. What the 20-paper run established about which of them matter:

  paper kind dominates.  Reviews gave the largest intent counts (105, 66, 49, 41) while
  QSAR/methods papers gave 1, 6 and 10. But a review's compounds come from ~150 different
  primary papers, so its pairs are CROSS-LAB by construction and cannot be treated as one
  internally consistent dataset -- which is why this script reports the two classes
  separately instead of mixing them into one ranking.

  n_compounds does NOT predict yield.  doc_14246 has 287 compounds across eight tables and
  yielded ONE intent, because they are substituent enumerations lifted from other groups'
  papers with potency and nothing else.

**The kind guess here is for SELECTION ONLY.** At extraction time `paper_kind` must still
come from the body: doc_97714 is titled "Developing steroidal aromatase inhibitors - an
effective armament to win the battle against breast cancer" and its first body line is
literally "Review article", while this classifier reads that title as a review for a
different reason. The classifier's accuracy against the 20 body-derived labels is printed
on every run, so the guess is never used without its error rate.

Usage:
  python scripts/extraction/lit_rank_papers.py --n 100 --out data/lit_extract/batch100.csv
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

RANKED = 'data/literature_intent_papers_ranked.csv'

REVIEW_TITLE = re.compile(
    r'\b(review|recent advances|recent developments|latest developments|'
    r'current (status|perspectives|advances)|an overview|a perspective|perspectives on|'
    r'progress in|advances in|from bench to clinic|therapeutic significance|'
    r'state of the art|a survey|an update|update on)\b', re.I)

QSAR_TITLE = re.compile(
    r'\b(qsar|q\.s\.a\.r|quantitative structure[- ]activity|comfa|comsia|'
    r'3d[- ]qsar|pharmacophore model|machine learning|docking study|'
    r'molecular dynamics|in silico|virtual screening|model approach)\b', re.I)

# Words that in the first run went with real structural reasoning in the body: a named
# target class whose papers habitually carry a co-crystal, and explicit structure language.
STRUCTURAL_TITLE = re.compile(
    r'\b(co[- ]?crystal|crystal structure|structure[- ]based|fragment[- ]based|'
    r'binding (mode|site)|allosteric|covalent|inhibitors? of|selective inhibitor)\b', re.I)


def guess_kind(title):
    t = title or ''
    if QSAR_TITLE.search(t):
        return 'qsar_or_methods'
    if REVIEW_TITLE.search(t):
        return 'review'
    return 'primary'


def score(row, kind):
    """Higher is a better fetch. Deliberately crude: the features are weak and pretending
    otherwise would be false precision."""
    try:
        est = float(row.get('est_sar_pairs') or 0)
    except ValueError:
        est = 0.0
    s = 0.0
    if kind == 'review':
        s += 3.0            # largest intent counts in the sample
    elif kind == 'qsar_or_methods':
        s -= 4.0            # 1, 6 and 10 intents; and no designed pairs to match
    if STRUCTURAL_TITLE.search(row.get('title') or ''):
        s += 1.5            # pocket-related intent is the scarce thing we are buying
    # est_sar_pairs helps only up to a point; n_compounds alone did not predict yield.
    s += min(est, 400) / 400.0
    try:
        yr = int(row.get('year') or 0)
        if yr >= 2010:
            s += 0.5        # co-crystals and docking are routine in the later literature
    except ValueError:
        pass
    return s


def validate(intents_dir, packets_dir):
    """Classifier accuracy against the 20 body-derived paper_kind labels."""
    pairs = []
    for f in sorted(Path(intents_dir).glob('*.json')):
        d = json.loads(f.read_text())
        truth = d.get('paper', {}).get('paper_kind')
        doc = d.get('paper', {}).get('doc_id')
        pk = Path(packets_dir) / f'doc_{doc}.json'
        if not pk.exists():
            pk = Path(packets_dir) / f'{f.stem}.json'   # two files carry a slug, not the id
        if not pk.exists() or not truth:
            continue
        title = json.loads(pk.read_text()).get('title') or ''
        pairs.append((truth, guess_kind(title), title, len(d.get('intents', []))))
    if not pairs:
        return
    ok = sum(1 for t, g, _, _ in pairs if t == g)
    print(f'kind classifier vs body-derived truth: {ok}/{len(pairs)} = {ok/len(pairs):.0%}')
    cm = Counter((t, g) for t, g, _, _ in pairs)
    for (t, g), n in sorted(cm.items()):
        flag = '' if t == g else '   <- MISCLASSIFIED'
        print(f'   truth {t:16} guess {g:16} {n:3d}{flag}')
    by_truth = {}
    for t, _g, _ti, n in pairs:
        by_truth.setdefault(t, []).append(n)
    print('median intents by TRUE kind: ' + ', '.join(
        f'{k} {sorted(v)[len(v)//2]} (n={len(v)})' for k, v in sorted(by_truth.items())))
    for t, g, ti, n in pairs:
        if t != g:
            print(f'   missed: truth={t} guess={g} intents={n} :: {ti[:88]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ranked', default=RANKED)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude-intents', default='data/lit_extract/intents')
    ap.add_argument('--packets', default='data/lit_extract/round4')
    ap.add_argument('--review-share', type=float, default=0.4,
                    help='fraction of the batch that may be reviews. Reviews yield the most '
                         'intents but their pairs are cross-lab, so a batch of nothing but '
                         'reviews would buy intent counts and lose within-assay pairs.')
    a = ap.parse_args()

    validate(a.exclude_intents, a.packets)
    print()

    # Exclude by doc_id, falling back to the packet that matches the file's stem. Keying
    # on doc_id alone excluded 6 of the 20 done papers and would have re-fetched 14.
    done = set()
    for f in Path(a.exclude_intents).glob('*.json'):
        doc = json.loads(f.read_text()).get('paper', {}).get('doc_id')
        if doc:
            done.add(str(doc))
            continue
        pk = Path(a.packets) / f'{f.stem}.json'
        if pk.exists():
            d2 = json.loads(pk.read_text()).get('doc_id')
            if d2:
                done.add(str(d2))

    rows = []
    with open(a.ranked) as f:
        for r in csv.DictReader(f):
            if str(r.get('doc_id')) in done:
                continue
            if not (r.get('doi') or '').strip():
                continue
            k = guess_kind(r.get('title'))
            rows.append((score(r, k), k, r))
    rows.sort(key=lambda x: -x[0])

    n_rev = int(a.n * a.review_share)
    picked, rev, prim = [], 0, 0
    for s, k, r in rows:
        if k == 'review':
            if rev >= n_rev:
                continue
            rev += 1
        else:
            if prim >= a.n - n_rev:
                continue
            prim += 1
        picked.append((s, k, r))
        if len(picked) >= a.n:
            break

    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'score', 'kind_guess', 'doc_id', 'doi', 'pubmed_id', 'journal',
                    'year', 'n_compounds', 'est_sar_pairs', 'title'])
        for i, (s, k, r) in enumerate(picked, 1):
            w.writerow([i, round(s, 2), k, r['doc_id'], r['doi'], r.get('pubmed_id'),
                        r.get('journal'), r.get('year'), r.get('n_compounds'),
                        r.get('est_sar_pairs'), r.get('title')])

    print(f'{len(picked)} papers picked ({rev} reviews, {prim} primary/other), '
          f'{len(done)} already-done papers excluded of {len(rows) + len(done):,} candidates')
    print(f'wrote {a.out}')
    print('\nNOTE kind_guess is for SELECTION ONLY; paper_kind must still be read from the body.')


if __name__ == '__main__':
    main()
