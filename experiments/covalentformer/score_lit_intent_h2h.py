#!/usr/bin/env python
"""Score external labellers against our automated extraction, same 98 papers, same brief.

The question this answers is narrow and specific: could labellers be trusted with 1,000
papers? Not "are they good" but "what do they find that we miss, what do we find that they
miss, and do they agree with each other".

NEITHER SIDE IS THE ANSWER KEY. That framing matters. Our extraction audited at precision
0.828-0.899 with 13 missed intents in a single paper, so scoring humans against it as truth
would punish them for our own recall gaps. What is reported instead is the symmetric
picture: ours-only, theirs-only, both, plus the two things that ARE objectively checkable --
whether a quote is verbatim, and whether a compound label resolves against ChEMBL's own
curation of that paper.

Matching is done on the QUOTE, never on the transformation text or the SMARTS. Measured
earlier: two extractors describing the identical edit wrote 'phenyl group at C-7 of the
pyrazolo[3,4-d]pyrimidin-4-one' and 'phenyl group at C-7 of the pyrazolopyrimidine', and
produced 0-1 identical SMARTS strings per paper even when the chemistry agreed. Quotes are
anchored in the source text, so they are the only stable key.

Usage:
  python experiments/covalentformer/score_lit_intent_h2h.py \
      --subs ~/Downloads/covalentformer_labelling_task/lit_intent_100/submissions \
      --ours data/lit_extract/intents_100 \
      --packets data/lit_extract/round100
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'extraction'))
try:
    from lit_resolve_compounds import build_index, resolve
except ImportError:
    build_index = resolve = None

LIG = {'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', '–': '-', '—': '-',
       '‐': '-', '‑': '-', '’': "'", '“': '"', '”': '"', '\xa0': ' '}
FLAGS = ('is_design_intent', 'reason_stated', 'matchable')


def squash(s):
    s = unicodedata.normalize('NFKC', s or '')
    for k, v in LIG.items():
        s = s.replace(k, v)
    return re.sub(r'[^a-z0-9]', '', s.lower())


def same_quote(a, b, thr=0.6):
    """Either contains the other, or they overlap enough to be the same sentence.

    One side may quote a sentence and the other the paragraph around it, which is not a
    disagreement about what the paper says."""
    if not a or not b:
        return False
    s, l = sorted((a, b), key=len)
    if len(s) >= 40 and s in l:
        return True
    # cheap overlap: shared character 12-grams
    if len(s) < 24:
        return False
    gs = {s[i:i + 12] for i in range(len(s) - 11)}
    gl = {l[i:i + 12] for i in range(len(l) - 11)}
    return len(gs & gl) / max(1, len(gs)) >= thr


def recs_of(d):
    return d.get('records') or d.get('intents') or []


def match(A, B):
    """Greedy 1-1 on quote similarity -> list of (i, j)."""
    qa = [squash(r.get('quote')) for r in A]
    qb = [squash(r.get('quote')) for r in B]
    used, out = set(), []
    for i, x in enumerate(qa):
        for j, y in enumerate(qb):
            if j in used:
                continue
            if same_quote(x, y):
                used.add(j)
                out.append((i, j))
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--json-out')
    a = ap.parse_args()

    subs = defaultdict(dict)          # doc -> labeller -> path
    for p in sorted(Path(os.path.expanduser(a.subs)).glob('*__doc_*.json')):
        m = re.match(r'^([A-Za-z0-9_-]+)__(doc_\d+)\.json$', p.name)
        if m:
            subs[m.group(2)][m.group(1)] = p
    if not subs:
        sys.exit(f'no submissions in {a.subs}')

    cx = sqlite3.connect(a.chembl_db) if Path(a.chembl_db).exists() else None
    tot = Counter()
    flag_dis = Counter()
    per_lab = defaultdict(Counter)
    rows = []

    for doc in sorted(subs):
        ours_p = Path(a.ours) / f'{doc}.json'
        if not ours_p.exists():
            tot['no_ours'] += 1
            continue
        O = recs_of(json.loads(ours_p.read_text()))
        pkt = Path(a.packets) / f'{doc}.json'
        hay = ''
        doc_id = None
        if pkt.exists():
            d = json.loads(pkt.read_text())
            hay = squash((d.get('body_text') or '') + ' ' + (d.get('caption_text') or ''))
            doc_id = d.get('doc_id')
        km = build_index(cx, doc_id) if (cx and doc_id and build_index) else (None, None)

        for lab, path in sorted(subs[doc].items()):
            try:
                T = recs_of(json.loads(path.read_text()))
            except Exception as e:
                tot['unreadable'] += 1
                print(f'  {path.name}: unreadable -- {e}')
                continue
            m = match(O, T)
            both, only_o, only_t = len(m), len(O) - len(m), len(T) - len(m)

            # objective checks on THEIR records
            nonverb = 0
            for r in T:
                q = squash(r.get('quote'))
                if hay and q and q not in hay:
                    # allow the splice tolerance the checker uses
                    g = {q[i:i + 12] for i in range(max(0, len(q) - 11))}
                    if not g or len(g & {hay[i:i + 12] for i in range(0, len(hay) - 11, 7)}) / len(g) < 0.5:
                        nonverb += 1
            lab_res = lab_tot = 0
            if km[0]:
                for r in T:
                    for c in (r.get('compounds_named') or []):
                        lab_tot += 1
                        cid, how = resolve(c, km[0], km[1])
                        lab_res += 1 if cid else 0
            fig = sum(1 for r in T if r.get('from_figure'))

            # flag agreement on the records both found
            for i, j in m:
                for f in FLAGS:
                    if O[i].get(f) != T[j].get(f):
                        flag_dis[f] += 1

            per_lab[lab]['both'] += both
            per_lab[lab]['only_theirs'] += only_t
            per_lab[lab]['only_ours'] += only_o
            per_lab[lab]['nonverbatim'] += nonverb
            per_lab[lab]['labels_resolved'] += lab_res
            per_lab[lab]['labels_total'] += lab_tot
            per_lab[lab]['from_figure'] += fig
            per_lab[lab]['papers'] += 1
            tot['papers_scored'] += 1
            rows.append(dict(doc=doc, labeller=lab, ours=len(O), theirs=len(T), both=both,
                             only_ours=only_o, only_theirs=only_t, nonverbatim=nonverb,
                             labels_resolved=lab_res, labels_total=lab_tot, from_figure=fig))

    print(f"{'labeller':10} {'papers':>6} {'both':>6} {'ours-only':>10} {'theirs-only':>12} "
          f"{'recall of ours':>15} {'nonverb':>8} {'label res':>10} {'fig':>5}")
    print('-' * 92)
    for lab, c in sorted(per_lab.items()):
        denom = c['both'] + c['only_ours']
        lr = c['labels_resolved'] / c['labels_total'] if c['labels_total'] else 0
        print(f"{lab:10} {c['papers']:6d} {c['both']:6d} {c['only_ours']:10d} "
              f"{c['only_theirs']:12d} {c['both']/denom if denom else 0:15.0%} "
              f"{c['nonverbatim']:8d} {lr:10.0%} {c['from_figure']:5d}")

    B = sum(c['both'] for c in per_lab.values())
    OO = sum(c['only_ours'] for c in per_lab.values())
    OT = sum(c['only_theirs'] for c in per_lab.values())
    print('-' * 92)
    print(f'{tot["papers_scored"]} paper-labeller pairs scored')
    print(f'  both found          {B}')
    print(f'  ours only           {OO}   (their misses, OR our false positives)')
    print(f'  theirs only         {OT}   (our misses, OR their false positives)')
    if B + OO:
        print(f'  they recover {B/(B+OO):.0%} of our records; '
              f'we recover {B/(B+OT) if B+OT else 0:.0%} of theirs')
    print(f'  union is {B+OO+OT} records against {B+OO} ours and {B+OT} theirs -- '
          f'the union is what a two-pass process would yield')
    if flag_dis:
        print('  flag disagreement on records BOTH found: ' +
              ', '.join(f'{k} {v}' for k, v in flag_dis.most_common()))
    print('\nNeither column is truth. ours-only and theirs-only each mix a genuine miss by '
          'one side with a false positive by the other, and only a chemist read of a sample '
          'separates them -- see LIT_PAIR_REVIEW_BRIEF.md for that panel.')

    # double-labelled papers: labeller-vs-labeller, the number that says whether THEY are consistent
    dbl = {d: v for d, v in subs.items() if len(v) > 1}
    if dbl:
        print(f'\n{len(dbl)} double-labelled papers, labeller vs labeller:')
        for doc, v in sorted(dbl.items()):
            labs = sorted(v)
            try:
                R = [recs_of(json.loads(v[l].read_text())) for l in labs]
            except Exception:
                continue
            mm = match(R[0], R[1])
            u = len(R[0]) + len(R[1]) - len(mm)
            print(f'   {doc:12} {labs[0]} {len(R[0]):3d} · {labs[1]} {len(R[1]):3d} · '
                  f'shared {len(mm):3d} · jaccard {len(mm)/u if u else 0:.2f}')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rows, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
