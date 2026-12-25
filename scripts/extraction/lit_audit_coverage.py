#!/usr/bin/env python
"""Catch an extraction that silently skipped part of its paper.

Every other check we run is about whether a record is CORRECT: the quote is verbatim, the
SMARTS parses, the flags cohere. None of them can see a record that was never written. That
is not hypothetical -- one extractor read a sibling fork's scratchpad dump, concluded the
`caption_text` belonged to a different paper, and skipped its caption pass entirely. It
produced no wrong quote, so it passed validation, and the loss was found only by an audit.

So this looks for silence where the source has content, by comparing each output against its
own packet:

  caption_blind     the packet has a substantial caption channel and the output has no
                    record sourced from it. doc_125304 has 20,399 caption chars and 17
                    "SAR analysis" captions; the first extraction of it recorded 0.
  residue_blind     the packet names residues and the output has `pocket_related` records
                    but not one populated `residues_verbatim`. Legitimate sometimes -- rule 3
                    strips protein-structure narrative, which is where residues often live --
                    but it means the paper joins nothing on residues, so it must be visible.
  thin              records per 10k characters of body text far below the batch median.
  illegal_flags     `is_design_intent: false` with `reason_stated: true` makes a record
                    vanish from every filter at once.
  no_compounds      a paper with hundreds of curated molecules where almost no record names
                    one, which breaks identity resolution for that paper.

Nothing here is automatically a defect. Each is a question the output cannot answer about
itself, which is why the flag names a suspicion rather than an error.

Usage:
  python scripts/extraction/lit_audit_coverage.py \
      --intents data/lit_extract/intents_100 --packets data/lit_extract/round100
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

# An article START, not a citation: a received/revised date block or an ABSTRACT heading.
# A single paper has exactly one, at the top. One appearing deep in the body means the PDF
# text layer has pulled in the NEXT article from the same issue -- measured on 4 of 98
# packets, independently confirmed in all four.
#
# This is the one contamination no other check can see: a quote lifted from the bleed region
# IS verbatim, so the quote audit passes it, and its compound labels then resolve against the
# wrong doc_id -- failing silently, or colliding with a same-numbered compound in the real
# paper. Counting mastheads or foreign DOIs does NOT work: a review's bibliography carries
# hundreds of other papers' DOIs and would flag every review.
ARTICLE_START = re.compile(
    r'(Received\s+(?:for\s+publication\s+)?[A-Z][a-z]+\s+\d{1,2},?\s*(?:19|20)\d\d'
    r'|\bABSTRACT\s*[::]|\bReceived:\s|Revised:\s)', re.I)


def bleed_offsets(body, frac=0.25):
    """Offsets of article-start markers past `frac` of the document."""
    return [m.start() for m in ARTICLE_START.finditer(body or '')
            if m.start() > frac * max(1, len(body or ''))]


def recs_of(d):
    return d.get('records') or d.get('intents') or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--min-caption-chars', type=int, default=6000)
    ap.add_argument('--thin-factor', type=float, default=0.35,
                    help='flag a paper below this multiple of the batch median density')
    a = ap.parse_args()

    rows = []
    for f in sorted(Path(a.intents).glob('doc_*.json')):
        pk = Path(a.packets) / f.name
        if not pk.exists():
            continue
        try:
            d = json.loads(f.read_text())
        except Exception as e:
            rows.append(dict(doc=f.stem, bad=f'unreadable: {e}'))
            continue
        p = json.loads(pk.read_text())
        R = recs_of(d)
        body = len(p.get('body_text') or '')
        cap = len(p.get('caption_text') or '')
        pres = len(p.get('residues_mentioned_body') or [])
        bleed = bleed_offsets(p.get('body_text') or '')
        # a record is suspect only if its quote actually sits in the bleed region
        from_bleed = 0
        if bleed:
            hay = p.get('body_text') or ''
            cut = min(bleed)
            tail = hay[cut:]
            for r in R:
                q = (r.get('quote') or '')[:60]
                if q and q in tail:
                    from_bleed += 1
        rows.append(dict(
            doc=f.stem, n=len(R), body=body, cap=cap, packet_residues=pres,
            bleed=len(bleed), from_bleed=from_bleed,
            cap_recs=sum(1 for r in R if (r.get('evidence_location') or '') == 'caption'),
            pocket=sum(1 for r in R if r.get('pocket_related')),
            with_res=sum(1 for r in R if r.get('residues_verbatim')),
            named=sum(1 for r in R if r.get('compounds_named')),
            illegal=sum(1 for r in R if r.get('is_design_intent') is False
                        and r.get('reason_stated') is True),
            density=len(R) / max(1, body / 10000.0)))

    ok = [r for r in rows if 'bad' not in r]
    if not ok:
        raise SystemExit(f'no readable outputs in {a.intents}')
    med = st.median([r['density'] for r in ok])

    print(f'{len(ok)} outputs · median density {med:.1f} records per 10k body chars\n')
    hdr = (f"{'doc':14} {'recs':>5} {'dens':>5} {'capch':>7} {'caprec':>6} "
           f"{'pocket':>6} {'wRes':>5} {'named':>6} {'illegal':>7}  flags")
    print(hdr)
    print('-' * len(hdr))
    counts = {}
    for r in sorted(ok, key=lambda x: x['doc']):
        flags = []
        if r['cap'] >= a.min_caption_chars and r['cap_recs'] == 0:
            flags.append('caption_blind')
        if r['pocket'] and r['packet_residues'] and not r['with_res']:
            flags.append('residue_blind')
        if r['density'] < med * a.thin_factor:
            flags.append('thin')
        if r['illegal']:
            flags.append('illegal_flags')
        if r['n'] and r['named'] / r['n'] < 0.15:
            flags.append('no_compounds')
        if r.get('bleed'):
            flags.append(f"article_bleed({r['from_bleed']}_records_in_it)")
        for fl in flags:
            counts[fl] = counts.get(fl, 0) + 1
        if flags:
            print(f"{r['doc'][:14]:14} {r['n']:5d} {r['density']:5.1f} {r['cap']:7d} "
                  f"{r['cap_recs']:6d} {r['pocket']:6d} {r['with_res']:5d} {r['named']:6d} "
                  f"{r['illegal']:7d}  {','.join(flags)}")
    bad = [r for r in rows if 'bad' in r]
    for r in bad:
        print(f"{r['doc'][:14]:14} {r['bad']}")

    print('-' * len(hdr))
    if counts:
        print('suspicions: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
    else:
        print('no suspicions raised')
    print(f'clean: {len(ok) - len({r["doc"] for r in ok if any([r["cap"] >= a.min_caption_chars and r["cap_recs"] == 0, r["pocket"] and r["packet_residues"] and not r["with_res"], r["density"] < med * a.thin_factor, r["illegal"], r["n"] and r["named"]/r["n"] < 0.15])})}/{len(ok)}')
    print('\nA flag is a question, not a verdict: re-read that paper\'s packet before '
          'accepting or dismissing it.')


if __name__ == '__main__':
    main()
