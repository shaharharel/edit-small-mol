#!/usr/bin/env python
"""Aggregate + machine-check the intent-first literature extraction.

Runs every check we can run without a human over a directory of mined intent files,
and prints the yield distribution we need before scaling to 100-500 papers.

Checks per intent:
  quote_verbatim   -- the quote is a real span of the paper (body or captions), after
                      normalising line-break hyphenation, ligatures and whitespace.
                      This is the rule that caught a round where the extractor produced
                      fluent sentences containing no author intent at all.
                      Reported in three tiers, because a strict string test over-reports:
                      22% of quotes failed it on the first run and NONE were fabricated.
                      PyMuPDF leaves the running page header ("P. Li, H.-M. Liu /
                      European Journal of Medicinal Chemistry 191 (2020) 112107 27") inside
                      the sentence it interrupts, and the extractor correctly omits it, so
                      the quote is closer to the printed paper than our own haystack is.
                      The gap allowance is 4,000 characters, not a few hundred: this corpus's
                      text layer injects a running header AND a page number mid-sentence, and
                      in one measured case about 2,400 tokens of figure text. An independent
                      check of 799 quotes found 736 exact, 55 needing ordered matching across
                      injected furniture, and 3 genuine -- so a naive substring audit reports
                      roughly 33% PHANTOM failures on these files. Coverage, with a generous
                      gap, is the only honest test.
  smarts_parse     -- every non-null smarts_from/smarts_to compiles in RDKit. A wrong
                      SMARTS is worse than null: it silently matches the wrong pairs.
  residues_in_quote-- every string in residues_verbatim actually appears in the quote.
                      A previous round recorded Thr212/Thr286, which are substrate
                      phosphosites on Tau and cyclin D1, not residues of the target.

Usage:
  python scripts/extraction/lit_intent_aggregate.py \
      --intents data/lit_extract/intents --packets data/lit_extract/round4
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

LIG = {'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl', '–': '-', '—': '-',
       '‐': '-', '‑': '-', '’': "'", '‘': "'", '“': '"', '”': '"', '\xa0': ' '}

# One-letter residue notation (L244) as well as three-letter (Leu241). The one-letter
# form is what my earlier regex missed on every CLK1 co-crystal residue in the
# Leucettinibs paper, so it is included here deliberately.
AA3 = ('Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val')
RES_RE = re.compile(r'\b(?:%s)[-\s]?\d{1,4}\b' % AA3, re.I)
RES1_RE = re.compile(r'\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}\b')


# Elsevier's text layer writes '=' as the vulgar fraction one-quarter and the en-dash in a
# range as a literal 'e': "IC50 ¼ 9.4e38.9 mM" means "IC50 = 9.4-38.9 uM". These MUST be
# mapped BEFORE NFKC, because NFKC expands the fraction to '1/4' and a correctly transcribed
# "IC50 = 9.4" then cannot match the packet at all. Eur J Med Chem is 27 of 100 papers in
# this corpus, so the effect is not marginal: a verbatim gate built on NFKC-first is
# mis-firing on a quarter of the papers rather than catching paraphrase.
PRE_NFKC = {'\u00bc': '=', '\u2044': '/'}


def norm(s: str) -> str:
    s = s or ''
    for k, v in PRE_NFKC.items():
        s = s.replace(k, v)
    s = unicodedata.normalize('NFKC', s)
    for k, v in LIG.items():
        s = s.replace(k, v)
    # 'e' standing in for an en-dash between two numbers: 9.4e38.9 -> 9.4-38.9
    s = re.sub(r'(?<=\d)e(?=\d)', '-', s)
    s = re.sub(r'-\s*\n\s*', '', s)      # line-break hyphenation
    s = re.sub(r'\s+', ' ', s)
    return s.strip().lower()


def squash(s: str) -> str:
    """Alphanumerics only. Kills the hyphenation disagreements that are not errors:
    the paper prints 'abul-hajj' and 'abulhajj' on the same page, and '4-phenoxy-7a'
    arrives from the PDF as '4-phenoxy7a'."""
    return re.sub(r'[^a-z0-9]', '', norm(s))


def quote_tier(quote: str, hay_sq: str, max_gap: int = 4000):
    """'exact' | 'splice' | 'absent' against the squashed haystack.

    A quote is walked forward in the longest runs that still occur in the paper; each
    time it stops matching we look ahead up to max_gap characters for where it resumes.
    That is what a running page header dropped into the middle of a sentence looks like,
    and a long quote can cross several of them, so the number of gaps is not capped --
    what is judged is COVERAGE, the fraction of the quote found in the paper in order.

    exact  : the whole quote is one contiguous span
    splice : >=95% covered in order -- real text, our haystack is the thing with junk in it
    absent : below that. This is the only tier that means the extractor wrote something
             the paper does not say, and on the 20-paper sample it is the tier we audit.
    """
    q = squash(quote)
    if not q:
        return 'absent', 0.0, 0
    if q in hay_sq:
        return 'exact', 1.0, 0
    pos, qi, gaps, covered = 0, 0, 0, 0
    while qi < len(q):
        lo, hi = 0, len(q) - qi
        while lo < hi:
            m = (lo + hi + 1) // 2
            if hay_sq.find(q[qi:qi + m], pos) >= 0:
                lo = m
            else:
                hi = m - 1
        if lo >= 12:
            at = hay_sq.find(q[qi:qi + lo], pos)
            pos, qi, covered = at + lo, qi + lo, covered + lo
            if qi >= len(q):
                break
            gaps += 1
            nxt = hay_sq.find(q[qi:qi + 12], pos)
            if nxt >= 0 and nxt - pos <= max_gap:
                pos = nxt
                continue
        # could not resume: skip one quote character and keep trying
        qi += 1
    frac = covered / len(q)
    return ('splice' if frac >= 0.95 else 'absent'), frac, gaps


def load_packet_text(packets: Path, stem_hints):
    """Return normalised haystack for a paper, trying each hint as a packet filename."""
    for h in stem_hints:
        p = packets / f'{h}.json'
        if p.exists():
            d = json.loads(p.read_text())
            return norm((d.get('body_text') or '') + '\n' + (d.get('caption_text') or '')), p.name
    return None, None


def smarts_ok(s):
    if not s:
        return None
    try:
        from rdkit import Chem
        return Chem.MolFromSmarts(s) is not None
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--json-out')
    a = ap.parse_args()

    idir, pdir = Path(a.intents), Path(a.packets)
    files = sorted(idir.glob('*.json'))
    if not files:
        sys.exit(f'no intent files in {idir}')

    rows, failures = [], []
    for f in files:
        d = json.loads(f.read_text())
        paper = d.get('paper', {})
        # The brief now emits ONE `records` list; `intents` is the superseded key. Reading
        # only `intents` silently reported every new-format file as containing nothing.
        intents = d.get('records') or d.get('intents') or []
        trend = d.get('trend_only', [])

        # The mined files are not all named doc_<id>: two early ones carry a slug.
        hints = [f.stem]
        if paper.get('doc_id'):
            hints.append(f"doc_{paper['doc_id']}")
        hay, packet_name = load_packet_text(pdir, hints)
        hay_sq = re.sub(r'[^a-z0-9]', '', hay) if hay is not None else None

        r = dict(file=f.name, packet=packet_name, kind=paper.get('paper_kind'),
                 structural=paper.get('does_structural_work'),
                 evidence=paper.get('structural_evidence'),
                 target=(paper.get('target') or '?')[:34],
                 n=len(intents), trend=len(trend),
                 prosp=0, retro=0, pocket=0, resid=0, smarts=0,
                 q_ok=0, q_splice=0, q_bad=0, s_bad=0, r_bad=0)

        for it in intents:
            t = (it.get('intent_type') or '').lower()
            r['prosp'] += t == 'prospective'
            r['retro'] += t == 'retrospective'
            if it.get('pocket_related'):
                r['pocket'] += 1
            res = it.get('residues_verbatim') or []
            if res:
                r['resid'] += 1
            tr = it.get('transformation') or {}
            sf, st = tr.get('smarts_from'), tr.get('smarts_to')
            if sf and st:
                r['smarts'] += 1
            for s in (sf, st):
                if smarts_ok(s) is False:
                    r['s_bad'] += 1
                    failures.append((f.name, it.get('intent_id'), 'smarts', s))

            q = norm(it.get('quote', ''))
            if hay is not None:
                tier, frac, gaps = quote_tier(it.get('quote', ''), hay_sq)
                if tier == 'exact':
                    r['q_ok'] += 1
                elif tier == 'splice':
                    r['q_splice'] += 1
                else:
                    r['q_bad'] += 1
                    failures.append((f.name, it.get('intent_id'),
                                     'quote_absent cov=%.2f gaps=%d' % (frac, gaps),
                                     (it.get('quote') or '')[:110]))

            q_sq = squash(it.get('quote', ''))
            for rv in res:
                if squash(rv) not in q_sq:
                    r['r_bad'] += 1
                    failures.append((f.name, it.get('intent_id'), 'residue_not_in_quote', rv))
        rows.append(r)

    hdr = (f"{'file':26} {'kind':14} {'struct':6} {'n':>4} {'prosp':>5} {'retro':>5} "
           f"{'pock':>5} {'res':>4} {'smrt':>5} {'trend':>5} {'qBAD':>5} {'sBAD':>5} {'rBAD':>5}")
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        print(f"{r['file'][:26]:26} {str(r['kind'])[:14]:14} {str(r['structural'])[:6]:6} "
              f"{r['n']:4d} {r['prosp']:5d} {r['retro']:5d} {r['pocket']:5d} {r['resid']:4d} "
              f"{r['smarts']:5d} {r['trend']:5d} {r['q_splice']:5d} {r['q_bad']:5d} "
              f"{r['s_bad']:5d} {r['r_bad']:5d}")

    def tot(k):
        return sum(r[k] for r in rows)

    n = tot('n') or 1
    print('-' * len(hdr))
    print(f"{len(rows)} papers, {tot('n')} intents, {tot('trend')} trend_only")
    print(f"  prospective      {tot('prosp'):5d}  ({tot('prosp')/n:.0%})")
    print(f"  retrospective    {tot('retro'):5d}  ({tot('retro')/n:.0%})")
    print(f"  pocket_related   {tot('pocket'):5d}  ({tot('pocket')/n:.0%})")
    print(f"  residue-level    {tot('resid'):5d}  ({tot('resid')/n:.0%})")
    print(f"  both SMARTS      {tot('smarts'):5d}  ({tot('smarts')/n:.0%})")
    print(f"  median intents/paper {sorted(r['n'] for r in rows)[len(rows)//2]}")
    print(f"  structural work: {sum(1 for r in rows if r['structural'])}/{len(rows)} papers")
    print(f"CHECKS  quote exact {tot('q_ok')}  header-spliced {tot('q_splice')}  "
          f"ABSENT {tot('q_bad')}   smarts_parse fail {tot('s_bad')}   "
          f"residue_not_in_quote {tot('r_bad')}")
    unmatched = [r['file'] for r in rows if r['packet'] is None]
    if unmatched:
        print(f"  NOTE no packet matched (quote check skipped): {', '.join(unmatched)}")

    if failures:
        print('\nfirst 30 failures:')
        for x in failures[:30]:
            print('  ', ' | '.join(str(y) for y in x))

    if a.json_out:
        Path(a.json_out).write_text(json.dumps({'rows': rows, 'failures': failures}, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
