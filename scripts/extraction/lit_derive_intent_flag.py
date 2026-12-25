#!/usr/bin/env python
"""Derive `is_design_intent` from the quote text alone, so it stops being an opinion.

Two blind extractors, same brief, same papers: record counts land within 1.5x and quote
Jaccard is 0.69-0.80, but on quotes BOTH found they assign `is_design_intent` the same way
only 70-81% of the time. One shared record in four gets a different label.

A post-pass over the extractors' own fields does not fix it, and the reason is instructive:
that repair keys off `transformation.from`/`.to` and the quote's verbs, and the extractors
disagree on those fields too -- one fills from/to where the other leaves them null for the
same sentence. Applying a deterministic rule to non-deterministic inputs inherits the
disagreement instead of resolving it. Measured: ratios went 1.13 -> 1.01 and 0.86 -> 0.92 on
two papers, 1.95 -> 1.95 on a third, and 0.40 -> 0.33 on the fourth. No convergence.

So the flag is computed HERE, from the quote only. Two extractions of the same sentence then
get the same label by construction. The extractor's job narrows to what it already does
reproducibly -- find the sentence and quote it verbatim -- and the labelling becomes a
derived field we can revise without re-reading a single paper.

The rule is the brief's own, applied to text:

  design intent  <=>  (a change is described) OR (a purpose/reason is given for a structural
                      choice), AND the sentence is not one of the known non-intent shapes.

The non-intent shapes are all things that pass a naive reason-or-group test and should not:
a pharmacophore summary ("the key elements for activity were the 2-acetyl, 4-nitro") names
groups and gives reasoning and changes nothing; a QSAR field-region description ("a
favourable steric region") gives a reason about a model, not a molecule, and was the entire
residual disagreement on doc_13343; a protein-isoform difference ("the exchange of Val at
position 523 with Ile") uses a change verb about the ENZYME, not a compound.

Usage:
  python scripts/extraction/lit_derive_intent_flag.py --intents data/lit_extract/intents_100
  python scripts/extraction/lit_derive_intent_flag.py --intents ... --apply
  python scripts/extraction/lit_derive_intent_flag.py --compare A_dir B_dir   # agreement test
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

CHANGE = re.compile(
    r'\b(replac\w+|substitut\w+|introduc\w+|remov\w+|delet\w+|append\w+|swap\w+|exchang\w+|'
    r'convert\w+|transform\w+|modif\w+|shorten\w+|lengthen\w+|extend\w+|homolog\w+|'
    r'truncat\w+|cycli[sz]\w+|methylat\w+|acetylat\w+|halogenat\w+|fluorinat\w+|'
    r'incorporat\w+|install\w+|reposition\w+|migrat\w+)\b', re.I)
CHANGE_PHRASE = re.compile(
    r'(instead of|in place of|->|→|rather than|compared (?:with|to) the|'
    r'in contrast to the|was (?:changed|altered) to)', re.I)
REASON = re.compile(
    r'\b(in order to|so as to|with the aim|aim(?:ed|ing)? (?:at|to)|designed to|sought to|'
    r'in an effort to|this prompted|to address|to probe|to improve|to reduce|to increase|'
    r'to decrease|to avoid|to enhance|to maintain|to overcome|to achieve|to confer|'
    r'attributed to|ascribed to|owing to|because of the|due to the|thereby|so that|'
    r'in order that|rational\w*|hypothesi[sz]\w+|strategy was|with the goal)\b', re.I)

# shapes that pass the tests above and are still not design intents
PHARMACOPHORE = re.compile(
    r'\b(key (?:elements?|features?|pharmacophor\w+)|pharmacophor\w+ (?:model|features?)|'
    r'essential (?:elements?|features?)|structural requirements?|'
    r'(?:are|were) (?:essential|required|important|vital|necessary) for)\b', re.I)
FIELD_REGION = re.compile(
    r'\b(steric (?:region|field|map)|electrostatic (?:region|field|map)|'
    r'(?:favou?rable|forbidden|unfavou?rable) (?:steric|electrostatic|hydrophobic|polar)|'
    r'contour map|CoMFA|CoMSIA|descriptor|q2|r2 of the model|'
    r'(?:hydrophilic|hydrophobic) signal)\b', re.I)
# a change verb applied to a protein residue rather than to a compound
PROTEIN_CHANGE = re.compile(
    r'\b(?:exchange|replacement|substitution)\s+of\s+(?:the\s+)?'
    r'(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)'
    r'\b', re.I)
RESIDUE_ONLY = re.compile(
    r'\b(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)'
    r'[-\s]?\d{1,4}\b')


def derive(quote):
    """-> (is_design_intent, reason_code). Deterministic in `quote` only."""
    q = quote or ''
    if not q.strip():
        return False, 'empty_quote'
    if PROTEIN_CHANGE.search(q):
        return False, 'protein_residue_change_not_a_compound_edit'
    if FIELD_REGION.search(q) and not CHANGE.search(q):
        return False, 'qsar_field_region'
    if PHARMACOPHORE.search(q) and not (CHANGE.search(q) or CHANGE_PHRASE.search(q)):
        return False, 'pharmacophore_summary'
    has_change = bool(CHANGE.search(q) or CHANGE_PHRASE.search(q))
    has_reason = bool(REASON.search(q))
    if has_change and has_reason:
        return True, 'change+reason'
    if has_change:
        return True, 'change_only'
    if has_reason:
        # a reason about a structural choice, even class-level, is an intent; a reason about
        # the protein alone is not, and residues-with-no-change is the signature of that
        if RESIDUE_ONLY.search(q) and not re.search(r'\b(group|moiety|substituent|ring|chain|'
                                                    r'analog\w*|derivative|scaffold)\b', q, re.I):
            return False, 'reason_about_protein_only'
        return True, 'reason_only'
    return False, 'neither_change_nor_reason'


def recs_of(d):
    return d.get('records') or d.get('intents') or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--compare', nargs=2, metavar=('A_DIR', 'B_DIR'),
                    help='measure how the derived flag agrees with each extractor, and '
                         'whether it agrees with ITSELF across the two (it must, by design)')
    a = ap.parse_args()

    if a.compare:
        sys.path.insert(0, str(Path(__file__).parent))
        from lit_intent_aggregate import squash
        from lit_intent_agreement import contains_either, overlap
        A, B = Path(a.compare[0]), Path(a.compare[1])
        print(f"{'paper':13} {'shared':>7} {'A vs B':>8} {'derived vs A':>13} "
              f"{'derived vs B':>13} {'derived self':>13}")
        print('-' * 74)
        tot = Counter()
        for fa in sorted(A.glob('doc_*.json')):
            fb = B / fa.name
            if not fb.exists():
                continue
            ra, rb = recs_of(json.loads(fa.read_text())), recs_of(json.loads(fb.read_text()))
            m, _ = overlap(ra, rb, lambda it: squash(it.get('quote', '')), contains_either)
            if not m:
                continue
            ab = da = db = dd = 0
            for i, j in m:
                x, y = ra[i].get('is_design_intent'), rb[j].get('is_design_intent')
                dx = derive(ra[i].get('quote'))[0]
                dy = derive(rb[j].get('quote'))[0]
                ab += x == y
                da += dx == x
                db += dy == y
                dd += dx == dy
            n = len(m)
            tot['n'] += n; tot['ab'] += ab; tot['da'] += da; tot['db'] += db; tot['dd'] += dd
            print(f'{fa.stem:13} {n:7d} {ab/n:8.0%} {da/n:13.0%} {db/n:13.0%} {dd/n:13.0%}')
        print('-' * 74)
        if tot['n']:
            n = tot['n']
            print(f"{'TOTAL':13} {n:7d} {tot['ab']/n:8.0%} {tot['da']/n:13.0%} "
                  f"{tot['db']/n:13.0%} {tot['dd']/n:13.0%}")
            print('\n"derived self" is the point: it is the agreement the corpus gets for '
                  'free once the flag is derived rather than judged.')
        return

    if not a.intents:
        sys.exit('need --intents or --compare')
    tally = Counter()
    for f in sorted(Path(a.intents).glob('doc_*.json')):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        key = 'records' if 'records' in d else ('intents' if 'intents' in d else None)
        if not key:
            continue
        flips = 0
        for r in d[key]:
            new, why = derive(r.get('quote'))
            old = r.get('is_design_intent')
            r['is_design_intent_derived'] = new
            r['is_design_intent_derived_why'] = why
            if old is not None and old != new:
                flips += 1
            tally[why] += 1
        tally['records'] += len(d[key])
        tally['flips'] += flips
        if a.apply:
            f.write_text(json.dumps(d, indent=1))
    print(f"{tally['records']} records · {tally['flips']} differ from the extractor's own flag "
          f"({tally['flips']/max(1, tally['records']):.0%})")
    for k, v in tally.most_common():
        if k not in ('records', 'flips'):
            print(f'   {v:6d}  {k}')
    if not a.apply:
        print('DRY RUN -- nothing written (the field is additive: '
              '`is_design_intent_derived`, the original is kept).')


if __name__ == '__main__':
    main()
