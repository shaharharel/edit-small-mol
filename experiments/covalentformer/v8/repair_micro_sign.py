"""Repair the micro sign lost at PDF text extraction, in potency contexts only.

THE BUG. `scripts/extraction/lit_paper_prepare.py` has no micro-sign handling at all. PyMuPDF
returns whatever a font's own cmap claims, so a symbol-font mu comes back as a different letter.
Two renderings appear in the corpus:

    "IC50 = 1.7 mM"   mu -> m   435 potency values in 12 papers
    "Ki  = 7.6 lM"    mu -> l    46 potency values in  8 papers   (glyph slot 0x6C)

19 papers, 481 values, each stated one SI prefix too high -- a 1000x error. Two extractors found
it independently by reading papers whose sub-micromolar compounds were printed as millimolar, and
one confirmed it against a known reference (Vemurafenib's A375P IC50 is sub-micromolar, printed
as "0.37 mM").

WHAT THIS DOES *NOT* FIX. A delta is log(a/b), so a unit error applied to BOTH members cancels
exactly. This repair therefore does not change a delta where both values were corrupted -- it fixes
the ABSOLUTE potency a labeller reads off the page. 18 of the 30 implausible deltas sit in papers
whose mu is intact, so the two defects are largely independent.

CORRECTION, AND IT MATTERS MORE THAN THE REST OF THIS DOCSTRING. I previously wrote that the mu
fault "does not change a single delta". That is FALSE, and a labeller proved it on doc 45323: four
of its deltas are wrong by ~3.00 log because the error was applied to ONLY ONE member of each pair.
Recorded -3.47/-3.49/-3.01/-3.04 against the table's ~-0.48/-0.49/-0.03/-0.04; the implied
after-values of 22.7, 23.8, 7.9 and 8.4 mM are the paper's uM numbers read as millimolar. The
discriminating detail is that the two CARBAMATE pairs on the same column are exact and only the four
ESTERS are shifted -- so it is compound-specific, not column-wide, and the cancellation argument
only ever held for a uniform error.

That makes this class a CORRUPTED TRAINING LABEL rather than a display artefact, which is strictly
worse than anything else in the defect census. It is also not detectable statistically: a 2.9-3.1
delta band misses two of 45323's own four bad pairs, and an intra-assay 3-log outlier check over
60,000 assays returns 2,973 hits that are mostly ordinary SAR spread (one example assay has 64
compounds spanning 3 logs). The only detector is reconciling each delta against the printed table,
which is the anchor-solve.

WHY IT IS SAFE TO LIMIT THIS TO POTENCY CONTEXTS. Buffers really are millimolar: "50 mM Tris",
"15 mM KCl". One paper's whole assay is a "15 mM KCl-depolarised guinea-pig detrusor strip", so a
blanket mM->uM rewrite would corrupt real values. 38 of the 512 "mM" occurrences are genuine
buffer concentrations. So a value is rewritten only when a potency keyword is nearby AND no
buffer/salt word is, and only in papers where the micro sign is absent from the whole document --
a paper that uses mu elsewhere was extracted correctly and its mM is real.

Every edit is counted and the repaired text carries a visible note, so a labeller can see that
the file was touched rather than trusting it silently.
"""
import argparse
import collections
import glob
import json
import os
import re

MU = re.compile(r'[µμ]')
POTENCY = re.compile(r'(IC50|IC₅₀|EC50|Ki|Kd|Kb|GI50|CC50|LD50|ED50|pIC50|pEC50|'
                     r'potenc|activit|inhibit|affinit|antagonis|agonis|cytotox)', re.I)
BUFFER = re.compile(r'(Tris|HEPES|MOPS|PIPES|KCl|NaCl|MgCl|CaCl|LiCl|EDTA|EGTA|DTT|BSA|'
                    r'buffer|phosphate|NaH2PO4|KH2PO4|bicarbonate|glucose|sucrose|mannitol|'
                    r'ATP|ADP|GTP|NADPH|NADH|NAD|DMSO|saline|Krebs|Ringer|depolaris|depolariz|'
                    r'ionic strength|pH\s)', re.I)
# The two observed corruptions: a number followed by mM or lM where uM was meant.
#
# The number may itself be a RANGE whose dash was eaten by the same font bug: "IC50 8e12 mM" is
# "8-12 uM" with the en-dash rendered as the letter e, and "0.7e48 mM" is "0.7-48 uM". A spot
# check caught six of these surviving the first pass in one paper, because a plain \d+ cannot
# match "8e12". Note this is NOT scientific e-notation -- "8e12 uM" as a power of ten would be
# absurd for a potency, and the surrounding text reads as a range in every case seen.
NUM = r'\d+(?:\.\d+)?(?:e\d+(?:\.\d+)?)?'
CORRUPT = re.compile(r'(?<![\w.])(%s)(\s*)([ml])M(?![\w])' % NUM)

# A BARE COLUMN HEADER CARRIES NO NUMBER, so CORRUPT never matches it. A labeller found three
# cases: Table 1 headers reading "IC50 (mM)" and "IC50 (M)" where uM was meant, and a labeller
# reading the header alone is off by three to six orders of magnitude while every value under it
# was repaired. Headers are matched separately, and only when the unit sits in a potency header.
# A -log OR p-PREFIXED AXIS IN MOLAR IS CORRECT, NOT CORRUPT. A labeller retracted two of its own
# header flags on exactly this: "-log EC50 (M)" is a proper molar axis on a log scale, and so was a
# second paper's. So the header rule must not fire when the statistic is already a log form -- the
# negative lookbehind rejects a preceding "-log"/"p", and the p-prefixed names are handled
# separately below by flagging the scale rather than guessing a prefix.
# Any log form in molar is a correct axis: "-log EC50 (M)", "log IC50 (M)", "pKi". My first cut
# only rejected the hyphenated "-log" and still rewrote a bare "log IC50 (M)", which is the same
# mistake one spelling over -- exactly the shape of failure this file documents elsewhere.
LOGFORM = re.compile(r'(?:-\s*)?\blog\s*$', re.I)
HEADER = re.compile(r'\b(IC50|IC₅₀|EC50|Ki|Kd|Kb|GI50|CC50|LD50|ED50|'
                    r'pKi|pIC50|pEC50)(\s*)\(\s*([ml]|)M\s*\)', re.I)

NOTE = ('\n\n[NOTE FROM THE BUILD: this paper was extracted without its micro signs, so '
        'micromolar concentrations printed as "mM" or "lM". %d potency values have been '
        'repaired to "µM". Buffer and salt concentrations were left alone, and really are '
        'millimolar. If a repaired value looks wrong, trust the paper and say so.]\n')


def repair_text(text):
    """Return (new_text, n_fixed, n_left_alone). Only potency contexts are touched."""
    if MU.search(text):
        return text, 0, 0                      # mu intact -> nothing was lost
    fixed = [0]
    skipped = [0]

    def sub(m):
        num, sp, letter = m.group(1), m.group(2), m.group(3)
        lo = max(0, m.start() - 110)
        hi = min(len(text), m.end() + 110)
        window = text[lo:hi]
        if POTENCY.search(window) and not BUFFER.search(window):
            fixed[0] += 1
            return '%s%sµM' % (num, sp)
        skipped[0] += 1
        return m.group(0)

    def subhead(m):
        stat, sp, letter = m.group(1), m.group(2), m.group(3)
        if LOGFORM.search(text[max(0, m.start() - 12):m.start()]):
            skipped[0] += 1
            return m.group(0)                  # "log IC50 (M)" / "-log EC50 (M)" are correct
        # "pKi (mM)" is doubly wrong -- a p-scale is unitless -- so flag rather than guess a prefix.
        if stat.lower().startswith('p'):
            fixed[0] += 1
            return '%s%s(LOG SCALE -- the printed unit is an extraction artefact)' % (stat, sp)
        fixed[0] += 1
        return '%s%s(µM)' % (stat, sp)

    text2 = CORRUPT.sub(sub, text)
    return HEADER.sub(subhead, text2), fixed[0], skipped[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True, help='directory of task json files to repair')
    ap.add_argument('--out', help='write repaired copies here (default: alongside, *.repaired)')
    ap.add_argument('--in-place', action='store_true',
                    help='overwrite the task files; requires --yes')
    ap.add_argument('--yes', action='store_true')
    ap.add_argument('--report', default='results/v8/micro_repair.json')
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.tasks, '*.json')))
    if not files:
        raise SystemExit('no task files under %s' % a.tasks)
    if a.in_place and not a.yes:
        raise SystemExit('--in-place needs --yes; it rewrites the handed-out task files')
    out_dir = a.out or (a.tasks.rstrip('/') + '_microfix')
    if not a.in_place:
        os.makedirs(out_dir, exist_ok=True)

    st = collections.Counter()
    per_paper = {}
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            st['unparseable'] += 1
            continue
        t = d.get('paper_text') or ''
        new, nfix, nskip = repair_text(t)
        doc = str(d.get('doc_id') or os.path.basename(f))
        if nfix:
            d['paper_text'] = new + (NOTE % nfix)
            d['micro_sign_repaired'] = nfix
            st['papers repaired'] += 1
            st['values repaired'] += nfix
            st['buffer values left alone'] += nskip
            per_paper[doc] = {'repaired': nfix, 'left_alone': nskip}
        elif not MU.search(t) and t:
            st['mu absent but nothing in a potency context'] += 1
        else:
            st['mu intact (untouched)'] += 1
        target = f if a.in_place else os.path.join(out_dir, os.path.basename(f))
        json.dump(d, open(target, 'w'))

    print('task files: %d' % len(files))
    for k, v in st.most_common():
        print('  %-44s %d' % (k, v))
    print()
    if per_paper:
        print('  worst affected:')
        for doc, r in sorted(per_paper.items(), key=lambda x: -x[1]['repaired'])[:10]:
            print('    %-10s %4d repaired, %d buffer values left alone'
                  % (doc, r['repaired'], r['left_alone']))
    print()
    print('  NOTE: this changes no delta. A delta is log(a/b), so a unit error on both members')
    print('  cancels; what this fixes is the absolute potency a labeller reads.')
    if not a.in_place:
        print('  wrote repaired copies to %s' % out_dir)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    json.dump({'summary': dict(st), 'per_paper': per_paper}, open(a.report, 'w'), indent=1)
    print('  wrote %s' % a.report)


if __name__ == '__main__':
    main()
