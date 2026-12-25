#!/usr/bin/env python
"""Harvest `label -> IUPAC name` from a paper's experimental section.

WHY THIS FIELD AND NOT ANOTHER TABLE FEATURE. Five of eight extractors on the 20-paper v6 round
asked for this, unprompted, and named it their single biggest yield lever. Their reasoning is the
same each time and it is better than my own:

  * "doc_1ff0b887's data tables are images -- the substituent columns come back blank -- yet
    mining its IUPAC names by hand gave 47 structurally-verified pairs."
  * "every change_quote a two-span pair of full IUPAC names from the experimental section, which
    is BETTER evidence than a table row (unambiguous on position, names both whole structures,
    carries no outcome language)."
  * "the IUPAC names resolved 11a/11b/11c as o/m/p-Cl (the SAR text never says)" -- about a quarter
    of that paper's pairs.
  * "the contract's 'mine the experimental section deliberately' instruction is the highest-value
    line in it."

A table row gives a substituent in a column whose meaning must be inferred; an IUPAC name gives
the whole structure with its positions stated, and it is prose, so it quotes cleanly. The same
round showed my own table work to be a convenience rather than a yield lever -- papers with every
table field empty still produced 42-49 pairs from these names alone.

HOW A NAME IS FOUND. Experimental sections write a compound one of a few ways, and all of them put
the label adjacent to the name:

    4-chloro-N-(pyridin-2-yl)benzamide (12a)        <- name then parenthesised label
    Compound 12a. 4-chloro-N-(pyridin-2-yl)...      <- label then name
    12a: 4-chloro-N-(pyridin-2-yl)benzamide         <- label, colon, name

The label is taken from the adjacency and the name is scored on IUPAC morphology -- locants,
multiplying prefixes, parent suffixes, bracket depth -- rather than on a chemistry parse, so this
file stays dependency-free and auditable. A candidate that does not look like a systematic name is
dropped rather than guessed at: a wrong name is worse than a missing one, because an extractor
would build a pair on it. That is the lesson from table_potency, which shipped a cytotoxicity
column as potency and was withdrawn.

    python experiments/covalentformer/extract_experimental_names.py --pdf <file> --verbose
    python experiments/covalentformer/extract_experimental_names.py --pkg <package dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

# Where the experimental section starts. Journals are consistent about these headings.
EXP_START = re.compile(
    r'\b(?:\d+\.?\s*)?(?:Experimental(?:\s+(?:section|procedures?|details?|part))?|'
    r'Chemistry|General\s+(?:methods?|procedures?|chemistry)|'
    r'Materials\s+and\s+methods|Synthesis\s+of)\b', re.I)
# and where it ends
EXP_END = re.compile(r'\b(?:Acknowledg(?:e)?ments?|References|Associated\s+content|'
                     r'Supporting\s+information|Author\s+information|Notes)\b', re.I)

# IUPAC morphology. None of these alone is decisive; the score is.
LOCANT = re.compile(r'\b\d{1,2}[,\-]|\(\d{1,2}[RSEZ]\)|\[\d')
SUFFIX = re.compile(r'(amide|amine|ammonium|anilide|ate|benzamide|carbaldehyde|carbonitrile|'
                    r'carboxamide|carboxylate|carboxylic\s+acid|diol|dione|ester|ether|'
                    r'hydrazide|imine|ketone|nitrile|oic\s+acid|ol\b|one\b|sulfonamide|'
                    r'sulfone|sulfoxide|thiol|triazole|urea|yl\b|ylidene|ynyl)', re.I)
PREFIX = re.compile(r'\b(bis|tris|tetra|penta|hexa|hepta|octa|deca|di|tri|mono|cyclo|'
                    r'iso|neo|sec|tert|ortho|meta|para|N\-|O\-|S\-)', re.I)
RING = re.compile(r'(benz|phen|pyrid|pyrimid|pyraz|imidaz|thiaz|oxaz|triaz|tetraz|furan|'
                  r'thioph|indol|indaz|quinol|quinaz|naphth|piperid|piperaz|morpholin|'
                  r'azetidin|pyrrolidin|pyrrol|oxetan|thian|azepan|purin|pteridin|carbazol)', re.I)
BAD = re.compile(r'(?:^|\s)(?:Table|Figure|Scheme|Chart|compound[s]?|yield|mp|bp|'
                 r'NMR|MS|HRMS|HPLC|calcd|found|anal)\b', re.I)

# label forms accepted, matching the submission checker's rule
LABEL_TXT = r"[A-Za-z]{0,3}-?\d{1,3}[A-Za-z]{0,2}(?:-\d{1,2}[a-z]?)?[*'′]?"

# GREEDY, AND ANCHORED AT A SENTENCE OR LINE BOUNDARY. The first version was lazy ({18,320}?), so
# it captured the SHORTEST legal span before the label -- the TAIL of each name. OPSIN then parsed
# ":thoxy)-6-quinazolinyl]-4-(1-pyrrolidinyl)-2-butenamide" into a fragment, and structure
# agreement against ChEMBL sat at 44.6% with every mismatch being a truncation rather than a
# wrong compound. A systematic name begins after a full stop, a newline or a tab, so the match is
# anchored there and takes as much as it can.
# NEWLINES BELONG INSIDE THE NAME. A systematic name is long and the PDF wraps it over two or
# three lines, so a character class without \n can only ever capture the name's LAST line: the
# field scored 44.6% against ChEMBL because "(E)-N-[4-[(3-chloro-4-fluorophenyl)amino]-7-methoxy-
# 6-quinazolinyl]-4-(dimethylamino)-2-butenamide" arrived as "4-(dimethylamino)-2-butenamide" --
# 9 heavy atoms where ChEMBL holds 28. Anchoring at a line start made it worse, for the same
# reason. The name may therefore span lines, and the match starts at a PARAGRAPH boundary or after
# a sentence, never mid-name.
NAME_THEN_LABEL = re.compile(r'(?:(?<=\n\n)|(?<=\.\s)|(?<=\.\n)|^)'
                             r'([A-Za-z0-9\[\]\(\)\{\},\-\'′’ \n]{18,400})\s*'
                             r'\((' + LABEL_TXT + r')\)\s*(?=[.;:]|\s|$)', re.M)
LABEL_THEN_NAME = re.compile(r'(?:Compound\s+)?(' + LABEL_TXT + r')\s*[.:]\s+'
                             r'([A-Za-z0-9\[\]\(\)\{\},\-\'′’ ]{18,320}?)(?=[.;]\s|\s*$)')


def iupac_score(s):
    """How much this string looks like a systematic name. 3+ is accepted."""
    s = s.strip()
    if len(s) < 18 or BAD.search(s):
        return 0
    # a name is mostly lowercase with hyphens and brackets, not a sentence
    words = s.split()
    if len(words) > 14:
        return 0
    sc = 0
    sc += 1 if LOCANT.search(s) else 0
    sc += 1 if SUFFIX.search(s) else 0
    sc += 1 if RING.search(s) else 0
    sc += 1 if PREFIX.search(s) else 0
    sc += 1 if s.count('-') >= 2 else 0
    sc += 1 if ('(' in s or '[' in s) else 0
    # a real name rarely contains a capitalised English word mid-string
    caps = sum(1 for w in words[1:] if w[:1].isupper() and len(w) > 3)
    sc -= caps
    return sc


# A synthesis paragraph announces its product: "...was obtained as a white solid", "Synthesis of",
# "To a solution of". Counting these is how the real section is told apart from a page footer that
# merely contains the word "Chemistry" -- the first version took the LAST matching heading and so
# selected a 260-character footer reading "Chemistry pubs.acs.org/jmc Article ...".
SYNTH_CUE = re.compile(r'(was\s+(?:obtained|prepared|synthesi[sz]ed|added|dissolved|stirred)|'
                       r'To\s+a\s+(?:solution|suspension|stirred)|'
                       r'yield|white\s+solid|yellow\s+solid|\bmp\b|\d+\s*MHz|'
                       r'HRMS|ESI|\bNMR\b|calcd)', re.I)


def experimental_text(full):
    """The experimental section, or '' when the paper does not carry one in this packet.

    The heading word alone is not enough: journals repeat "Chemistry" in a running page footer,
    and a paper's abstract often contains "Materials and methods". Each candidate heading is
    therefore scored on how much SYNTHESIS LANGUAGE follows it, and the best-scoring span wins.
    A paper whose syntheses live only in the supporting information scores zero everywhere and
    returns '' -- which is the honest answer, and several papers in this corpus are in that state.
    """
    best, best_score = '', 0
    for m in EXP_START.finditer(full):
        s = m.start()
        e = EXP_END.search(full, s + 40)
        span = full[s:e.start() if e else len(full)]
        if len(span) < 600:
            continue
        score = len(SYNTH_CUE.findall(span[:20000]))
        if score > best_score:
            best, best_score = span, score
    # fewer than a handful of synthesis cues means this is not a real experimental section
    return best if best_score >= 5 else ''


# A compound's own synthesis paragraph is the reliable place to find its name, and it is
# identifiable: it ends in characterisation data. An extractor who did this by hand described the
# pattern exactly -- "the `<Name> (<label>).` pattern beside the `HRMS ... calcd` line" -- and that
# is a far stronger anchor than scoring a string for IUPAC morphology, which is what the first
# version did and why it reached only 44.6% structure agreement.
PARA_SPLIT = re.compile(r'(?=\n\s*(?:[A-Z0-9\[\(]|Compound\s))')
CHARACTERISATION = re.compile(r'(HRMS|HR-?MS|ESI|calcd|calculated\s+for|'
                              r'\d+\s*MHz|\bNMR\b|\bmp\b\s*\d|m/z|Anal\.?\s*Calcd)', re.I)


def join_wrapped(raw):
    """Re-join a name the PDF broke over lines, without inserting a space at a hyphen break."""
    t = re.sub(r'-\s*\n\s*', '-', raw)        # a break right after a hyphen: no space
    t = re.sub(r'\s*\n\s*', '', t)            # IUPAC names carry no spaces across a break
    return ' '.join(t.split()).strip(' ,;:')


def harvest_paragraphs(text):
    """Names taken only from paragraphs that carry characterisation data.

    A synthesis paragraph names its product and then reports HRMS/NMR for it. Restricting the
    search to such paragraphs removes the two sources of error that dominated the first attempt:
    substituent phrases lifted out of running SAR prose, and partial names captured from the
    middle of a sentence. The label is whichever parenthesised label appears in the paragraph's
    opening sentence, which is where the product is declared.
    """
    out = []
    for para in PARA_SPLIT.split(text):
        if not CHARACTERISATION.search(para):
            continue
        head = para[:420]
        for m in NAME_THEN_LABEL.finditer(head):
            name = join_wrapped(m.group(1))
            if iupac_score(name) < 3:
                continue
            out.append({'label': m.group(2).strip(), 'iupac_name': name,
                        'score': iupac_score(name), 'found_as': 'synthesis_paragraph'})
            break
    return out


def harvest(text):
    out, seen = [], set()
    # the anchored pass first: its records are the trustworthy ones
    for r in harvest_paragraphs(text):
        key = (r['label'], r['iupac_name'][:40])
        if key not in seen:
            seen.add(key)
            out.append(r)
    for rx, order in ((NAME_THEN_LABEL, 'name_first'), (LABEL_THEN_NAME, 'label_first')):
        for m in rx.finditer(text):
            name, lab = (m.group(1), m.group(2)) if order == 'name_first' \
                else (m.group(2), m.group(1))
            name = join_wrapped(name)
            lab = lab.strip()
            sc = iupac_score(name)
            if sc < 3:
                continue
            key = (lab, name[:40])
            if key in seen:
                continue
            seen.add(key)
            out.append({'label': lab, 'iupac_name': name, 'score': sc, 'found_as': order})
    # one label can legitimately appear twice (a salt and its free base); keep the longest name
    best = {}
    for r in out:
        k = r['label']
        if k not in best or len(r['iupac_name']) > len(best[k]['iupac_name']):
            best[k] = r
    return sorted(best.values(), key=lambda r: r['label'])


def from_pdf(path):
    import fitz
    doc = fitz.open(path)
    full = '\n'.join(p.get_text() for p in doc)
    doc.close()
    exp = experimental_text(full)
    return harvest(exp) if exp else [], bool(exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf')
    ap.add_argument('--list', dest='lst')
    ap.add_argument('--pkg', help='add the field to every task in a built package')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    if a.pkg:
        pkg = os.path.expanduser(a.pkg)
        n = withnames = total = nosec = 0
        for f in sorted(glob.glob(os.path.join(pkg, 'tasks', '*.json'))):
            n += 1
            try:
                d = json.load(open(f))
            except ValueError:
                continue
            exp = experimental_text(d.get('body_text') or '')
            names = harvest(exp) if exp else []
            if not exp:
                nosec += 1
            d['experimental_names'] = [{'label': r['label'], 'iupac_name': r['iupac_name']}
                                       for r in names]
            if names:
                withnames += 1
                total += len(names)
            with open(f, 'w') as fh:
                json.dump(d, fh, indent=1)
        print('tasks %d | with experimental_names %d (%.1f%%) | names %d | '
              'no experimental section in packet %d'
              % (n, withnames, 100.0 * withnames / max(1, n), total, nosec))
        return 0

    paths = [a.pdf] if a.pdf else [x.strip() for x in open(os.path.expanduser(a.lst)) if x.strip()]
    tot = 0
    for p in paths:
        p = os.path.expanduser(p)
        names, had = from_pdf(p)
        tot += len(names)
        print('%-54s section:%-3s names %3d'
              % (os.path.basename(p).split('__')[0][:54], 'yes' if had else 'NO', len(names)))
        if a.verbose:
            for r in names[:6]:
                print('    %-8s %s' % (r['label'], r['iupac_name'][:96]))
    print('\ntotal names: %d over %d papers' % (tot, len(paths)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
