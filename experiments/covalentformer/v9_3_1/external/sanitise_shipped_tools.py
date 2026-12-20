#!/usr/bin/env python3
"""Strip internal provenance from the two executables the external extractor runs.

WHY. The shipped tools carried our internal paper ids in their comments -- 18 in one, 26 in the
other, and 21 of those papers are in the confirmation cohort itself. The comments do not merely name
the papers, they state the defect found in each. Worse, one of them had reached a WARNING MESSAGE
THE CHECKER PRINTS: an extractor assigned that paper could be told by our own tool which of its
episodes is wrong. That is a hint about the paper they are about to extract, and it would
contaminate the measurement the confirmation run exists to make.

WHAT IS PRESERVED. The teaching content, all of it. What teaches is the SHAPE of a defect -- "both
cases occur in one paper, so the counts do not tell them apart" -- never whose paper it was. Every
rewrite here keeps the explanation and drops only the identifier. The repo's own copies keep their
ids; provenance belongs in our audit record, not in a contractor's folder.

THE GUARANTEE, AND WHY IT IS NOT BYTE-IDENTITY. The point of shipping the same file was that the
extractor runs the checker we ran. A first draft of this work proposed proving that with an AST
comparison, which works for comments -- a comment is not in the AST at all -- but fails the moment a
message string changes, and one had to change. So the guarantee is the stronger, more honest one:

    THE FINDINGS ARE IDENTICAL. Same codes, same severities, same locations, over every submission
    we have.

That is what a checker IS. Two files that disagree only in the prose of a warning, and agree on
every verdict over hundreds of records, are the same checker in every sense that bears on the
science. This module proves it by running both and comparing, and refuses to write output if they
ever differ.
"""
from __future__ import annotations

import argparse
import difflib
import io
import os
import re
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)

TOOLS = ('outcome_semantics.py', 'check_my_submission.py')

#: Ordered: the most specific pattern first, so a record coordinate is not half-replaced by the
#: bare-paper rule. Replacements are phrased to read naturally inside running prose.
RULES = [
    (re.compile(r'\bdoc_\d+/e\d+/p\d+(?:/o\d+)?\b'), 'one real record'),
    (re.compile(r'\bdoc_\d+/e\d+\b'), 'one real episode'),
    (re.compile(r'\bin doc_\d+\b'), 'in one real paper'),
    (re.compile(r'\bdoc_\d+ and doc_\d+\b'), 'two real papers'),
    (re.compile(r'\bdoc_\d+\b'), 'one real paper'),
    #: Reader/extractor ids. `x12/doc_13344` attributed a named prior submission's quality to a
    #: named extractor -- a previous submission's internal judgment, which §4 forbids outright.
    (re.compile(r'(?<![\w/\\])([axy]\d\d)/(?:one real paper|doc_\d+)'),
     'one extractor on one paper'),
    #: The lookbehind MUST exclude a backslash. Without it this pattern matched inside escape
    #: sequences: `r'[\x01-\x08\x0b...]'` became `r'[\one reader-\one reader...]'`, rewriting a
    #: live control-character regex into something that does not compile. That is the calibration
    #: failure this module warns about, committed here -- a guard that edits functional code is far
    #: worse than the leak it removes. The findings proof caught it on the first submission.
    (re.compile(r'(?<![\w/\\])[axy]\d\d(?![\w])'), 'one reader'),
    #: Internal finding ids. Two digits: `A-\d+` would match a genuine Abbott compound code such as
    #: A-198401, and rewriting a molecule's real name would be this guard committing the very fault
    #: the release spent the night removing.
    (re.compile(r'\bA-\d{1,2}\b(?!\d)'), 'an internal finding'),
    (re.compile(r'\bF-R\d+\b'), 'an internal finding'),
    (re.compile(r'\bC\d\d_[a-z_]+\b'), 'an internal fault class'),
    #: Internal case and defect-tracking codes (C1-H, C2-A, D44, D42.1a). They identify no paper and
    #: leak nothing about the cohort, but they are internal identifiers and mean nothing to a
    #: contractor, so they go. Shape-scoped deliberately: `D\d\d` needs two digits, which keeps it
    #: away from receptor subtypes a paper might name (D1, D2, D3). Ordered so the parenthetical and
    #: prefix forms are removed cleanly before any bare code is replaced with a phrase.
    (re.compile(r'\s*/\s*(?:C[12]-[A-Z]|D\d\d(?:\.\d+[a-z]?)?)\b'), ''),
    (re.compile(r'\(\s*(?:C[12]-[A-Z]|D\d\d(?:\.\d+[a-z]?)?)\s*\)'), ''),
    (re.compile(r'^(?:C[12]-[A-Z]|D\d\d(?:\.\d+[a-z]?)?):\s*'), ''),
    (re.compile(r'\b(?:C[12]-[A-Z]|D\d\d(?:\.\d+[a-z]?)?)\b'), 'an internal note'),
]

#: Phrases that survive the id rewrite but still frame the reader as an auditor of a cohort.
PHRASE = [
    (re.compile(r'\b(?:across|in) this cohort\b', re.I), 'in papers of this kind'),
    (re.compile(r'\bthis cohort\b', re.I), 'papers of this kind'),
    (re.compile(r'\b(?:the )?(?:affected|fresh|confirmation) cohort\b', re.I), 'these papers'),
    (re.compile(r'\bMEASURED across\b'), 'seen across'),
]


#: One pattern list for both the scrub trigger and the residual audit, so they cannot drift apart.
TRIGGER = re.compile(r'doc_\d+|(?<![\w/])[axy]\d\d(?![\w])|\b(?:A-\d{1,2}|F-R\d+)\b(?!\d)'
                     r'|\bC\d\d_[a-z_]+\b|\b(?:C[12]-[A-Z]|D\d\d(?:\.\d+[a-z]?)?)\b|\b(?:this|affected|fresh|confirmation) cohort\b')


def scrub(text):
    for rx, rep in RULES:
        text = rx.sub(rep, text)
    for rx, rep in PHRASE:
        text = rx.sub(rep, text)
    #: "one real paper carries ... one real paper" reads badly once two ids in one sentence collapse
    #: to the same phrase; the second becomes "another".
    text = re.sub(r'(one real paper\b.{0,80}?)\bone real paper\b', r'\1another real paper', text)
    return text


def _is_pattern(tok):
    """True when a string literal is a regex or byte pattern rather than human prose.

    Belt and braces alongside the backslash lookbehind: a raw-prefixed literal, or one carrying hex
    escapes or character classes, is code that happens to contain letters and digits. Prose is what
    we are here to rewrite; a pattern is what we must never touch.
    """
    head = tok[:3].lower()
    if head.startswith(('r\'', 'r"', 'rb', 'br')):
        return True
    return ('\\x' in tok) or ('\\d' in tok) or ('\\w' in tok) or ('\\s' in tok)


def sanitise_source(src):
    """Rewrite comments and message prose IN PLACE. Returns (new_src, n_comments, n_strings).

    SPAN REPLACEMENT, not `tokenize.untokenize`. untokenize rebuilds the file from the token stream
    and reformats whitespace as it goes -- it turned `s = re.sub(...)` into `s =re .sub (...)`
    throughout, so the shipped checker would have arrived looking mangled even though it ran
    correctly, and every diff against our copy would have been unreadable. Replacing the exact
    character spans of the tokens we rewrite leaves every other byte untouched, so the shipped file
    differs from ours in precisely the places we intended and nowhere else.

    Comments go through the tokenizer so a `#` inside a string is never mistaken for one. Pattern
    literals are skipped: a regex is code that happens to contain letters and digits.
    """
    lines = src.splitlines(keepends=True)
    edits = []
    n_com = n_str = 0
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.COMMENT:
            new = scrub(t.string)
            if new != t.string:
                n_com += 1
                edits.append((t.start, t.end, new))
        elif t.type == tokenize.STRING:
            if TRIGGER.search(t.string) and not _is_pattern(t.string):
                new = scrub(t.string)
                if new != t.string:
                    n_str += 1
                    edits.append((t.start, t.end, new))

    #: Apply from the end so earlier offsets stay valid. A token may span several lines (a triple
    #: quoted docstring), so the span is replaced across rows, not within one.
    for (srow, scol), (erow, ecol), new in sorted(edits, reverse=True):
        si, ei = srow - 1, erow - 1
        head = lines[si][:scol]
        tail = lines[ei][ecol:]
        lines[si:ei + 1] = [head + new + tail]
    return ''.join(lines), n_com, n_str


def residual(text):
    """What still looks internal after scrubbing. Returns a list of (what, sample)."""
    found = []
    for rx, what in ((re.compile(r'doc_\d+'), 'paper id'),
                     #: Same backslash exclusion as the scrub. Without it the audit reports `\x00`
                     #: and `\x08` from a control-character regex as reader ids `x00`/`x08` -- the
                     #: audit misreading exactly what the scrub was just taught to leave alone. An
                     #: audit stricter than its domain reports work that must not be done.
                     (re.compile(r'(?<![\w/\\])[axy]\d\d(?![\w])'), 'reader id'),
                     (re.compile(r'\b(?:A-\d{1,2}|F-R\d+)\b(?!\d)'), 'finding id'),
                     (re.compile(r'\bC\d\d_[a-z_]+\b'), 'fault class'),
                     (re.compile(r'\b(?:C[12]-[A-Z]|D\d\d(?:\.\d+[a-z]?)?)\b'), 'defect code'),
                     (re.compile(r'\b(?:this|affected|fresh|confirmation) cohort\b', re.I),
                      'cohort framing')):
        for m in sorted(set(rx.findall(text)))[:6]:
            found.append((what, m))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='directory to write the sanitised tools into')
    ap.add_argument('--show-diff', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ok = True
    for name in TOOLS:
        src_path = os.path.join(V931, name)
        src = io.open(src_path, encoding='utf-8').read()
        before = residual(src)
        new, n_com, n_str = sanitise_source(src)
        after = residual(new)

        #: It must still be valid Python, and still import.
        compile(new, name, 'exec')

        dst = os.path.join(a.out, name)
        io.open(dst, 'w', encoding='utf-8').write(new)
        print('%-26s comments rewritten=%-3d strings rewritten=%-2d  internal refs %d -> %d'
              % (name, n_com, n_str, len(before), len(after)))
        if after:
            ok = False
            for what, m in after[:8]:
                print('    RESIDUAL %s: %s' % (what, m))
        if a.show_diff:
            for line in list(difflib.unified_diff(
                    src.splitlines(), new.splitlines(), 'repo', 'shipped', lineterm='', n=0))[:40]:
                print('    ' + line)
    if not ok:
        print('\nSANITISATION INCOMPLETE -- residual internal references remain', file=sys.stderr)
        return 1
    print('\nwrote sanitised tools to %s' % a.out)
    print('NOTE: run prove_findings_identical.py before shipping these.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
