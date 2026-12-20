#!/usr/bin/env python3
"""Remove evaluation-cohort papers from the external edition of the contract.

WHY THIS IS A BUILD STEP AND NOT AN EDIT. The contract cites real audited papers as worked examples,
and eleven of them are papers the external extractors are assigned -- with the answers attached: which
field value is correct, which pairs are affected, the auditor's verdict, and in three cases the
paper's own sentence, which is a search key for whoever holds the PDF. An extractor following the
instructions was handed the answer to their own paper.

The internal contract KEEPS its citations: they are our provenance, every one of them traceable to an
audit finding, and stripping them would cost us the record. The external edition is generated, so the
decontamination belongs in the generator -- exactly as the shipped tools keep their provenance in the
repo and lose it in the copy the contractor runs. An earlier attempt edited the generated file
directly and the next build silently reverted all fifteen edits, which is the failure this module
exists to make impossible.

WHAT IS AND IS NOT CHANGED. Every rule, requirement, enum value, threshold, field name, rule number
and eligibility criterion is preserved exactly; the build asserts it by comparing the multiset of
rule-bearing tokens before and after and refusing on any difference. What changes is attribution and
searchable specifics. Three worked examples are rebuilt as DECLARED CONSTRUCTIONS: they carry the real
cases' counts, arithmetic and outcomes, and they say in the text that the sentence is constructed,
because presenting a synthesised quotation as a real one would be its own kind of dishonesty.

A paper that is NOT in the cohort keeps its citation. Nobody holds it, so nothing is disclosed, and a
real reference helps the reader.
"""
from __future__ import annotations

import collections
import re

#: (old, new). Applied to the INTERNAL contract text, before paper ids become DOIs, so the anchors
#: are stable: an id is assigned by us and never changes, whereas the DOI mapping is a build product.
RULES = [
    # --- balanced-but-wrong ordered mapping ---------------------------------------------------
    ('''same paper. doc_57816 episode 12: *"Amide, sulfonamide, alcohol, and ester derivatives in 67-70"* —
four descriptors, four compounds, `order_counts` [4, 4], perfectly balanced, and the order reading is
**wrong**; the paper refutes it two sentences later (*"The alcohol 67 and ester 68 ... sulfonamide 70
and to some degree amide 69"*). Episode 14 of the same paper is also balanced, also two-against-two,''',
     '''same paper. A constructed illustration of the exact shape, carrying the real case's counts and
outcome: *"ketone, sulfone, alcohol, and ether analogues in 21-24"* — four descriptors, four
compounds, `order_counts` [4, 4], perfectly balanced, and the order reading is **wrong**, because a
later sentence pairs them in a different order (*"the alcohol 21 and ether 22 ... sulfone 24 and to
some degree ketone 23"*). A second episode in that paper is also balanced, also two-against-two,'''),

    # --- the 5-of-11 worked example ------------------------------------------------------------
    ('#### Worked example — the ordered reading gets 5 of 11 assignments WRONG (doc_17443/e3/p4)',
     '#### Worked example — the ordered reading gets 5 of 11 assignments WRONG\n\n'
     'The sentence below is constructed; its counts, its parenthetical pattern and every error it\n'
     'contains are those of a real audited case.'),
    ('> "In both compounds **7** and **28**, we replaced the Aib residue with **A** (34, 35), **B** (36,\n'
     '> 37), **C** (38) ..."',
     '> "In both compounds **3** and **19**, we replaced the central residue with **A** (24, 25), **B** (26,\n'
     '> 27), **C** (28) ..."'),
    ('''and **five are wrong**: 39 is the acetyl and 40 the formyl, so the isovaleryl pair is **reversed**;
41 descends from **28**, not from 7; and *"(compounds 42, 43)"* is two HPLC-separated isomers of
**one** compound, both descending from 7, not a two-parent pair at all.''',
     '''and **five are wrong**: 29 is the acetyl and 30 the formyl, so that pair is **reversed**; 31
descends from **19**, not from 3; and *"(compounds 32, 33)"* is two chromatographically separated
isomers of **one** compound, both descending from 3, not a two-parent pair at all.'''),
    ('parents — (38) and (41) are singles and (42, 43) is one compound twice — and checking the',
     'parents — (28) and (31) are singles and (32, 33) is one compound twice — and checking the'),

    # --- a declared reversal is a legitimate record --------------------------------------------
    ('''doc_13344's clause has inverted adjectives and was caught the same way. In doc_76255/e3/p7 an
extractor declared a reversal and an auditor's verdict was *"if a checker flags it, the checker is
wrong."*''',
     '''Another audited clause had inverted adjectives and was caught the same way, and in a third case an
extractor declared a reversal and an auditor's verdict was *"if a checker flags it, the checker is
wrong."*'''),

    # --- endpoint must name a measured quantity, not a quality ----------------------------------
    ('the number is an IC50 — and the ambiguity is invisible in the stored row. doc_57816/e15/p0 stores',
     'the number is an IC50 — and the ambiguity is invisible in the stored row. One audited record stores'),

    # --- the unchanged tolerance. The two ratios ARE the lesson and are preserved exactly. -------
    ('''**1. `unchanged` now has a stated tolerance.** doc_13344/e0/p4 calls 140.0 → 125.2 "unchanged"
(1.12x) and 122.3 → 99.4 "decrease" (1.23x) **in the same record**, both with overlapping fiducial
limits;''',
     '''**1. `unchanged` now has a stated tolerance.** One audited record calls a 1.12x move "unchanged"
and a 1.23x move "decrease" **in the same record**, both with overlapping fiducial limits;'''),

    # --- stated error bars override the ratio ----------------------------------------------------
    ('''  separation — and **the bars go in the note**. doc_124288/e3/p1's INMAC row (6.6 → 6.4, footnote
  "standard deviations are ≤ 0.4") is the case the auditors called correct, and it is the contrast
  that makes the two unchanged-should-be-increase faults faults.''',
     '''  separation — and **the bars go in the note**. An audited row moving 6.6 → 6.4 under a footnote
  reading "standard deviations are ≤ 0.4" is the case the auditors called correct, and it is the
  contrast that makes the two unchanged-should-be-increase faults faults.'''),

    # --- a direction may not rest on a prose hedge ----------------------------------------------
    ('''the paper's own numbers show a change. doc_129493/e3/p4 and /p5 sit on 45 → 92 nM; doc_97455/e3/p0
on 6.1 → 8.6 uM; doc_72701/e2/p9 on 38.90 → 16.64 nM.''',
     '''the paper's own numbers show a change. Two of those records sit on 45 → 92 nM, one on 6.1 → 8.6 uM,
one on 38.90 → 16.64 nM.'''),

    # --- not_determined for a table lost to the text layer ---------------------------------------
    ('endpoint. It is the honest value for doc_121876/e2/p0, whose Table 1 arrived as an image.',
     "endpoint. It is the honest value where a paper's Table 1 arrived as an image."),

    # --- both values censored at the same bound ---------------------------------------------------
    ('doc_76467/e1/p32 records `>20 → >20 uM` as `unchanged`. Neither compound reached the assay\'s range,',
     'One audited record stores `>20 → >20 uM` as `unchanged`. Neither compound reached the assay\'s range,'),

    # --- the two confirmed 1,000x unit cases. The second paper is out of cohort and stays named. ---
    ('both confirmed 1,000x cases (doc_98319, doc_73823) the note diagnoses the defect correctly and names',
     'both confirmed 1,000x cases (one of them 10.1016/j.ejmech.2013.03.012) the note diagnoses the defect correctly and names'),

    # --- mixed units written into the units field --------------------------------------------------
    ('''defect with the units only in prose (0.083 μM → 12 nM, `units` empty), and doc_76255 and doc_98458
write both units into the `units` field itself ("nM for an IC50, % for a displacement").''',
     '''defect with the units only in prose (0.083 μM → 12 nM, `units` empty), and two further records
write both units into the `units` field itself ("nM for an IC50, % for a displacement").'''),

    # --- the firsthand/reported worked example. p5..p23 are coordinates into our own audit. --------
    ('#### Worked example — a borrowed MOTIVATION is still a FIRSTHAND decision (doc_16893/e4)',
     '#### Worked example — a borrowed MOTIVATION is still a FIRSTHAND decision'),
    ('''`firsthand`**, across pairs p5, p6, p7, p8, p9, p11, p13, p17, p19 and p23, and it reproduced on a
second independent reading.''',
     '''`firsthand`**, across ten pairs, and it reproduced on a
second independent reading.'''),
    ('The authors of doc_16893 **made the zinc complexes themselves**.',
     'The authors **made the metal complexes themselves**.'),
    #: The rule-summary table repeats the citation; a reader who skips the worked example still
    #: lands on it there.
    ('| 9e | worked example: a borrowed MOTIVATION is still a FIRSTHAND decision (doc_16893/e4) |',
     '| 9e | worked example: a borrowed MOTIVATION is still a FIRSTHAND decision |'),
]

#: Field names, enum values, thresholds and rule ids. If the multiset of these is unchanged, no
#: requirement was added, removed or renumbered -- only the prose around them moved.
_TOKEN_PATTERNS = (
    r'`[a-z_][a-z0-9_]*`',
    r'\b\d+\.\d+x\b',
    r'\b\d+\.\d+ log units\b',
    r'\brule \d+[a-z-]*\b',
    r'\b9[a-z]-[a-z]+\b',
)


def rule_tokens(text):
    c = collections.Counter()
    for rx in _TOKEN_PATTERNS:
        c.update(m.lower() for m in re.findall(rx, text))
    return c


def decontaminate(src, strict=True):
    """Apply the table. Returns (text, n_applied, missing).

    `strict` refuses silently-skipped rules: an anchor that stops matching means the contract was
    reworded and a citation may have survived, which is the one outcome this must never allow.
    """
    out = src
    applied, missing = 0, []
    for old, new in RULES:
        if out.count(old) == 1:
            out = out.replace(old, new)
            applied += 1
        else:
            missing.append((out.count(old), old.splitlines()[0][:70]))
    if strict and missing:
        raise AssertionError(
            'decontamination anchors did not match (%d of %d): %s. The contract was reworded; '
            'update the table before building, because a stale anchor means a cohort paper may '
            'still be cited in the external edition.' % (len(missing), len(RULES), missing[:3]))

    before, after = rule_tokens(src), rule_tokens(out)
    if before != after:
        lost = {k: v for k, v in (before - after).items()}
        added = {k: v for k, v in (after - before).items()}
        raise AssertionError(
            'decontamination changed the RULES, not just the attributions. Lost: %s  Added: %s. '
            'This step may only remove citations and searchable specifics.' % (lost, added))
    return out, applied, missing
