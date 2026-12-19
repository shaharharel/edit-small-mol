#!/usr/bin/env python
"""Check one v9 submission against CONTRACT.md and name the line to fix.

The test that matters is rule 1: every populated reasoning level must state a goal, not a product. 625 v6-lineage
rationales rated by four independent chemists came back only 34.9% goal-only -- 65% named a
drawable product -- and neither v6's nor v8's contract ever forbade it, nor checked for it. This
file is where that stops being an honour system.

HOW RULE 1 IS CHECKED, AND WHAT THE CHECK CANNOT DO. A closed list of group names cannot work:
the rows that defeated the earlier SMARTS filter named products like "methyl glycinate",
"norleucine" and "propargyl ether", none of which a 28-group vocabulary contains, and no list will
ever contain them all. So this checks two things a list can catch:

  * INSTALL PHRASING -- "replace X with Y", "introduce a Y", "giving the Y" -- the grammar of
    naming a product, independent of which product. High precision, and it is what most offending
    rationales look like.
  * CHEMICAL-NOUN DENSITY -- a goal-only sentence rarely needs more than one chemical noun, and
    then usually for the site. Several is a signal, not a verdict.

Both are WARNINGS, not errors, except when install phrasing is unambiguous. A warning means a
human should look; it does not block the submission. Claiming otherwise would be dishonest about
what a regex knows, and an over-strict checker trains labellers to write around it, which is worse
than no check at all.
"""
from __future__ import annotations
import json
import re
import unicodedata
import sys

# F-R20 (v9.3.1). Packets print compound ranges with U+2212 MINUS SIGN (`7-11`, `16-23`, `(5m-5p)`)
# and both range tests accepted only `-`, en dash, or the letter `e`. Interior range members were
# therefore invisible while the range ENDPOINTS passed as bare tokens -- so the checker's own
# suggested remedy ("quote the range and declare assignment_by_order") was blocked by the same bug
# that raised the error, and an extractor following the message failed again with no way to tell
# the tool was wrong. Two independent extractors diagnosed it to these two lines on five papers;
# 9 of the validation run's 65 first-attempt errors are this defect. The whitelist was the defect,
# so the fix is an exhaustive class: every codepoint a PDF converter emits for a horizontal stroke.
DASHES = '-\u2010\u2011\u2012\u2013\u2014\u2015\u2043\u2212\u2796\ufe58\ufe63\uff0d'
#: Range separators: every dash, plus the letter `e` (D42.2 -- the en dash printing as `e`).
RANGE_SEP = '[%se]' % DASHES

CLASSES = {'author_stated_intent', 'author_interpretation', 'unclear'}
BASES = {'experimental_structure', 'model', 'sar_only', 'unclear'}
EVIDENCE = {'prose_names_pair', 'table_row', 'series_member'}
LINKS = {'explicit', 'paragraph_context', 'series_context', 'inferred', 'unsupported'}
DIRS = {'increase', 'decrease', 'unchanged'}
# v9.3.1, workstream B's direction vocabulary, mirrored here so Appendix A and the checker cannot
# drift. `observed_direction` alone gains `not_determined`; `desired_direction` keeps the three.
# NOTE: only the VOCABULARY is implemented here. The conditional obligations B's contract text
# states for `observed_direction_basis` and `direction_quote` still need a checker rule, and this
# file is workstream D's -- flagged to the lead rather than guessed at.
OBS_DIRS = DIRS | {'not_determined'}
OBS_DIR_BASIS = {'measured_values', 'author_qualitative'}
MET_BASIS = {'author_stated', 'annotator_judgement'}
SYNTH = {'synthesized', 'proposed', 'unclear'}
SOURCE_REMOVE = {'firsthand', 'reported', 'reviewer_interpretation'}
PAIR_BASIS = {'explicit', 'stated_series', 'systematic'}   # v9.3 rule 4e
PAIR_SOURCE = {'prose', 'table'}
# v9.3.1, table evidence. Rule 2 demands that `change_quote` name a compound, while the only
# compound-naming sentence is often a RESULTS sentence -- a genuine rule-9-versus-rule-2 conflict in
# 7 of 24 audited records, structural rather than careless. There is no scientific reason to force a
# table into a prose quotation: a properly referenced table transcription is legitimate evidence.
# But the distinction has to be ENFORCEABLE, not merely declared -- an auditor found CONSTRUCTED,
# non-verbatim `change_quote` in doc_76467 and doc_17443 and warned that "a paid extractor can
# fabricate here with no detection". So every pair says which kind of evidence its quote is, and the
# two kinds carry different, checkable obligations: `verbatim_prose` must be found in `paper_text`
# byte for byte, and `table_transcription` must carry enough to reconstruct the comparison
# independently (page + table, both row identifiers, the column and its units, the reported numbers).
QUOTE_KIND = {'verbatim_prose', 'table_transcription'}
# `stereo_class` had no value meaning "the PDF cannot settle this", so an auditor recorded
# `unverifiable` anyway rather than guess, warning that without it "the axis will silently absorb
# guesses at scale". Same absent-value defect as `observed_direction`, in a second enum. NOTE for
# the scorer: `score_all.py`'s STEREO_ANNOTATIONS needs `unverifiable` added in the same change, or
# the new value falls through its annotation set.
STEREO_CLASS = {'match', 'representation', 'not_applicable', 'racemate_vs_enantiomer',
                'contradicted', 'unverifiable'}
# Rule 9b's five axes were documented but never validated, so a typo in any of them reached
# training silently. They stay OPTIONAL -- only an unknown value is an error.
DECISION_TYPE = {'property_optimization', 'mechanistic_probe', 'exploratory_sar',
                 'synthetic_feasibility', 'other', 'unclear'}
RELATIONSHIP_TYPE = {'design_analogue', 'sar_comparison', 'synthetic_relationship',
                     'isolation_or_resolution', 'representation_variant', 'unclear'}
HYPOTHESIS_ROLE = {'design_motivation', 'prior_knowledge_applied', 'post_hoc_explanation',
                   'background_only', 'unclear'}
PARENT_BASIS = {'explicit_reference', 'stated_series_parent', 'sar_comparator',
                'structural_inference', 'unknown'}
DIRECTION_BASIS = {'explicit_design_progression', 'contextual_progression',
                   'undirected_comparison', 'unknown'}

# ENUMS is the checker's half of the contract's Appendix A. tests/test_v9_3_contract.py reads
# both and fails if they ever disagree: rule 9g once added `reviewer_interpretation` to the
# contract while the checker still rejected it, which would have bounced every review record.
ENUMS = {
    'intent_class': CLASSES,
    'basis': BASES,
    'pair_evidence': EVIDENCE,
    'intent_pair_link': LINKS,
    'pair_basis': PAIR_BASIS,
    'pair_source': PAIR_SOURCE,
    'source_remove': SOURCE_REMOVE,
    'synthesis_status': SYNTH,
    'observed_direction': OBS_DIRS,
    'observed_direction_basis': OBS_DIR_BASIS,
    'desired_direction': DIRS,
    'objective_met_basis': MET_BASIS,
    'decision_type': DECISION_TYPE,
    'relationship_type': RELATIONSHIP_TYPE,
    'hypothesis_role': HYPOTHESIS_ROLE,
    'parent_basis': PARENT_BASIS,
    'direction_basis': DIRECTION_BASIS,
    'change_quote_kind': QUOTE_KIND,
    'stereo_class': STEREO_CLASS,
}
# Which of those live on the episode and which on the pair. Everything here is optional:
# a missing axis is a finding, a misspelt one is a defect.
EPISODE_ENUMS = ('decision_type', 'relationship_type', 'hypothesis_role',
                 'parent_basis', 'direction_basis')
PAIR_ENUMS = ('decision_type', 'relationship_type', 'hypothesis_role',
              'parent_basis', 'direction_basis', 'pair_source', 'change_quote_kind',
              'stereo_class')

LEVELS = ('objective', 'hypothesis', 'strategy')
# NO CAP. An earlier draft capped pairs per episode at 3. Measured, per-pair evidence rate is FLAT
# across fan-out (93.2% at 1 pair, 96.6% at 4-8, 96.3% at 9-20), so a cap cannot tell a sprayed
# reason from a genuine one-to-many exploration -- and the latter is the evidence that defines
# P(x'|x,g). intent_pair_link (rule 3) is what separates them; the cap only destroyed data.

# The grammar of naming a product. Each needs something after it to be an install.
INSTALL = [
    re.compile(r'\breplac\w*\s+\S+.{0,60}?\bwith\s+(?:a|an|the)?\s*([a-z0-9][\w\-\,\(\)\[\]]{2,})', re.I),
    re.compile(r'\b(?:swap|exchange|substitut)\w*\s+.{0,60}?\b(?:for|with)\s+(?:a|an|the)?\s*([a-z0-9][\w\-]{2,})', re.I),
    re.compile(r'\b(?:introduc|instal|append|attach|incorporat)\w*\s+(?:a|an|the)\s+([a-z0-9][\w\-]{2,})', re.I),
    re.compile(r'\b(?:giving|affording|to give|to afford|yielding)\s+(?:a|an|the)?\s*([a-z0-9][\w\-]{2,})', re.I),
    re.compile(r'\bconvert\w*\s+.{0,40}?\b(?:to|into)\s+(?:a|an|the)?\s*([a-z0-9][\w\-]{2,})', re.I),
    # "...with a glycyl group": the earlier draft passed this, because CLASSY saw "group" and
    # waved it through. A named acyl/alkyl fragment plus the word "group" is still a named group.
    re.compile(r'\bwith\s+(?:a|an|the)\s+([a-z0-9][\w\-]{2,})\s+(?:group|moiety|substituent)', re.I),
    # acylate / alkylate / methylate ... : the verb carries the fragment, so none of the
    # replace/introduce patterns above fire at all.
    re.compile(r'\b(?:acylat|alkylat|methylat|arylat|benzylat|acetylat|sulfonylat)\w*\s+'
               r'.{0,60}?\bwith\s+(?:a|an|the)?\s*([a-z0-9][\w\-]{2,})', re.I),
]
# Property words that make an "install" phrase legitimate: a class, not a structure.
CLASSY = re.compile(
    r'\b(group|substituent|moiety|analog|analogue|isoster|bioisoster|ring|template|scaffold|'
    r'lipophilic|hydrophilic|polar|basic|non-?basic|acidic|bulk|small|larger|smaller|rigid|'
    r'flexible|electron|donor|acceptor|heteroatom|heterocycl)', re.I)
CHEM_NOUN = re.compile(
    r'\b(methyl|ethyl|propyl|butyl|phenyl|benzyl|pyridin\w*|pyrimidin\w*|piperidin\w*|'
    r'piperazin\w*|morpholin\w*|imidazol\w*|pyrazol\w*|thiazol\w*|oxazol\w*|triazol\w*|'
    r'tetrazol\w*|furan\w*|thiophen\w*|indol\w*|quinolin\w*|quinoxalin\w*|azetidin\w*|'
    r'pyrrolidin\w*|cyclopropyl|cyclobutyl|cyclopentyl|cyclohexyl|carbamate|carboxamide|'
    r'sulfonamide|hydroxamic|nitrile|amide|ester|ether|ketone|aldehyde|alcohol|amine|'
    r'fluoro|chloro|bromo|iodo|methoxy|ethoxy|trifluoromethyl|nitro|cyano|glycinate|'
    r'glycyl|alanin\w*|leucin\w*|norleucin\w*|histidin\w*|phenylalanin\w*|propargyl|allyl|'
    r'acetyl|acryl\w*|urea|guanidin\w*)\b', re.I)


# D44. ASCII transliterations of micro/beta/degree/angstrom inside `quote` fields were 8 of
# one extractor's 11 errors and cost a round-trip on 3 of 5 papers. Rule 5 now forbids repairing
# a quote; this names the likely cause when a quote cannot be found.
TRANSLIT = re.compile(r'(\b(?:micro|microm|beta|alpha|gamma|degrees?|angstroms?|deg\s?c)\b'
                      r'|\+/-|\(\+\)|<=|>=)', re.I)
# E40 shape (b): a verbatim fact with a purpose clause bolted on. The clause is detectable
# because it appears in `text` and not in the `quote` it claims to rest on.
PURPOSE = re.compile(r'\b(so that|so as to|in order to|thereby|to ensure|to allow|allowing|'
                     r'which allows|with the aim|to isolate|to probe whether)\b', re.I)
# E40 shape (a): a measured RESULT re-presented as a design requirement.
REQUIREMENT = re.compile(r'\b(had to be|has to be|must be|must retain|needed to be|need for|'
                         r'was required|is required|requirement|should be (?:held|kept|retained))\b',
                         re.I)
RESULTISH = re.compile(r'\b(indicat\w+|suggest\w+|was found|were found|showed|shows|demonstrat\w+|'
                       r'proved|retained|maintained|resulted|fold|confirm\w+)\b', re.I)


def check_rationale(s):
    """Return (errors, warnings) for rule 1."""
    errs, warns = [], []
    for rx in INSTALL:
        m = rx.search(s or '')
        if not m:
            continue
        obj = m.group(1)
        tail = s[m.start():m.start() + 140]
        if CLASSY.search(tail) and not CHEM_NOUN.search(obj):
            continue          # "replace with a less lipophilic group" -- a class, allowed
        # Fused compound names ("2-methylquinoxaline") carry the fragment with no trailing word
        # boundary, so \b(methyl)\b misses them. Match the object without the trailing boundary.
        obj_named = CHEM_NOUN.search(obj) or re.search(
            CHEM_NOUN.pattern.replace(r')\b', ')'), obj, re.I)
        if obj_named:
            errs.append('rule 1: names an installed group (%r in %r). '
                        'Move it to change_quote.' % (obj, m.group(0)[:70]))
        else:
            warns.append('rule 1?: install phrasing %r -- check a chemist could not draw the '
                         'product from this sentence.' % m.group(0)[:70])
    n = len(set(x.lower() for x in CHEM_NOUN.findall(s or '')))
    if n >= 3:
        warns.append('rule 1?: %d distinct chemical nouns; goal-only sentences rarely need more '
                     'than one (usually the site).' % n)
    return errs, warns


def _stems_of(x):
    """Label spellings a paper may actually print for compound_labels entry `x`.

    The label set carries disambiguators the prose omits: '80(S)', '144(isomers A+B)',
    '51; CIP-36', 'Ref 34, Cpd 1', '3R,4S-102b' (printed 'R,S-102b'). Matching only the
    full label silently downgrades genuinely prose-named pairs to series_member.
    """
    x = str(x or '').strip()
    out = {x}
    # Scanned-era OCR confuses l/1 and O/0: '10x' prints as 'lOx', '10d' as 'lOd'. A verbatim quote
    # then cannot contain the label as compound_labels spells it, so genuinely prose-named pairs
    # fail the rule-2 naming test for a scanning artifact. Add the OCR spellings as accepted stems.
    ocr = x.replace('1', 'l').replace('0', 'O')
    if ocr != x:
        out.add(ocr)
    out.add(re.sub(r'\s*[({\[].*$', '', x).strip())        # drop '(S)', '(isomers A+B)'
    out.add(re.sub(r'^\s*[({\[][^)\]}]*[)\]}][-\s]*', '', x).strip())  # drop leading '(R)-'
    out.add(re.split(r'[;]', x)[0].strip())                 # drop '; CIP-36'
    out.add(re.split(r',', x)[-1].strip())                  # '112, 4-Cl' -> '4-Cl'
    # F-R45 (v9.3.1), half one: the comma field was taken from the END only, so a label that puts
    # the NUMBER FIRST and the annotation after -- '5, Enantiomeric mixtures', '1, Enantiomeric
    # mixtures' -- yielded no bare number at all, and x00's fully determined, explicitly prose-named
    # pair 5 -> 6 in doc_122084 had to be dropped. Take the leading field too.
    out.add(re.split(r',', x)[0].strip())                   # '5, Enantiomeric mixtures' -> '5'
    head = re.split(r'[;(]', x)[0]
    # F-R45, half two, and the only verified defect that can ADMIT AN UNSUPPORTED PAIR. These two
    # searches took the label's trailing digits with no regard for what precedes them, so on
    # NEIGHBOURING ROWS of one table 'Ornithine alpha-CH3' passed through the derived stem '3' and
    # 'Putrescine alpha-CHF2' through '2' -- stems that match almost any text in any paper -- while
    # 'Putrescine alpha-CH2F' and 'Phe-Leu-Phe-NHOH' were rejected outright. Same packet, same label
    # shape, opposite verdicts, and the only difference was whether the label ends in a digit. The
    # digits of a FORMULA are not a compound number: require the number to be a standalone token in
    # the label (not preceded by a letter), which keeps 'Ref 34, Cpd 1' -> '1' and '3R,4S-102b' ->
    # '102b' while yielding nothing at all from 'CH3' or 'CHF2'.
    m = re.search(r'(?<![A-Za-z])(\d+[a-z]?)\s*$', head)
    if m:
        out.add(m.group(1))                                 # 'Ref 34, Cpd 1' -> '1'
    m = re.search(r'(?<![A-Za-z0-9])([A-Za-z]?\d+[a-z]?)$', head.replace(' ', ''))
    if m:
        out.add(m.group(1))                                 # '3R,4S-102b' -> '102b'
    # A derived single LETTER is never evidence that a paper named a compound; a derived single
    # DIGIT now only arises from a standalone compound number, which is exactly what rule 2 wants.
    # And a derived stem that is a DESCRIPTIVE PHRASE carries no compound identity either:
    # '5, Enantiomeric mixtures' must not be matched by any paper that happens to say
    # "enantiomeric mixtures". A stem with a space and no digit is prose, not a label.
    return {y for y in out
            if y and (y == x or ((len(y) > 1 or y.isdigit())
                                 and not (re.search(r'\s', y) and not re.search(r'\d', y))))}

def _label_is_unreachable(lab):
    """Is `lab` a label no sentence in any paper can contain in full? (F-R45, v9.3.1)

    Two of one extractor's six packets carry labels that FUSE a table's row stub with its column
    header or its section heading: doc_7829's `Putrescine alpha-CH2F` fuses the "Putrescine
    Analogues" heading with the `a-CH2F` row stub, and doc_64899's `Phe-Leu-Phe-NHOH` has its
    sequence in Table 2's body and its C-terminus only in that table's column header. No string in
    those papers is the label, so `prose_names_pair` is STRUCTURALLY UNREACHABLE for every pair on
    them -- 7 of 8 pairs errored on doc_64899 -- and no better `table_ref` can fix it either. A
    label from which no stem shorter than itself can be derived, and which reads as a descriptive
    multi-part name rather than a compound number, is one of these.
    """
    lab = str(lab or '').strip()
    if not lab or _stems_of(lab) != {lab}:
        return False                      # a usable stem exists; the ordinary tests apply
    return bool(re.search(r'[A-Za-z]{3}', lab) and re.search(r'[\s\-]', lab))


def _label_parts_present(lab, hay_norm, norm):
    """Does every part of a fused label appear in `hay_norm`? (`norm` is main()'s `_norm`.)

    This is deliberately WEAKER than naming the compound and is only ever used to turn an ERROR
    into a WARNING, never to admit a pair silently: the pair still has to carry its table_ref and
    the warning still tells a human to check the rendered table.
    """
    parts = [x for x in re.split(r'[\s\-,;]+', str(lab or '')) if len(x) > 1]
    return bool(parts) and all(norm(x) in hay_norm for x in parts)


def _quote_names_label(cq, lab):
    """Does change_quote name compound `lab`, allowing how journals actually print series?

    Papers compress series: '12b,c', '110a-c', '58a-d'. The member '12c' may never appear as a
    standalone token, so a literal match pushes genuinely prose-named pairs to `series_member`.
    """
    for y in _stems_of(lab):
        # F-R49 (v9.3.1): every NUMERIC path below passes re.I; this one did not, so for a NAMED
        # label the rule-2 test demanded the paper's own capitalisation. doc_122555 prints
        # 'targefrin-dimer' 37 times against 'Targefrin-dimer' 8 and 'targefrin-PTX' 8 against
        # 'Targefrin-PTX' 2, so the sentence that actually describes each conjugation FAILED and
        # only a heading or a sentence-initial occurrence passed -- all four of that paper's
        # first-attempt errors, and the predicted response is to demote a genuinely prose-named
        # pair to series_member or to pad the quote with spans that are not about the change.
        if re.search(r'(?<!\w)[A-Za-z]{0,6}[- ]?%s(?![0-9])(?![a-z]{2})' % re.escape(y), cq,
                     re.I):
            return True
    m = re.match(r'^\s*(\d+)\s*([a-z])\s*$', str(lab or ''), re.I)
    if not m:
        return False
    num, suf = m.group(1), m.group(2).lower()
    # '12b,c' / '12 b, c' -> the listed suffixes
    for mm in re.finditer(r'(?<!\w)%s\s*([a-z](?:\s*,\s*[a-z])+)' % re.escape(num), cq, re.I):
        if suf in [x.strip().lower() for x in mm.group(1).split(',')]:
            return True
    # '110a-c' -> the inclusive range. D42.2: when the en dash printed as the letter 'e',
    # '4a-e' arrives as '4aee' and matched NO label at all, which forced a prose-named series
    # onto pair_source='table' in doc_73823. Accept 'e' as a range separator too.
    # The number is often REPEATED on the far end: '(5m-5p)', '12a-12d'. Without the optional
    # repeat, x03's doc_113700 range '(5m\u22125p)' matched no member at all even after the dash
    # class was fixed, because the pattern demanded a bare letter after the separator.
    pat = (r'(?<!\w)%s\s*([a-z])\s*%s\s*(?:%s\s*)?([a-z])(?![\w])'
           % (re.escape(num), RANGE_SEP, re.escape(num)))
    for mm in re.finditer(pat, cq, re.I):
        lo, hi = mm.group(1).lower(), mm.group(2).lower()
        if lo <= suf <= hi:
            return True
    return False


def _quote_spans_label_range(cq, lab):
    """Does `cq` name a NUMERIC range that contains label `lab`? (rule 2 / D46)

    'ester intermediates 13-19 afforded the target acids 4-10' is often the only sentence that
    describes a change, and four real pairs were rejected because '15' is not a standalone
    token in it. A range that provably contains the label is prose naming; which member maps to
    which is a separate question, and rule 8c makes the extractor count and declare it.
    """
    m = re.match(r'^\s*(\d{1,4})\s*[a-z]?\s*$', str(lab or ''), re.I)
    if not m:
        return False
    n = int(m.group(1))
    # The tail guards keep decimals out: in 'IC50 = 4.6e9.7' the '6e9' is half of a damaged
    # RANGE OF VALUES (rule 9c-ter), not a range of compound labels.
    pat = r'(?<![\w.])(\d{1,4})\s*%s\s*(\d{1,4})(?![\w]|\.\d)' % RANGE_SEP
    for mm in re.finditer(pat, cq):
        lo, hi = int(mm.group(1)), int(mm.group(2))
        if lo < hi <= lo + 80 and lo <= n <= hi:
            return True
    return False

def main():
    if len(sys.argv) < 2:
        print('usage: check_my_submission.py <submission.json> [task.json]')
        return 2
    d = json.load(open(sys.argv[1]))
    task = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    # The packet-level block at the bottom read task['paper_text'] unconditionally and crashed
    # with an AttributeError when the checker was run without a task file -- which is exactly
    # how an extractor checks a draft before the packet is to hand.
    task = task if isinstance(task, dict) else {}
    # F1 (preflight 3, BLOCKING): packet_repair.py mines compounds that sit BELOW ChEMBL's label
    # floor -- the prose-named design PARENTS that 15% of packets lack entirely (E55) -- and writes
    # them to `compound_labels_mined`. Reading only `compound_labels` made the checker hard-ERROR on
    # the very labels the repair had just rescued ("before='1' is not in compound_labels"), so an
    # extractor could not use the repaired packet at all. Mined labels are accepted as valid, and
    # flagged in a warning so their weaker provenance (paper text, not ChEMBL) stays visible.
    _chembl_labels = set(task.get('compound_labels') or []) if task else None
    _mined_labels = set(task.get('compound_labels_mined') or []) if task else set()
    labels = (_chembl_labels | _mined_labels) if _chembl_labels is not None else None
    amb = set(task.get('ambiguous_labels') or []) if task else set()
    text = (task.get('paper_text') or '') if task else None
    tbl_rows = (task.get('tables') or []) if task else []
    def _norm(s):
        # PDF reconstruction breaks words across lines ('D-glu- curonic', 'com- pounds') and keeps
        # ligatures ('beneficial' as U+FB01). Rejoining only hyphen-at-linebreak was a REGRESSION:
        # 'drug-\nresistant' became 'drugresistant' while a correctly typed 'drug-resistant' did
        # not, so a verbatim quote failed. Remove every intra-word hyphen on BOTH sides instead,
        # and fold ligatures, so the two spellings land on the same string.
        s = unicodedata.normalize('NFKC', s)
        s = s.replace('\u00ad', '')   # soft hyphen: invisible, breaks correct quotes
        # Dashes, curly quotes and stray control bytes all appear inside paper_text and all break
        # a faithfully typed quote. Fold them to their ASCII equivalents on BOTH sides (D17).
        # F-R21 (v9.3.1). NFKC does not fold the TILDE OPERATOR (U+223C), the PRIME (U+2032) or
        # the MODIFIER tilde, so a quote typed with the ASCII `~` or `'` could not be found in a
        # packet that prints the typographic form -- 27 false rule-5 errors on one paper, every one
        # of them on a correctly read quote. These are pure glyph identity with no semantic content,
        # so folding them is safe in a way transliteration is not. DELIBERATELY NOT FOLDED: Greek
        # letters, the micro sign, the degree sign and the angstrom sign. Rule 5 forbids
        # transliterating those inside a quote precisely because a silently corrected quote is
        # indistinguishable from an invented one, and `_translit_hint` names them instead.
        for a, b in ([(ch, '-') for ch in DASHES[1:]] +
                     [('\u2018', "'"), ('\u2019', "'"), ('\u201c', '"'), ('\u201d', '"'),
                      ('\u2032', "'"), ('\u02bc', "'"), ('\u2033', '"'), ('\u2035', "'"),
                      ('\u223c', '~'), ('\u02dc', '~'), ('\uff5e', '~'), ('\u301c', '~')]):
            s = s.replace(a, b)
        s = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', s)
        # D42.1a. Removing only a hyphen BETWEEN two word characters leaves three spellings of
        # the same words that do not meet: the substitution is non-overlapping, so
        # 'N-methyl-piperidine' lost only its first hyphen; a span that ENDS on a hyphen ('the
        # N-1-') kept it while the text around it lost it; and 'hydrogen-bonding' became
        # 'hydrogenbonding' while a correctly typed 'hydrogen bonding' kept its space. Delete
        # every hyphen instead, on both sides. Hyphenation is the artifact, so folding it away
        # symmetrically is the only spelling-independent comparison.
        s = s.replace('-', '')
        # A line break after '/' or '(' is the same artifact: 'PK/\nmetabolism'. Collapse the
        # whitespace that follows these joiners so either spelling normalises the same way.
        s = re.sub(r'([/(\[])\s+', r'\1', s)
        s = re.sub(r'\s+([)\]/])', r'\1', s)
        # D42.1b: and compare with whitespace removed entirely, so hyphen-vs-space, line
        # breaks, page-footer wrapping and double spaces all normalise to the same string.
        # Containment of a verbatim span does not depend on word boundaries, so this admits
        # nothing a reader would call a different quote.
        return re.sub(r'\s+', '', s).lower()

    def _translit_hint(span):
        """D44: name the commonest cause of a quote-not-found before the extractor hunts."""
        return (' Rule 5: quote the packet\'s own characters -- do not transliterate micro, '
                'beta, degree, angstrom or +/- , and do not repair a corrupted quote. Record '
                'the true reading in the note instead.') if TRANSLIT.search(span) else ''

    norm_text = _norm(text) if text else None

    E, W = [], []
    eps = d.get('episodes')
    if not isinstance(eps, list):
        print('FAIL: top level needs "paper" and "episodes" (a list).')
        return 1

    for i, e in enumerate(eps):
        at = 'episode %d' % i
        if not (e.get('episode_id') or '').strip():
            E.append('%s: episode_id is required (rule 11), as <paper>__ep<n>.' % at)
        # Rule 1 applies to EVERY populated level, not to one rationale field. A null level is a
        # finding; an invented one is the failure this schema exists to detect, so nulls pass here
        # and only populated levels are checked.
        n_levels = 0
        for lv in LEVELS:
            lvd = e.get(lv) or {}
            # This read `isinstance(d, dict)` -- the whole submission, always true -- so the
            # guard never fired and a level given as a bare string crashed the next line.
            if not isinstance(lvd, dict):
                E.append('%s: %s must be an object with text and quote (or null).' % (at, lv))
                continue
            txt = (lvd.get('text') or '').strip()
            if not txt:
                continue
            n_levels += 1
            errs, warns = check_rationale(txt)
            E += ['%s %s: %s' % (at, lv, x) for x in errs]
            W += ['%s %s: %s' % (at, lv, x) for x in warns]
            q = (lvd.get('quote') or '').strip()
            if not q:
                E.append('%s: %s has text but no quote (rule 5).' % (at, lv))
            elif norm_text:
                for span in [x.strip() for x in q.split('...') if x.strip()]:
                    if _norm(span) not in norm_text:
                        E.append('%s: %s quote not found in the paper: %r (rule 5).%s'
                                 % (at, lv, span[:60], _translit_hint(span)))
            if lv != 'objective' and lvd.get('distinct_from_above') is None:
                W.append('%s: %s is populated without distinct_from_above -- say whether it '
                         'carries information the level above does not (rule 1).' % (at, lv))
        # F-R67 (v9.3.1). This test did not look at whether the episode carries PAIRS, so a
        # reason-free episode WITH well-evidenced pairs had to write its explanation into
        # `no_change_reason` -- a field whose name, and every other use of it in this file
        # (see the rule-12 test below), mean "this episode produced no pairs". Rule 10b lists
        # "a molecular comparison with no stated design intention" as a record worth having and
        # the contract says a reason-free comparison is PERMITTED, not required to be explained
        # away; the checker made it a hard failure unless the extractor repurposed a field that
        # means something else. One extractor hit it on all six of its packets and another as a
        # hard error on doc_7829 -- the campaign's showcase reason-free paper, on which two
        # independent readers produced identical pairs and independently concluded the authors
        # genuinely never give a reason. NO CAUSAL CLAIM is made here about the v9.2 -> v9.3
        # fall in reason-free episodes (56 -> 20): 53 of the 56 v9.2 episodes carry pairs and ALL
        # 56 v9.2 and all 20 v9.3 carry a `no_change_reason`, so extractors were already
        # repurposing the field before this rule could have deterred anyone.
        _pcs_early = e.get('pair_changes')
        if n_levels == 0 and not (e.get('no_change_reason') or '').strip():
            if _pcs_early:
                W.append('%s: no reasoning level is populated, and this episode DOES carry pairs. '
                         'That is a legitimate record under rule 10b ("a molecular comparison with '
                         'no stated design intention") and is not an error. Say in the episode '
                         'note that the paper states no objective, hypothesis or strategy for this '
                         'change, so a reader can tell a genuine absence from an omission '
                         '(rule 10b / 12).' % at)
            else:
                E.append('%s: no reasoning level is populated; if the paper states none, say so in '
                         'no_change_reason (rule 12).' % at)
        for ci, c in enumerate(e.get('constraints') or []):
            if not isinstance(c, dict):
                continue
            ctxt, cq_ = (c.get('text') or '').strip(), (c.get('quote') or '').strip()
            if ctxt and not cq_:
                E.append('%s: a constraint has text but no quote (rule 5).' % at)
                continue
            if not (ctxt and cq_):
                continue
            cw = '%s constraint %d' % (at, ci)
            # E40 measured 8 of 12 faithfulness defects in `constraints`, in exactly two shapes.
            # Rule 1c names both; these catch them where a regex honestly can (rule 1c).
            if PURPOSE.search(ctxt) and not PURPOSE.search(cq_):
                W.append('%s: the text carries a purpose clause ("so that ...", "to probe ...") '
                         'that its quote does not. If the authors did not state the purpose, '
                         'record only the fact they did state (rule 1c, shape b).' % cw)
            if REQUIREMENT.search(ctxt) and RESULTISH.search(cq_) \
                    and not REQUIREMENT.search(cq_):
                W.append('%s: the text states a requirement ("had to be held") but its quote '
                         'reports a RESULT. A measured outcome re-presented as a design '
                         'requirement is the commonest defect in this field (rule 1c, shape a).'
                         % cw)
            if norm_text:
                for span in [x.strip() for x in cq_.split('...') if x.strip()]:
                    if _norm(span) not in norm_text:
                        E.append('%s: constraint quote not found in the paper: %r (rule 5).%s'
                                 % (cw, span[:60], _translit_hint(span)))
        if e.get('intent_class') not in CLASSES:
            E.append('%s: intent_class must be one of %s.' % (at, sorted(CLASSES)))
        if e.get('basis') not in BASES:
            E.append('%s: basis must be one of %s.' % (at, sorted(BASES)))
        pcs = e.get('pair_changes')
        if pcs is None:
            E.append('%s: pair_changes missing; use [] plus no_change_reason (rule 12).' % at)
            continue
        if not pcs and not (e.get('no_change_reason') or '').strip():
            E.append('%s: empty pair_changes needs no_change_reason (rule 12).' % at)
        sr = e.get('source_remove')
        if sr not in SOURCE_REMOVE:
            E.append('%s: source_remove must be one of %s -- whose decision this is (rule 9e).'
                     % (at, sorted(SOURCE_REMOVE)))
        ep_amb = e.get('ambiguous')
        if ep_amb not in (True, False, None):
            E.append('%s: ambiguous must be true or false (rule 4d).' % at)
        if ep_amb is True and not str(e.get('alternative') or '').strip():
            E.append('%s: ambiguous=true needs `alternative`: one sentence naming the other '
                     'reading (rule 4d).' % at)
        for f in EPISODE_ENUMS:
            v = e.get(f)
            if v is not None and v not in ENUMS[f]:
                E.append('%s: %s=%r is not one of %s (rule 9b).' % (at, f, v, sorted(ENUMS[f])))
        ss = e.get('synthesis_status')
        if ss is not None and ss not in SYNTH:
            E.append('%s: synthesis_status must be one of %s (rule 9d).' % (at, sorted(SYNTH)))
        if ss == 'proposed' and pcs:
            E.append('%s: synthesis_status=proposed but pair_changes is non-empty; a design that '
                     'was never made has no product (rule 9d).' % at)

        for j, p in enumerate(pcs):
            w = '%s pair %d' % (at, j)
            b_lab, a_lab = str(p.get('before') or ''), str(p.get('after') or '')
            for side in ('before', 'after'):
                lab = str(p.get(side) or '')
                # D47. doc_46752 assays 10+11, 13+14, 16+17, 21+22, 31+32 and 34+35 as
                # inseparable regioisomer mixtures. A mixture is not a molecule, so it cannot be
                # either side of a pair (rule 6) -- and the loss is chemistry, not a defect. The
                # error fires even when the label set supplies the mixture as one entry, because
                # the database holding one record for two compounds does not make them one.
                if re.match(r'^\s*\d+\s*[a-z]?\s*\+\s*\d+\s*[a-z]?\s*$', lab):
                    E.append('%s: %s=%r is an inseparable mixture of two compounds, not a '
                             'molecule; it cannot be either side of a pair (rule 6). Do not '
                             'split it or choose a member -- say what was lost in '
                             'no_change_reason.' % (w, side, lab))
                    continue
                if re.search(r'\b(mixtur\w*|isomers|inseparable|epimers)\b', lab, re.I):
                    W.append('%s: %s=%r reads as a mixture of isomers. If the assayed sample was '
                             'a mixture it is not a molecule and the pair is not usable '
                             '(rule 6); if the label is merely annotated, say so in the note.'
                             % (w, side, lab))
                if not lab:
                    E.append('%s: %s is empty (rule 6).' % (w, side))
                elif _mined_labels and lab in _mined_labels and lab not in (_chembl_labels or set()):
                    W.append('%s: %s=%r comes from compound_labels_mined (recovered from the paper '
                             'text below ChEMBL\'s label floor), not from ChEMBL. Accepted; its '
                             'structure may be unresolvable downstream (rule 6).' % (w, side, lab))
                elif labels is not None and lab in labels:
                    pass  # the task itself supplies labels like '112, 4-Cl' and '193; Table S1
                          # R98C3-8'. Rejecting those as a range or plural makes the contract
                          # contradict the task and costs real, fully specified pairs.
                elif re.search(r'[-,]|\band\b', lab):
                    E.append('%s: %s=%r looks like a range or plural (rule 6).' % (w, side, lab))
                elif labels is not None and lab not in labels:
                    # compound_labels sometimes COMBINES compounds ('4, 5', '36, 117', '46; 47'),
                    # so 5, 36 and 47 have no bare entry and a real pair cannot be recorded.
                    # Accept a bare label that is a stem of some supplied label.
                    if any(lab in _stems_of(L) for L in labels):
                        W.append('%s: %s=%r is not a compound_labels entry but is a member of a '
                                 'combined one; accepted (rule 6).' % (w, side, lab))
                    else:
                        E.append('%s: %s=%r is not in compound_labels (rule 6).' % (w, side, lab))
                if lab in amb and not (p.get('figure_scope') or '').strip():
                    E.append('%s: %s=%r is ambiguous; add figure_scope (rule 7).' % (w, side, lab))
            for f in PAIR_ENUMS:
                v = p.get(f)
                if v is not None and v not in ENUMS[f]:
                    E.append('%s: %s=%r is not one of %s (rule 9b).'
                             % (w, f, v, sorted(ENUMS[f])))
            # The contract said "`hypothesis_role` needs its own quote" and NAMED NO FIELD:
            # `hypothesis_role_quote` appeared 0 times in CONTRACT.md while the exporter has had
            # the column all along. An auditor found it empty in 24 of 24 records while
            # `hypothesis_role` was non-`unclear` in 16 of 24, and TWO extractors independently
            # reported inventing the field name to satisfy the rule. A requirement that names no
            # field cannot be met, which is why this is the only requirement in the contract with
            # a 0% satisfaction rate. The contract now names it; this says when it is owed.
            if p.get('hypothesis_role') not in (None, 'unclear') and \
                    not str(p.get('hypothesis_role_quote')
                            or e.get('hypothesis_role_quote') or '').strip():
                W.append('%s: hypothesis_role=%r without hypothesis_role_quote. Give the words '
                         'that put the hypothesis in that role -- on the pair, or once on the '
                         'episode (rule 9b).' % (w, p.get('hypothesis_role')))
            # Rule 4d applies to a PAIR as well as an episode, and only the episode was checked.
            p_amb = p.get('ambiguous')
            if p_amb not in (True, False, None):
                E.append('%s: ambiguous must be true or false (rule 4d).' % w)
            if p_amb is True and not str(p.get('alternative') or '').strip():
                E.append('%s: ambiguous=true needs `alternative`: one sentence naming the other '
                         'reading (rule 4d).' % w)
            # ---- rule 8c (D45): a 'respectively' list maps two ordered sets onto each other
            # with nothing but order, and an UNBALANCED list looks identical to a balanced one
            # until you count. doc_14594 named nine compounds against ten; doc_97607 four amino
            # acids against three residues. Counting is the whole check.
            if p.get('assignment_by_order') is True:
                oc = p.get('order_counts')
                ok = (isinstance(oc, (list, tuple)) and len(oc) == 2
                      and all(isinstance(x, int) and not isinstance(x, bool) for x in oc))
                if not ok:
                    E.append('%s: assignment_by_order=true needs order_counts as two integers '
                             '[n_left, n_right] -- the count of each side of the list you mapped '
                             '(rule 8c).' % w)
                elif oc[0] != oc[1]:
                    if p_amb is not True:
                        E.append('%s: order_counts %r do not balance, so the mapping is not '
                                 'determined by order. Set ambiguous=true with `alternative`, or '
                                 'do not record the pair (rule 8c).' % (w, list(oc)))
                    else:
                        W.append('%s: order_counts %r do not balance; flagged ambiguous, which is '
                                 'the right answer. Say in the note which member you dropped and '
                                 'why (rule 8c).' % (w, list(oc)))
                # v9.3.1: promoted from a warning. FOUR INDEPENDENT AUDITORS found rule 8c
                # unauditable, because the balance check and the corroboration had nowhere to be
                # stored, and the rule was VINDICATED seven times in the same audit -- including
                # two papers whose own printed order was WRONG and whose extractor was right
                # (doc_129713, doc_13344). A check nobody can audit is not a check. The contract
                # already says that "there was nothing to check it against" is a finding and not a
                # failure, so a non-empty answer is always available and this costs no correct
                # record anything.
                if not str(p.get('order_corroboration') or '').strip():
                    E.append('%s: assignment_by_order=true needs order_corroboration -- name where '
                             'you checked the mapping (Experimental-section IUPAC names, a ring '
                             'name in the prose, a surviving substituent column, a scheme '
                             'caption), or say in so many words that there was nothing to check it '
                             'against. The latter is a finding, not a failure (rule 8c).' % w)
                # A DECLARED REVERSAL is a correct record, not a defect: in doc_76255/e3/p7 the
                # extractor rejected the paper's printed order and said so, and an auditor's
                # verdict was "if a checker flags it, the checker is wrong". It is recordable, so
                # it must also be auditable -- a reversal with no stated grounds is the thing to
                # catch, not the reversal itself.
                if p.get('order_reversed') is True and \
                        not str(p.get('order_corroboration') or '').strip():
                    E.append('%s: order_reversed=true needs order_corroboration naming the '
                             'evidence that the paper\'s printed order is wrong (drawn R groups, '
                             'Experimental-section names, a substituent column). Rejecting a '
                             'printed order is legitimate and has been right before; rejecting it '
                             'without stated grounds is not (rule 8c).' % w)
                if p.get('order_reversed') not in (True, False, None):
                    E.append('%s: order_reversed must be true or false (rule 8c).' % w)
            elif re.search(r'\brespectively\b', (p.get('change_quote') or ''), re.I):
                W.append('%s: change_quote is a "respectively" list but assignment_by_order is '
                         'not true. If you mapped two ordered sets onto each other, say so and '
                         'count both sides (rule 8c).' % w)
            pb = p.get('pair_basis')
            if pb not in PAIR_BASIS:
                E.append('%s: pair_basis must be one of %s -- what the AUTHORS established, not '
                         'what the structures permit (rule 4e).' % (w, sorted(PAIR_BASIS)))
            if pb == 'systematic' and not ((p.get('table_ref') or '').strip()
                                           or (p.get('naming_convention') or '').strip()):
                E.append('%s: pair_basis=systematic needs table_ref or naming_convention naming the '
                         'evidence that establishes the parent-derivative mapping (rule 4e). A '
                         'shared scaffold with no identified parent is NOT a mapping.' % w)
            cq = (p.get('change_quote') or '').strip()
            # ---- rule 4b (v9.3.1): say which KIND of evidence the quote is, and carry the
            # obligations of that kind. A table-derived record must let a reader reconstruct the
            # comparison without the extractor: page and table, both row identifiers, the column
            # and its units, and the numbers as reported.
            qk = (p.get('change_quote_kind') or '').strip() or None
            _from_table = (p.get('pair_source') == 'table' or p.get('pair_evidence') == 'table_row'
                           or qk == 'table_transcription')
            if _from_table and qk is None:
                E.append('%s: this pair is table-derived, so change_quote_kind is required: '
                         '"verbatim_prose" if change_quote is a sentence copied out of paper_text, '
                         '"table_transcription" if it is a structured reading of a table row. The '
                         'two are both legitimate and are checked differently; a transcription '
                         'presented as a quotation is indistinguishable from an invented one '
                         '(rule 4b).' % w)
            if qk == 'table_transcription' and p.get('pair_source') == 'prose':
                E.append('%s: change_quote_kind=table_transcription contradicts '
                         'pair_source=prose. A transcription is read off a table, so set '
                         'pair_source=table (rule 4b).' % w)
            if qk == 'table_transcription':
                tr = (p.get('table_ref') or '').strip()
                if not re.search(r'tables?\s*S?\s*[0-9ivx]', tr, re.I):
                    E.append('%s: change_quote_kind=table_transcription needs table_ref to name '
                             'the TABLE ("Table 3"), so the comparison can be found (rule 4b).' % w)
                if not re.search(r'\b(?:pp?\.?|pages?)\s*S?\s*[0-9]', tr, re.I):
                    E.append('%s: change_quote_kind=table_transcription needs the publication PAGE '
                             'in table_ref ("p. 4512, Table 3", or "p. S7" for supporting '
                             'information) -- a table number alone does not locate a table in a '
                             'journal (rule 4b).' % w)
                for side, key in (('before', 'row_before'), ('after', 'row_after')):
                    if not str(p.get(key) or '').strip():
                        E.append('%s: change_quote_kind=table_transcription needs %s: the row '
                                 'identifier of the %s compound AS THE TABLE PRINTS IT (an entry '
                                 'number, a row stub, an R-group code). The compound label is not '
                                 'a row identifier (rule 4b).' % (w, key, side))
                outs = [o for o in (p.get('outcomes') or []) if isinstance(o, dict)]
                has_col = bool(str(p.get('column') or '').strip()) or (
                    bool(outs) and all(str(o.get('column') or '').strip() for o in outs))
                if not has_col:
                    E.append('%s: change_quote_kind=table_transcription needs the COLUMN you read, '
                             'on the pair or on every outcome (rule 4b).' % w)
                has_units = bool(str(p.get('units') or '').strip()) or (
                    bool(outs) and all(str(o.get('units') or '').strip() for o in outs))
                if not has_units:
                    W.append('%s: change_quote_kind=table_transcription without the column\'s '
                             'UNITS. Give them even when the column header has lost them, or say '
                             'in the note that the header carries none (rule 4b / 9c-bis).' % w)
                has_vals = any(
                    str(p.get(k) or '').strip() for k in ('reported_before', 'reported_after')) or \
                    any(o.get('value_before') is not None or o.get('value_after') is not None
                        or str(o.get('fold_change') or '').strip() for o in outs)
                if not has_vals:
                    E.append('%s: change_quote_kind=table_transcription needs the ORIGINAL REPORTED '
                             'MEASUREMENTS as the table prints them (reported_before / '
                             'reported_after on the pair, or value_before / value_after / '
                             'fold_change on an outcome). A transcription with no numbers cannot be '
                             'checked against the table it claims to come from (rule 4b).' % w)
            if not cq:
                E.append('%s: change_quote is empty (rule 2).' % w)
            elif norm_text and qk == 'verbatim_prose':
                # Declaring the quote a PROSE QUOTATION is the enforceable half of the
                # distinction: it must then be in paper_text span by span, whatever pair_source
                # says. This closes the escape hatch a constructed quote used to slip through.
                for span in [x.strip() for x in cq.split('...') if x.strip()]:
                    if _norm(span) not in norm_text:
                        E.append('%s: change_quote_kind=verbatim_prose but this span is not in the '
                                 'paper: %r (rule 5). If it is a reading of a table row rather '
                                 'than a sentence, say change_quote_kind=table_transcription and '
                                 'give the table evidence (rule 4b).%s'
                                 % (w, span[:60], _translit_hint(span)))
            elif norm_text and p.get('pair_source') == 'table':
                # pair_source='table' used to skip verification entirely -- an escape hatch that
                # would pass ANY invented change_quote. Extraction is paid per paper, so an
                # unverified bypass is an incentive problem. A table pair must instead name its
                # table and have both compound labels present somewhere in the paper.
                if not (p.get('table_ref') or '').strip():
                    E.append('%s: pair_source=table needs table_ref naming the table and row '
                             '(rule 4b).' % w)
                # 'appears somewhere in the paper' is too weak: an unrelated comparison would
                # pass. Both labels must appear in the REFERENCED table when that table was
                # reconstructed; fall back to the whole text only when it was not (image-only
                # tables), and say so, so the gap is visible rather than silently forgiven.
                ref = (p.get('table_ref') or '')
                scope, scope_name = None, 'the referenced table'
                if tbl_rows:
                    # table_ref may name SEVERAL tables: a parent in Table 4 and its analogue in
                    # Table 5 is one pair, and scoping to a single table made it unrecordable.
                    # D27: parse only numbers that FOLLOW the word 'table'. The previous
                    # findall grabbed compound and entry numbers too, so
                    # "Table 6, rows for 85 and 93 (entry 9)" scoped to tables 6/85/93/9
                    # and a label present in ANY of them passed -- silently permissive.
                    keys = [k.lower() for k in re.findall(
                        r'tables?\s*((?:[0-9ivx]+(?:\s*(?:,|and|&|-|to)\s*)?)+)', ref, re.I)]
                    keys = [x.lower() for grp in keys
                            for x in re.findall(r'[0-9ivx]+', grp, re.I)]
                    if keys:
                        hit = [t for t in tbl_rows
                               if str(t.get('table', '')).lower() in keys
                               or any(k in str(t.get('caption', '')).lower() for k in keys)]
                        if hit:
                            scope = _norm(' '.join(json.dumps(t.get('rows', '')) for t in hit))
                if scope is None:
                    scope, scope_name = norm_text, 'the paper (table not reconstructed)'
                    W.append('%s: table_ref %r could not be matched to a reconstructed table; '
                             'verified against the full text instead (rule 4b).' % (w, ref[:40]))
                for side, lab in (('before', b_lab), ('after', a_lab)):
                    if not lab or any(_norm(y) in scope for y in _stems_of(lab)):
                        continue
                    # Table reconstruction frequently TRUNCATES (one packet's Table 2 stops at row
                    # 26c while 17 further rows sit readable in paper_text). Erroring there punishes
                    # a correct pair for a builder defect. Demote to a warning when the label is
                    # present in the paper, and keep the error only when it is nowhere at all --
                    # which is still the invented-pair case rule 4 exists to catch.
                    if any(_norm(y) in norm_text for y in _stems_of(lab)):
                        W.append('%s: %s=%r is not in %s but is in the paper '
                                 'text; the table is probably truncated. Verify against the '
                                 'rendered table before training use (rule 4b).'
                                 % (w, side, lab, scope_name))
                    elif _label_is_unreachable(lab) and \
                            _label_parts_present(lab, norm_text, _norm):
                        # F-R45 (v9.3.1). The label FUSES a table's row stub with its column header
                        # or section heading, so no string in the paper is the label and no
                        # table_ref can make this pass. Two extractors reached the same workaround
                        # on this packet without seeing each other; the error used to tell them
                        # nothing and 7 of 8 pairs on doc_64899 failed on it.
                        W.append('%s: %s=%r never appears in full anywhere in the paper, but each '
                                 'of its parts does. This label reads as a table ROW STUB fused '
                                 'with a COLUMN HEADER or section heading, which no table_ref can '
                                 'fix. Accepted; keep table_ref so the row stays traceable, say in '
                                 'the pair note which part came from where, and verify against the '
                                 'rendered table before training use (rule 4b / 6).'
                                 % (w, side, lab))
                    else:
                        E.append('%s: pair_source=table but %s=%r does not appear in %s, nor '
                                 'anywhere in the paper (rule 4).' % (w, side, lab, scope_name))
            elif norm_text:
                for span in [s.strip() for s in cq.split('...') if s.strip()]:
                    if _norm(span) not in norm_text:
                        E.append('%s: change_quote span not found in the paper: %r (rule 5).%s'
                                 % (w, span[:60], _translit_hint(span)))
            if re.search(r'\bfold\b|\bimproved\b|\bIC50\b|\bnM\b|\bEC50\b|\bKi\b', cq, re.I):
                # Downgraded from an error. Rule 8 exists to keep outcomes out of the MODEL INPUT --
                # objective, hypothesis, strategy. change_quote is provenance that the pair exists,
                # and reviews routinely write the only pair-naming sentence as '77 was 300-fold more
                # potent than 76'. Forcing a split around the banned word mangled real quotes.
                # Only warn when it could matter. In reviews and SAR prose the ONLY sentence
                # naming a pair routinely carries the IC50, so warning every time is pure noise
                # (39 of 39 warnings in one batch). Warn when an INPUT level is also affected.
                lvtxt = ' '.join(
                    str((e.get(k) or {}).get('text') if isinstance(e.get(k), dict) else (e.get(k) or ''))
                    for k in LEVELS)
                if re.search(r'\bfold\b|\bIC50\b|\bnM\b|\bEC50\b|\bKi\b', lvtxt, re.I):
                    W.append('%s: change_quote carries outcome language AND so does an input '
                             'level; an outcome may have reached objective/hypothesis/strategy '
                             '(rule 8).' % w)
            # Rule 3. A quote that never names either compound is an episode-level quote reused on
            # a pair it does not describe -- the spray this round exists to stop.
            ev = p.get('pair_evidence')
            if ev not in EVIDENCE:
                E.append('%s: pair_evidence must be one of %s (rule 2).' % (w, sorted(EVIDENCE)))
            # Rule 3 -- the field the round turns on. A real quote for the intent and a real quote
            # for the change do not establish that the two belong together.
            lk = p.get('intent_pair_link')
            if lk not in LINKS:
                E.append('%s: intent_pair_link must be one of %s (rule 3).' % (w, sorted(LINKS)))
            lq = (p.get('intent_pair_link_quote') or '').strip()
            if lk in ('explicit', 'paragraph_context') and not lq:
                E.append('%s: intent_pair_link=%s needs intent_pair_link_quote (rule 3).'
                         % (w, lk))
            if lq and norm_text:
                for span in [x.strip() for x in lq.split('...') if x.strip()]:
                    if _norm(span) not in norm_text:
                        E.append('%s: intent_pair_link_quote not found in the paper: %r (rule 3).'
                                 % (w, span[:60]))
            for oi, o in enumerate(p.get('outcomes') or []):
                ow = '%s outcome %d' % (w, oi)
                if not (o.get('endpoint') or '').strip():
                    E.append('%s: endpoint is required (rule 9).' % ow)
                if o.get('observed_direction') not in OBS_DIRS:
                    E.append('%s: observed_direction must be one of %s (rule 9).'
                             % (ow, sorted(OBS_DIRS)))
                odb = o.get('observed_direction_basis')
                if odb is not None and odb not in OBS_DIR_BASIS:
                    E.append('%s: observed_direction_basis=%r is not one of %s (rule 9).'
                             % (ow, odb, sorted(OBS_DIR_BASIS)))
                if 'objective_met' not in o:
                    E.append('%s: objective_met is required; null is a valid answer (rule 9).' % ow)
                elif o.get('objective_met') is not None and \
                        o.get('objective_met_basis') not in MET_BASIS:
                    E.append('%s: objective_met is set, so objective_met_basis must be one of %s '
                             '(rule 9).' % (ow, sorted(MET_BASIS)))
                if o.get('source') == 'table' and not (o.get('column') or '').strip():
                    W.append('%s: read from a table without naming the column (rule 9).' % ow)
            if ev == 'prose_names_pair' and cq:
                b, aa = str(p.get('before') or ''), str(p.get('after') or '')
                # Journals write compound codes as SDZ-282967, BMS 986165, LY2157299 while
                # compound_labels hold the bare number. A plain (?<![\w-]) lookbehind treats the
                # 'SDZ-' as part of a longer token and rejects a correct prose quote, which pushes
                # annotators into mislabelling real prose pairs as table_row. Allow an optional
                # alphabetic house-code prefix joined by -, space or nothing.
                # compound_labels carry disambiguators the prose never prints: '80(S)',
                # '144(isomers A+B)', '51; CIP-36', 'Ref 34, Cpd 1'. The paper says only '80', so a
                # verbatim quote can never contain the full label. Try the bare stem too.
                named = any(_quote_names_label(cq, x) for x in (b, aa) if x)
                if not named:
                    # D46. The only sentence describing the change frequently names a RANGE
                    # ('ester intermediates 13-19 afforded the target acids 4-10'), and four
                    # fully determined pairs were rejected for it. A range that contains the
                    # label is naming; order is what makes it uncertain, and rule 8c handles
                    # that separately -- so accept, and say what is still owed.
                    ranged = [x for x in (b, aa) if x and _quote_spans_label_range(cq, x)]
                    if ranged:
                        named = True
                        if p.get('assignment_by_order') is not True:
                            W.append('%s: change_quote names %s only inside a range; the member '
                                     'is identified by order, so set assignment_by_order=true '
                                     'with order_counts, or quote the compound\'s own IUPAC name '
                                     'from the Experimental section as a second span joined by '
                                     '" ... " (rule 2 / 8c).' % (w, ', '.join(repr(x) for x in ranged)))
                if not named and all(_label_is_unreachable(x) for x in (b, aa) if x) \
                        and all(_label_parts_present(x, norm_text, _norm) for x in (b, aa) if x):
                    # F-R45 (v9.3.1). Both labels fuse a row stub with a column header, so NO
                    # sentence in this paper can ever contain either of them and prose_names_pair
                    # is structurally unreachable. Erroring here taught two extractors to move the
                    # pair to pair_source='table', where the same labels then failed rule 4 as
                    # well. Say what the record should look like instead of bouncing it.
                    named = True
                    W.append('%s: neither %r nor %r can appear in full in any sentence -- these '
                             'labels fuse a table row stub with a column header. Record the pair '
                             'as pair_source="prose" with pair_evidence="table_row" and keep '
                             'table_ref, so the prose that states the change and the row that '
                             'identifies the compounds are both on the record (rule 2 / 4b).'
                             % (w, b, aa))
                if not named:
                    E.append('%s: pair_evidence=prose_names_pair but change_quote names neither '
                             '%r nor %r (rule 2). If the only sentence names a range that '
                             'contains the compound, quote it and declare assignment_by_order '
                             '(rule 8c); do not retype the range as a label. If the label fuses a '
                             'table row stub with a column header and appears in full nowhere in '
                             'the paper, use pair_source="prose" with pair_evidence="table_row" '
                             'and keep table_ref (rule 4b).' % (w, b, aa))

    # Packet-level unit warning: one per paper, not per row. The en-dash-as-'e' artifact and the
    # dropped micro sign come from the SAME failed font mapping, so they usually travel together.
    _pt = task.get('paper_text') or ''
    _rng = (len(re.findall(r'\b\d+\.\d+e\d+\.\d+\b', _pt))
            + len(re.findall(r'\b\d{1,3}e\d{1,3}\b', _pt)))
    _mu = len(re.findall(r'[\u00b5\u03bc]', _pt))
    _leq = len(re.findall(
        r'(?<![\w.])[eg]\s?\d+(?:\.\d+)?\s*(?:n[mM]|[um\u00b5]M|mM|%|fold)', _pt))
    if _leq:
        W.append('PACKET: %d place(s) where `<=`/`>=` printed as the letters e/g, e.g. "e20 nM" '
                 'meaning "<=20 nM". This is NOT the range shape of rule 9c-ter and appears in '
                 'packets with no range artifact at all -- re-check any bound you recorded.'
                 % _leq)
    if _rng > 20:
        W.append('PACKET: this paper shows the en-dash-as-"e" artifact (%d occurrences). A value '
                 'like 4.6e9.7 is the RANGE 4.6-9.7, and 121e123 is the range 121-123, not the '
                 'label 121e. Re-check every value and label you recorded (rule 9c-ter).%s'
                 % (_rng, '' if _mu else ' This packet ALSO has no micro sign (rule 9c-bis): the '
                    'same conversion dropped both, so treat all of its numbers as suspect.'))

    for x in E:
        print('ERROR   %s' % x)
    for x in W:
        print('WARN    %s' % x)
    print('\n%d error(s), %d warning(s).' % (len(E), len(W)))
    print('Warnings are for a human to read, not a gate: a regex cannot list every group name,')
    print('so rule 1 is ultimately yours to keep. Errors must be fixed before sending.')
    return 1 if E else 0


if __name__ == '__main__':
    sys.exit(main())
