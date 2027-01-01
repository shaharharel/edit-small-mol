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

CLASSES = {'author_stated_intent', 'author_interpretation', 'unclear'}
BASES = {'experimental_structure', 'model', 'sar_only', 'unclear'}
EVIDENCE = {'prose_names_pair', 'table_row', 'series_member'}
LINKS = {'explicit', 'paragraph_context', 'series_context', 'inferred', 'unsupported'}
DIRS = {'increase', 'decrease', 'unchanged'}
MET_BASIS = {'author_stated', 'annotator_judgement'}
SYNTH = {'synthesized', 'proposed', 'unclear'}
SOURCE_REMOVE = {'firsthand', 'reported', 'reviewer_interpretation'}
PAIR_BASIS = {'explicit', 'stated_series', 'systematic'}   # v9.3 rule 4e
PAIR_SOURCE = {'prose', 'table'}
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
    'observed_direction': DIRS,
    'desired_direction': DIRS,
    'objective_met_basis': MET_BASIS,
    'decision_type': DECISION_TYPE,
    'relationship_type': RELATIONSHIP_TYPE,
    'hypothesis_role': HYPOTHESIS_ROLE,
    'parent_basis': PARENT_BASIS,
    'direction_basis': DIRECTION_BASIS,
}
# Which of those live on the episode and which on the pair. Everything here is optional:
# a missing axis is a finding, a misspelt one is a defect.
EPISODE_ENUMS = ('decision_type', 'relationship_type', 'hypothesis_role',
                 'parent_basis', 'direction_basis')
PAIR_ENUMS = ('decision_type', 'relationship_type', 'hypothesis_role',
              'parent_basis', 'direction_basis', 'pair_source')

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
    head = re.split(r'[;(]', x)[0]
    m = re.search(r'(\d+[a-z]?)\s*$', head)
    if m:
        out.add(m.group(1))                                 # 'Ref 34, Cpd 1' -> '1'
    m = re.search(r'([A-Za-z]?\d+[a-z]?)$', head.replace(' ', ''))
    if m:
        out.add(m.group(1))                                 # '3R,4S-102b' -> '102b'
    return {y for y in out if y}

def _quote_names_label(cq, lab):
    """Does change_quote name compound `lab`, allowing how journals actually print series?

    Papers compress series: '12b,c', '110a-c', '58a-d'. The member '12c' may never appear as a
    standalone token, so a literal match pushes genuinely prose-named pairs to `series_member`.
    """
    for y in _stems_of(lab):
        if re.search(r'(?<!\w)[A-Z]{0,6}[- ]?%s(?![0-9])(?![a-z]{2})' % re.escape(y), cq):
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
    for mm in re.finditer(r'(?<!\w)%s\s*([a-z])\s*[-\u2013e]\s*([a-z])(?![\w])' % re.escape(num),
                          cq, re.I):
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
    for mm in re.finditer(r'(?<![\w.])(\d{1,4})\s*[-\u2013e]\s*(\d{1,4})(?![\w]|\.\d)', cq):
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
        for a, b in (('\u2013', '-'), ('\u2014', '-'), ('\u2212', '-'),
                     ('\u2018', "'"), ('\u2019', "'"), ('\u201c', '"'), ('\u201d', '"')):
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
        if n_levels == 0 and not (e.get('no_change_reason') or '').strip():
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
                if not str(p.get('order_corroboration') or '').strip():
                    W.append('%s: assignment_by_order=true without order_corroboration -- name '
                             'where you checked the mapping (Experimental-section IUPAC names, a '
                             'ring name in the prose, a surviving substituent column), or say '
                             'there was nothing to check it against (rule 8c).' % w)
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
            if not cq:
                E.append('%s: change_quote is empty (rule 2).' % w)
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
                if o.get('observed_direction') not in DIRS:
                    E.append('%s: observed_direction must be one of %s (rule 9).'
                             % (ow, sorted(DIRS)))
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
                if not named:
                    E.append('%s: pair_evidence=prose_names_pair but change_quote names neither '
                             '%r nor %r (rule 2). If the only sentence names a range that '
                             'contains the compound, quote it and declare assignment_by_order '
                             '(rule 8c); do not retype the range as a label.' % (w, b, aa))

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
