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
import os
import re
import unicodedata
import sys

# The outcome semantics (direction, units, values) live in ONE place -- workstream B's
# `outcome_semantics.py` -- so the checker, CONTRACT.md and the tests cannot drift apart. This file
# imports the rules; it does not restate them. `sys.path` is extended explicitly because the checker
# is also loaded by absolute path (by the test suite and by the run harness), where Python does not
# put this directory on the path for us.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import outcome_semantics as OSEM          # noqa: E402

# F-R47 (v9.3.1): the value-in-table placement already exists, in
# `identity_policy.check_values_before_provenance` -- it puts `value_before` in the parent label's
# own row at the column where `value_after` sits exactly -- and this checker had never imported it.
# Two implementations of one rule is the drift defect this patch exists to fix, so it is reused and
# not rewritten. The import is OPTIONAL because the external candidate bundle ships only the
# checker and `outcome_semantics.py`: where it is absent the structural half of the placement (the
# transcribed value must appear in the paper at all) still runs, and only the column-aware
# `mismatch` warning is lost. The bundle manifest should carry `tools/identity_policy.py`.
try:
    import identity_policy as IDP         # noqa: E402
except Exception:                         # pragma: no cover - absent in the external bundle
    IDP = None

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
DIRS = set(OSEM.DESIRED_DIRECTIONS)
#: `observed_direction` alone gains `not_determined`; `desired_direction` keeps the three.
OBS_DIRS = set(OSEM.OBSERVED_DIRECTIONS)
OBS_DIR_BASIS = set(OSEM.OBSERVED_DIRECTION_BASIS)

# SEVERITY IS NOT RESTATED HERE. `outcome_semantics.SEVERITY` is the one severity table for the
# numerical axis, and this file holds no copy and no override. It used to hold one, and that was
# the same defect class this patch exists to fix -- two statements of one rule that can drift.
# THE LEAD'S RULING, in full, so it is not re-litigated:
# EVERY COUNT BELOW NAMES ITS CORPUS. One rule carrying two numbers in two files reads as an
# inconsistency to anyone auditing this, and the audit is the point: `endpoint_names_no_measured_
# quantity` is 238 outcomes / 212 pairs on the 120-submission validation run
# (data/v9_3_run/workspaces/*/out/*.json -- 5,822 outcomes / 3,461 pairs) and 217 / 194 on the
# export source records (data/v9_3_run_export/v9_2_source_records.jsonl -- 5,081 outcomes). Both
# are right; they are different slices. The `n/m` sweep showed why an unlabelled figure misleads:
# the same rule hit 1 cell in one slice and 27 in another of the same run.
#   * `direction_basis_missing` is a WARNING. On B's 100-paper export cohort 849 of its 918 rows
#     have NOTHING TO QUOTE (independently 1,046 of 1,128 on the 120-submission validation run,
#     data/v9_3_run/workspaces/*/out/*.json), and the fix
#     needs the PDF, so the only available responses are inventing a quote or deleting the
#     direction. A rule whose only responses are inventing content or deleting content will be
#     satisfied by deleting content -- a previous tightening passed its own overreach check
#     (5.1% vs 5.3%) while usefulness collapsed 25 to 3, by deleting half-lives, dihedral angles
#     and SAR rankings.
#   * `unit_suspect_without_correction`, `units_field_carries_prose` and `units_field_is_damaged`
#     are ERRORS. I argued they were the same migration-artifact class and the lead overruled it on
#     the premise, not the description: THE INFORMATION IS ALREADY IN THE RECORD. In both confirmed
#     1,000x cases the extractor diagnosed the defect correctly in its note and only the
#     machine-readable field was wrong, so moving a unit into `units_verbatim` invents nothing and
#     deletes nothing. A 1,000x unit error reaches the consumer silently with its correction in
#     free text no consumer reads, and that is the last rule to weaken before 3,000 externally
#     extracted papers where there is no note anyone will read and no extractor we can ask.
#     Whether v9.3's 556 existing rows can be repaired is a COHORT question, now handled as
#     `outcome_semantics.V93_COHORT_EXEMPTION` -- exempt by declaration, not by passing.
# The discriminator is "does this fail only because the field is new", never the share alone;
# `outcome_semantics.ERRORS_BY_RULING` is where that line is written down.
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


# ---------------------------------------------------------------------------------------------
# THE RETROSPECTIVE REWRITE (rule 1 / rule 10). This is the dominant real faithfulness failure in
# the corpus, now quantified by the blinded 200-pair audit: 10 of 15 retrospective verdicts, across
# 6 papers and 6 independent auditors, quote a RESULTS sentence and rewrite it as the prospective
# objective while leaving `intent_class: author_stated_intent`.
#
# IT IS A WARNING AND IT MUST STAY ONE. Detection is a heuristic over natural language. A false
# positive on a correctly handled record would force an extractor to damage a good submission to
# get it past the checker, and a checker that can do that becomes the author of the record. A
# warning routes the row to human verification, which is the whole intent.
#
# WHAT FIRES IT is a CONJUNCTION, never results-language alone -- a record may legitimately quote a
# results sentence and declare it honestly, and 3 of the 15 retrospective records do exactly that:
#   * results-language in the objective or hypothesis quote, AND
#   * intent_class == author_stated_intent (the record claims the authors attributed an intention),
#     AND
#   * the record also asserts a DESIGN DIRECTION (`direction_basis` explicit_design_progression or
#     contextual_progression) or the quote itself carries a MEASURED VALUE, which is rule 8's own
#     territory.
#
# Calibrated against the audit's own records, all thirteen of them, in
# tests/test_v9_3_1_checker.py: it fires on 10 of 10 positives (doc_14086/e3/p6 and /e3/p11,
# doc_16893/e1/p103 and /e1/p47, doc_66602/e4/p9, doc_97455/e3/p0, doc_13344/e2/p3, /e2/p8 and
# /e3/p5, doc_98319/e4/p18) and on NONE of the 3 honest retrospective declarations
# (doc_16893/e3/p36 -- objective null, author_interpretation, post_hoc_explanation, with an episode
# note saying nothing in the paper claims the bis-conjugate was made to test whether two heads beat
# one; doc_76255/e3/p7; doc_52754/e2/p3). A rule that flagged those three would punish exactly the
# behaviour the contract wants.
RESULTS_LANGUAGE = re.compile(
    r'(?i)\b('
    r'the data of (?:table|figure)'
    r'|(?:data|results?|studies|variations?|modifications?|screening|evaluation|amidation|'
    r'replacement)\s+\S{0,20}\s*(?:reveal|show|confirm|indicat|demonstrat|establish)\w*\s+that'
    r'|(?:reveal|show|confirm|indicat|demonstrat)\w*\s+that\b'
    r'|led to (?:several |a number of |)?compounds?\b'
    r'|w(?:as|ere) (?:the )?most potent\b'
    r'|could not (?:further )?(?:enhance|improve|increase)\b'
    r'|gave the best\b|proved to be\b|turned out to\b|w(?:as|ere) found to\b'
    r'|(?:no|little) (?:significant |further |)(?:increase|improvement|benefit|effect|gain)\b'
    r'|(?:provided|afforded|resulted in|gave|showed|displayed|exhibited)\s+\S{0,24}\s*'
    r'(?:improvement|increase|decrease|loss|gain|enhancement|potency|activity|affinity|'
    r'selectivity)\b'
    r')')
#: A measured value inside an INPUT-level quote is rule 8's own territory, and it is the second
#: limb: it separates doc_98319/e4/p18 ("the most potent analogue in this series (IC50 = 0.34 mM)")
#: from doc_76255/e3/p7, which is indistinguishable from it on every other recorded field.
MEASURED_IN_QUOTE = re.compile(r'(?i)\b(?:IC\s?50|EC\s?50|GI\s?50|K\s?[id]|Kd|pIC\s?50'
                               r'|\d+\s*(?:nM|[uM\u00b5\u03bc]M|mM|pM)|\d+\s*-?\s*fold)\b')
# Rule 8c. WHAT COUNTS AS CORROBORATION YOU ACTUALLY CHECKED. The flag below must not be
# escapable by writing something into `order_corroboration`: a flag you can escape by typing is a
# rule that MANUFACTURES FAKE CORROBORATION, and corroboration is the only mechanism that has ever
# caught an order error -- poisoning it would be worse than the hole it closes. So the field has to
# name a place a reader can go and look: an Experimental/IUPAC name, a table or its column, a
# scheme or figure, an NMR/MS assignment, a named structure, or a literature reference.
# "Checked and it is fine" is not a reference and does not satisfy it.
# Rule 8c. WHAT COUNTS AS CORROBORATION YOU ACTUALLY CHECKED. The ambiguity flag below must not be
# escapable by writing something into `order_corroboration`: a flag you can clear by typing is a
# rule that MANUFACTURES FAKE CORROBORATION, and corroboration is the only mechanism that has ever
# caught an order error -- poisoning it would be far worse than the hole it closes.
#
# CALIBRATED ON THE CORPUS, NOT ON INTUITION. On the 120-submission validation run
# (data/v9_3_run/workspaces/*/out/*.json) the 472 ordered pairs carry 228 distinct
# corroboration texts, and the commonest legitimate form is not a citation at all: the extractor
# QUOTES THE CLAUSE and shows the mapping follows from its own structure -- "'Scaffolds S-1
# (compound 15) and S-5 (compound 16)' maps two scaffolds onto two compounds in printed order;
# corroborated by the earlier sentence ...". A first draft of this rule demanded a named location
# and REJECTED 73 of those 472 real pairs, which is the same false-positive-on-a-hard-error failure
# this patch exists to prevent. That draft was replaced by a DISJUNCTION -- a text was checkable if
# it did any ONE of three things: quoted a span of the paper, named a source or location, or stated
# the assignment label by label -- and the paragraph that follows is why the disjunction is gone
# too. The calibration above still stands and still binds: the commonest legitimate form is the
# QUOTED CLAUSE, and 73 rejections on real records is the failure mode to avoid.
# F-R46 (C2-F, v9.3.1). THE DISJUNCTION DID NOT HOLD, AND IT WAS MEASURED. An adversarial tester
# working as an external extractor cleared this flag with NINE plausible sentences that name no
# place a second reader can go, and the worst path needed no reading at all: `'6a then 10a.'` is
# two label tokens the record already carries in `before`/`after`, so path 3 was satisfiable
# MECHANICALLY on every ordered pair with the PDF closed. A quoted span was never checked against
# `paper_text`, so a fabricated quotation cleared it too. A field satisfiable with plausible text
# is a detector destroyed while every metric improves, and the 3,000-paper stage is extracted by
# PAID EXTERNALS, so "the real 472 texts happen to be substantive" is not the property we need.
#
# WHAT REPLACES IT: no single path establishes corroboration any more. The field must do BOTH
# halves of what a corroborating note does --
#   (a) POINT AT A PLACE: a numbered table/scheme/figure/chart/entry/row/reference, a named
#       section or analytical method (Experimental, IUPAC name, NMR, HRMS, SI), a caption or
#       column -- or quote the paper's own words in a span THIS CHECKER FOUND in paper_text; and
#   (b) SAY WHAT IS THERE: two or more distinct compound labels, a chemical group or name, or a
#       value/assignment.
# 'Confirmed against the Experimental section.' does (a) and not (b). '6a then 10a.' does (b) and
# not (a). A fabricated quotation does neither, because an unfound span is not a span.
#
# MEASURED BEFORE IT WAS WRITTEN, on the same 472 ordered pairs (data/v9_3_run/workspaces/*/out):
# 441 are established, 7 more declare the gap in so many words, and 24 (5.1%) newly draw the
# VERIFY warning -- 13 of them one paper's repeated text that names Table 2 but no cell in it,
# 3 bare cross-references ("see the note on 59."), 4 honest gap phrasings now matched by
# NOTHING_TO_CHECK, 4 descriptions of the list's shape rather than of any evidence. ZERO become
# errors: everything this predicate decides it says as a warning, because whether a sentence
# amounts to corroboration is a reading of free text and a hard error on a correct record is worse
# than the hole it closes. The earlier draft that demanded a named location alone rejected 73 of
# 472; requiring a verified quotation ALONE would have rejected 426, including the best records in
# the corpus (a verbatim quote plus the labels, naming no table) -- both measured, both refused.
#: (a) A PLACE: where the extractor says they looked. A bare 'structures'/'substituents'/
#: 'precursor'/'prepared from'/'see above' is a thing or a gesture, not a place, and is gone.
CORROBORATION_LOCATION = re.compile('(?i)(' + '|'.join([
    r'tables?\s*S?\s*(?:[0-9]+|[IVX]{1,4})(?![A-Za-z])',
    r'schemes?\s*S?\s*(?:[0-9]+|[IVX]{1,4})(?![A-Za-z])',
    r'fig(?:ure)?s?\.?\s*S?\s*(?:[0-9]+|[IVX]{1,4})(?![A-Za-z])',
    r'charts?\s*S?\s*(?:[0-9]+|[IVX]{1,4})(?![A-Za-z])',
    r'entr(?:y|ies)\s*[0-9]', r'\brows?\s*[0-9]', r'\brefs?\.?\s*[0-9]',
    r'\breference[sd]?\s*[0-9]',
    'experimental', 'iupac', 'systematic name', 'chemical name', 'nomenclature', 'ring name',
    r'\bNMR\b', r'\bHRMS\b', r'\bMS\b', 'mass spec', 'elemental analys',
    'supporting information', r'\bSI\b', r'\bESI\b',
    r'\bcolumns?\b', r'\bcaptions?\b', r'\btables?\b', r'\bschemes?\b',
    r'\babstract\b', r'\bresults?\b', r'\bdiscussion\b', r'\bintroduction\b', r'\bchemistry\b',
    r'\bconclusion', r'\bsynthes[ie]s\b', r'\bsections?\b', r'\bheading\b', r'\btitle\b',
    r'\bsentences?\b', r'\bparagraphs?\b', r'\bprose\b', r'\btext\b',
    r'\bnames?\b', r'\blabels?\b', r'\bassignments?\b', r'\bstereodescriptors?\b', r'\bsuffix\b',
]) + ')')
#: (b) WHAT IS THERE: a chemical group, ring, residue or name -- the content a reader would find
#: at the place named. Deliberately CHEMICAL: 'the drawn structures agree' names no chemistry.
CORROBORATION_CONTENT = re.compile(r'(?i)(?:[A-Za-z]*\d[A-Za-z]*-?[A-Za-z]{2,}'
                                   r'|\b(?:meth|eth|prop|but|pent|hex)yl\w*'
                                   r'|\b(?:phenyl|benzyl|aryl|alkyl|amino|amide|amine|oxy|'
                                   r'hydroxy|carbonyl|carboxy|ester|acid|chloro|fluoro|bromo|'
                                   r'iodo|nitro|cyano|sulfon|acetyl|acetamide|pyridyl|pyrrolidin|'
                                   r'piperidin|piperazin|morpholin|imidazol|thiophen|furan|indol|'
                                   r'quinolin|naphth|cyclohexyl|cyclopropyl|trifluoro|halogen|'
                                   r'substituents?|residues?|peptides?|sequences?|'
                                   r'configurations?|enantiomer|diastereomer|'
                                   r'boc|cbz|fmoc|tbs|tms)\w*)')
#: (b), second limb: a measured value or an explicit assignment ('17 = 4-Cl-phenyl').
CORROBORATION_VALUE = re.compile(r'(?<![A-Za-z0-9.])\d+(?:\.\d+)?\s*'
                                 r'(?:nM|[uUµμ]M|mM|pM|%|fold|kcal|°C)\b'
                                 r'|=\s*\S')
#: The honest answer when there was nothing to check the order against. The contract calls this a
#: complete answer and not a failure, so it SATISFIES the corroboration requirement -- and it must
#: STILL raise the ambiguity flag, because a mapping rested on printed order alone is exactly what
#: rule 8c exists for.
NOTHING_TO_CHECK = re.compile('(?i)(' + '|'.join([
    r'nothing\s+(?:was\s+)?(?:available|to\s+(?:check|corroborate|go\s+on))', r'no\s+corroborat',
    r'could\s+not\s+(?:be\s+)?(?:checked|corroborat|verif)', r'nothing\s+in\s+the\s+paper',
    r'no\s+(?:independent\s+)?(?:evidence|source|check)\b', r'no\s+\w+\s+to\s+check\s+it',
    r'not\s+checkable', r'\bunverifiable\b', r'no\s+way\s+to\s+check',
    r'rests?\s+(?:only\s+)?on\s+the\s+printed\s+order',
    r'rests?\s+on\s+(?:list\s+)?order\s+alone', r'is\s+absent', r'\bno\s+table\b',
    r'only\s+the\s+agreement\s+between', r'\bunchecked\b',
    # F-R46. Four real gap declarations the pattern missed, and under the tightened predicate a
    # missed gap is a VERIFY warning on the most candid records in the corpus -- the C1-I
    # inversion, moved to a new shape. 'NONE AVAILABLE; see the 18m -> 18p pair.' (doc_60171) and
    # 'nothing in the packet to check the order against: Table 2 did not survive' (doc_45103).
    r'\bnone\s+available', r'\bnot\s+available\b', r'nothing\s+in\s+the\s+packet',
    r'nothing\s+\w+\s+\w+\s+to\s+check', r'did\s+not\s+survive',
]) + ')')
#: A quoted span of the paper: the extractor shows the clause the mapping comes from. KEPT for the
#: shape test only -- on real texts this regex mis-pairs on every English apostrophe ("the
#: sentence's own '5-fold'"), which is why 275 of the 320 quote-bearing corpus texts looked
#: "unverified" to a naive extract-then-contain check. Containment is measured by
#: `_quotes_a_found_span` over word runs instead, which is apostrophe-proof.
QUOTED_SPAN = re.compile(r"""['"‘’“”]\s*\S+(?:\s+\S+){1,}\s*['"‘’“”]""")
#: Two or more distinct compound-label-like tokens: the text states the assignment itself.
LABEL_TOKEN = re.compile(r'(?<![A-Za-z0-9])((?:[A-Z]{1,3}-)?[0-9]{1,3}[a-z]{0,2})(?![A-Za-z0-9])')
#: A number that belongs to its CITATION, not to a compound: 'Table 1', 'entry 3', 'p. 7'. Without
#: this, 'Table 1.' carries a label token and 'Table 1 and 2' carried two.
_LABEL_IS_CITED = re.compile(r'(?i)(?:tables?|schemes?|fig(?:ure)?s?|charts?|entr(?:y|ies)|rows?|'
                             r'refs?|references?|pages?|pp?|sections?|eq(?:uation)?s?|'
                             r'columns?|notes?)\s*\.?\s*S?\s*$')
#: How many consecutive words of `order_corroboration` must be found verbatim in the paper before
#: the text counts as QUOTING it. Five: four-word runs of ordinary English occur by chance, and a
#: five-word run of a paper's own prose is not available to someone who has not opened it.
CORROBORATION_RUN_WORDS = 5


def _corroboration_labels(text):
    """Distinct compound-label-like tokens in `text`, minus the ones that are citation numbers."""
    out = set()
    for m in LABEL_TOKEN.finditer(text):
        if _LABEL_IS_CITED.search(text[:m.start()]):
            continue
        out.add(m.group(1))
    return out


def _quotes_a_found_span(text, norm_text, norm, min_words=CORROBORATION_RUN_WORDS):
    """True when some run of >= min_words consecutive words of `text` is verbatim in the paper.

    Word runs, not quote marks: the corpus texts nest quotations and carry English apostrophes, so
    pairing the quote characters picks the wrong span four times in five. A run is normalised with
    the checker's own `_norm`, so line breaks, hyphenation and glyph spellings fold exactly as they
    do for rule 5. Returns False when there is no paper to check against -- an unverified
    quotation establishes nothing, which is the whole point of C2-F.
    """
    if not norm_text or norm is None:
        return False
    words = [w for w in re.split(r'\s+', str(text or '')) if w]
    # The window must be FULL. Slicing past the end gave short windows, and the last of them is a
    # single word: 'The substituents are printed beside each compound.' established corroboration
    # on the word 'compound' alone, which is the C2-F hole in a new place.
    for i in range(len(words) - min_words + 1):
        frag = norm(' '.join(words[i:i + min_words]).strip('\'"()[],;:.'))
        if len(frag) >= 6 and frag in norm_text:
            return True
    return False


def _corroboration_is_checkable(text, norm_text=None, norm=None):
    """True when `order_corroboration` both names a place and says what is there (rule 8c).

    `norm_text`/`norm` are the checker's normalised paper and its normaliser. Called with the text
    alone -- as an extractor's draft tool or a test does -- a quotation cannot be verified, so only
    a NAMED location can supply half (a), and the text must still supply (b).
    """
    t = str(text or '').strip()
    if not t:
        return False
    says_what = (len(_corroboration_labels(t)) >= 2 or bool(CORROBORATION_CONTENT.search(t))
                 or bool(CORROBORATION_VALUE.search(t)))
    if not says_what:
        return False
    return bool(CORROBORATION_LOCATION.search(t)) or _quotes_a_found_span(t, norm_text, norm)



# ---- rule 4b, `table_transcription` (F-R47 / F-R48, v9.3.1) ------------------------------------
#: A REAL table identifier, bound to the word: a number or an uppercase roman numeral with no
#: letter after it. The predecessor was `tables?\s*S?\s*[0-9ivx]` under re.I, which the `i` of the
#: next word satisfied -- "the table is not numbered" passed the only decidable half of the
#: transcription requirement.
TABLE_IDENTIFIER = re.compile(r'(?i:tables?)\s*(?i:S)?\s*(?:[0-9]+[a-z]?|[IVX]{1,4})(?![A-Za-z])')
#: A STRUCTURE table: substituent / R-group columns, no activity column. Such a transcription has
#: no measurements to give, and demanding them left it with no recordable form at all (C1-H).
STRUCTURE_COLUMN = re.compile(r'(?i)(?:substituent|\bR[0-9\']?\s*(?:/|and|,|\s)*\s*'
                              r'(?:[A-Z][0-9\']?\s*)?(?:group|column|substituent)|'
                              r'\bR\s*/\s*[A-Z]|structure\s+table|no\s+activity\s+column|'
                              r'carries\s+no\s+activity|structural\s+columns?|'
                              r'\bX\s*(?:and|,|/)\s*Y\b|scaffold\s+column)')
#: Any trace of the table a transcription claims to read: a cell separator, an assignment, or the
#: words a table is read by. Its ABSENCE from 20+ words is what marks a quotation dressed as a
#: transcription -- see the note at the test itself.
TRANSCRIPTION_STRUCTURE = re.compile(r'(?i)[|;=:→\t\n]|->|\brows?\b|\bentr(?:y|ies)\b'
                                     r'|\bcolumns?\b|\btables?\b')

#: `direction_basis` values that ASSERT the paper established a design progression.
DIRECTED_BASIS = {'explicit_design_progression', 'contextual_progression'}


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


def _table_scope(table_ref, tbl_rows, norm):
    """The normalised rows of the table(s) `table_ref` names, or None if none was reconstructed.

    ONE implementation, used by the rule-4 label check and by the F-R47 transcription placement.
    Two implementations of one rule is the drift defect this patch exists to fix, and the parsing
    here is not obvious: D27 -- read only the numbers that FOLLOW the word 'table', because a
    findall over all digits scoped "Table 6, rows for 85 and 93 (entry 9)" to tables 6/85/93/9 and
    a label present in ANY of them passed, which is silently permissive. table_ref may legitimately
    name SEVERAL tables: a parent in Table 4 and its analogue in Table 5 is one pair.
    """
    if not tbl_rows:
        return None
    ref = str(table_ref or '')
    groups = re.findall(r'tables?\s*((?:[0-9ivx]+(?:\s*(?:,|and|&|-|to)\s*)?)+)', ref, re.I)
    keys = [x.lower() for grp in groups for x in re.findall(r'[0-9ivx]+', grp, re.I)]
    if not keys:
        return None
    hit = [t for t in tbl_rows
           if str(t.get('table', '')).lower() in keys
           or any(k in str(t.get('caption', '')).lower() for k in keys)]
    if not hit:
        return None
    return norm(' '.join(json.dumps(t.get('rows', '')) for t in hit))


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
    # Every reconstructed table, both renderings, in one normalised haystack. F-R47 places a
    # transcription's rows and values against the table it CITES first; this is the fallback, so a
    # cell that reached `tables`/`tables_original` but never reached paper_text (image-only tables,
    # and the activity columns the repaired objects dropped -- doc_17246's own note says so) cannot
    # be mistaken for an invented one.
    _hay_tables = _norm(' '.join(
        json.dumps(t.get('rows', '')) for field in ('tables', 'tables_original')
        for t in (task.get(field) or []))) if task else ''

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
        # ---- the retrospective rewrite (see RESULTS_LANGUAGE above). One warning per EPISODE,
        # not per pair: on doc_16893/e1 the same objective quote covers 103 pairs, and 103
        # identical warnings is noise a human stops reading.
        _iq = unicodedata.normalize('NFKC', ' \u2026 '.join(
            (e.get(lv) or {}).get('quote') or '' for lv in ('objective', 'hypothesis')
            if isinstance(e.get(lv), dict)))
        if RESULTS_LANGUAGE.search(_iq) and e.get('intent_class') == 'author_stated_intent':
            _directed = [j for j, q in enumerate(pcs)
                         if isinstance(q, dict) and q.get('direction_basis') in DIRECTED_BASIS]
            _measured = bool(MEASURED_IN_QUOTE.search(_iq))
            if _directed or _measured:
                _why = []
                if _directed:
                    _why.append('%d of its %d pairs assert a design progression in '
                                'direction_basis' % (len(_directed), len(pcs)))
                if _measured:
                    _why.append('the quote itself carries a measured value, which rule 8 keeps '
                                'out of an input level')
                W.append('%s: VERIFY -- an objective/hypothesis quote that reads as a RESULTS '
                         'sentence (%r) is carried with intent_class=author_stated_intent, and %s. '
                         'This is the commonest faithfulness fault in the corpus: 10 of 15 '
                         'retrospective verdicts across 6 papers rewrote a result as the '
                         'prospective objective. If the authors did state the intention, this '
                         'warning is wrong and you should leave the record as it is. If they did '
                         'not, the honest record is objective null with '
                         'intent_class=author_interpretation and '
                         'hypothesis_role=post_hoc_explanation, and a note saying so '
                         '(rule 1 / 10).'
                         % (at, RESULTS_LANGUAGE.search(_iq).group(0)[:60], ' and '.join(_why)))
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
                # WORKSTREAM B'S CORRECTED PREDICATE, and the correction mattered. My first
                # version read any corroboration sentence that mentioned something it could NOT
                # check as "nothing was available", which bounced the best records in the class.
                # x02/doc_53924 e1/p0 disproves it outright: "Table 1 gives 17c and 15c the same
                # P20 group (3,4-OCH2O-), so the third member of '17a-c' maps to the third member
                # of '(2, 3, and 15c)'. The P20 groups of 2 and 3 are not given anywhere in this
                # paper's text or tables ... so the first two elements of the mapping could not be
                # checked." That extractor CORROBORATED the member this pair concerns and then said
                # precisely what remains open -- and we were about to reject it.
                #
                # A RULE THAT TREATS CANDOUR AS ABSENCE TEACHES EXTRACTORS TO DELETE THE CAVEAT.
                # That is the same self-poisoning shape as inventing corroboration, and it costs us
                # the more useful half of the record. So:
                #   * corroboration IS established when the field names a source that was checked
                #     FOR THE MEMBER THIS PAIR CONCERNS, and it stays established when the same
                #     field also records what could not be checked;
                #   * it is NOT established when the field is absent or empty, or says nothing was
                #     available for this pair.
                # Measured on the 120-submission validation run (data/v9_3_run/workspaces/*/out):
                # of 472 pairs with assignment_by_order=true, 437 balance, ZERO have an absent or
                # empty order_corroboration -- so v9.3's "required, not advised" already landed in
                # full -- only 4 state nothing was available, and 24 name a source AND record a gap.
                # Those 24 are the candid records, and they are not the target.
                #
                # F-R46 (C2-F / C1-I, v9.3.1). TWO CHANGES, and the second is why the first can be
                # made at all. (1) `_corroboration_is_checkable` now needs a place AND the content
                # found there, and verifies a quoted span against paper_text -- see its own note.
                # (2) THE GRADIENT IS REVERSED. The contract calls "nothing was available to check
                # it against" plus ambiguous=true with an `alternative` a complete, correct and
                # fully acceptable record, and this code tested `not _established` BEFORE it
                # consulted the gap, so that record drew a VERIFY warning whose remedy it had
                # already applied -- while nine content-free sentences drew nothing at all. An
                # extractor reading those two outcomes learns to write something else instead,
                # which is precisely the behaviour rule 8c exists to prevent. The declared gap is
                # now consulted first and, when the pair is flagged, it is CLEAN.
                _corr = str(p.get('order_corroboration') or '').strip()
                _established = _corroboration_is_checkable(_corr, norm_text, _norm)
                _gap = bool(NOTHING_TO_CHECK.search(_corr))
                _balanced = bool(ok and oc[0] == oc[1])
                _no_paper = '' if norm_text else (
                    ' NOTE: no packet was supplied, so a quoted span could not be checked against '
                    'paper_text; run the checker with the task file before you submit.')
                if not _corr:
                    # STRUCTURAL and unambiguous, so it errors -- and it costs a correct record
                    # nothing, because no pair in the cohort is in this state.
                    E.append('%s: assignment_by_order=true needs order_corroboration -- name where '
                             'you checked the mapping (Experimental-section IUPAC names, a ring '
                             'name in the prose, a surviving substituent column, a scheme '
                             'caption), or say in so many words that there was nothing to check it '
                             'against. The latter is a finding, not a failure (rule 8c).' % w)
                elif _gap and p_amb is True:
                    # THE CONTRACT'S IDEAL RECORD, and it must come out clean. "There was nothing
                    # to check it against" + ambiguous=true + `alternative` (rule 4d errors if the
                    # alternative is missing) is a complete answer and a finding, not a failure.
                    # It said so before this branch existed; the checker did not.
                    pass
                elif _gap:
                    # The gap is declared and the flag is NOT set. Nothing here is invented -- the
                    # only thing missing is the flag that carries it downstream, so this says that
                    # and nothing else. doc_57816 carries both cases in one paper: e12 is four
                    # against four and WRONG, e14 is balanced, corroborated and right, so the
                    # counts do not tell them apart.
                    W.append('%s: order_corroboration says there was nothing to check the order '
                             'against%s, so the mapping rests on the printed order alone. That is '
                             'a complete answer, not a failure -- carry it downstream with '
                             'ambiguous=true and `alternative` naming the other reading, and this '
                             'pair becomes finding-free (rule 8c).'
                             % (w, ' for part of the mapping' if _established else ''))
                elif not _established:
                    # WARNING, not an error. Whether a sentence amounts to "nothing was available"
                    # is a reading of free text no checker can settle, and a pattern match gets
                    # doc_53924 wrong. 65 balanced pairs in the run carry corroboration prose that
                    # names no source this checker recognises, and at least one of them -- x12/
                    # doc_72897 e2/p2, "nothing in the packet fixes which label is the 2-pyridyl and
                    # which the 3-pyridyl" -- is a genuine nothing-available that the pattern
                    # missed. The judgement half of this rule belongs at warning. What must NOT
                    # happen is corroboration invented to clear a flag: that is a rule 5 violation
                    # and strictly worse than a flagged pair, because it removes the one signal that
                    # has ever caught this error.
                    W.append('%s: VERIFY -- order_corroboration %r does not both NAME A PLACE and '
                             'SAY WHAT IS THERE. Name the place (a numbered table and its column, '
                             'a scheme or figure, the Experimental-section name, an NMR or MS '
                             'assignment, a reference) AND what you found at it: the two compound '
                             'labels, the group or ring name, the value -- or quote the paper\'s '
                             'own words, which this checker then looks for in paper_text. If '
                             'nothing was available for THIS pair, say so and set ambiguous=true '
                             'with `alternative` -- that is a complete and fully acceptable record '
                             'and draws no finding at all. Do not write something here to clear a '
                             'flag: an invented corroboration is a rule 5 violation and strictly '
                             'worse than a flagged pair (rule 8c).%s'
                             % (w, _corr[:60], _no_paper))
                if _balanced and not _corr and p_amb is not True:
                    W.append('%s: assignment_by_order=true, the two sides balance and no '
                             'corroboration is recorded, so the mapping rests on the printed order '
                             'alone. doc_57816 carries both cases in one paper -- e12 is four '
                             'against four and WRONG, e14 is balanced, corroborated and right -- so '
                             'the counts do not tell them apart. Set ambiguous=true with '
                             '`alternative` naming the other reading (rule 8c).' % w)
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
            # `table_ref` is owed by any table-sourced pair, whichever kind its quote is. It used
            # to live inside the pair_source=='table' verification branch, which a pair declaring
            # `verbatim_prose` now skips -- so it is asserted here instead of being skippable.
            if p.get('pair_source') == 'table' and not (p.get('table_ref') or '').strip():
                E.append('%s: pair_source=table needs table_ref naming the table and row '
                         '(rule 4b).' % w)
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
                # F-R47 (C2-A, v9.3.1). THE LOCATOR TEST WAS A SUBSTRING MATCH, and the substring
                # was one character long: `tables?\s*S?\s*[0-9ivx]` with re.I is satisfied by the
                # `i` of the NEXT WORD, so `table_ref: "the table is not numbered"` passed the one
                # decidable half of the transcription requirement. It now has to be a real
                # identifier bound to the word -- a number, or an uppercase roman numeral, with no
                # letter after it. An UNNUMBERED table stays recordable: say so and give the page,
                # because a rule with no honest form for a real shape is how the four
                # hard-errors-on-correct-records of 2026-12-19 happened.
                _unnumbered = re.search(r'(?i)(?:un-?numbered|not\s+numbered|no\s+(?:table\s+)?'
                                        r'number|without\s+a\s+number)', tr)
                _has_page = re.search(r'\b(?:pp?\.?|pages?)\s*S?\s*[0-9]', tr, re.I)
                if not TABLE_IDENTIFIER.search(tr):
                    if _unnumbered and _has_page:
                        W.append('%s: change_quote_kind=table_transcription on a table you say is '
                                 'not numbered. Accepted on the page you give; name the caption\'s '
                                 'first words in the note as well, so a reader lands on the same '
                                 'table (rule 4b).' % w)
                    else:
                        E.append('%s: change_quote_kind=table_transcription needs table_ref to '
                                 'name the TABLE ("Table 3", "Table S2", "Table IV"), so the '
                                 'comparison can be found. %r names no table identifier. If the '
                                 'table really carries no number, say so in table_ref AND give the '
                                 'page ("p. 4512, the unnumbered table") (rule 4b).' % (w, tr[:50]))
                # WARNING, not an error, on the lead's severity principle. "Does this free-text
                # field name a page?" is a SHAPE INFERENCE over natural language, not a structural
                # test: a reference written "Table 3, printed on 4512" satisfies the requirement
                # and fails the regex. A false positive here would push an extractor to invent a
                # page number to get past the checker, which is the exact failure mode the
                # principle exists to prevent. Naming the TABLE stays an error: the literal word
                # has to be there, and that is decidable.
                if not _has_page:
                    W.append('%s: change_quote_kind=table_transcription without the publication '
                             'PAGE in table_ref ("p. 4512, Table 3", or "p. S7" for supporting '
                             'information). A table number alone does not locate a table in a '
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
                # F-R48 (C1-H, v9.3.1). A STRUCTURE TABLE HAS NO NUMBERS, and demanding them left
                # the commonest way a matched pair is established with NO recordable form: an
                # R-group / substituent table with no activity column. The three available
                # responses were to invent numbers, to mislabel the kind, or to drop the pair. A
                # transcription of a STRUCTURE table is exempt from the measurements and owes the
                # rows instead -- which is the same obligation in the only currency that table has.
                # Inferred, not declared: there is no field for it, and an inference that only ever
                # REMOVES an error cannot create a false rejection. If a declared field is added to
                # the contract, read it here instead.
                _structure_only = (not any(
                    o.get('value_before') is not None or o.get('value_after') is not None
                    or str(o.get('fold_change') or '').strip() for o in outs)
                    and bool(STRUCTURE_COLUMN.search(
                        '%s %s %s' % (p.get('column') or '', p.get('note') or '', cq))))
                if not has_vals and not _structure_only:
                    E.append('%s: change_quote_kind=table_transcription needs the ORIGINAL REPORTED '
                             'MEASUREMENTS as the table prints them (reported_before / '
                             'reported_after on the pair, or value_before / value_after / '
                             'fold_change on an outcome). A transcription with no numbers cannot be '
                             'checked against the table it claims to come from. If the table you '
                             'read is a STRUCTURE table with no activity column, say so in the '
                             'note and name the substituent columns in `column` (rule 4b).' % w)
                # F-R47 (C2-A), the heart of it. The obligations above are all satisfiable FROM
                # THE PACKET ALONE, with the paper closed: the table number, two row ids, a column
                # and the numbers are copyable from `compound_labels` and the table headers. So a
                # declared transcription is now placed in the table it cites. Rows and values are
                # checked with the SAME two-tier severity the label check uses, because table
                # reconstruction truncates (in the carrier packet Table 1 keeps the 6a-6n half and
                # drops 10a-10n): absent from the reconstructed table but present in the paper is a
                # WARNING, absent from the paper altogether is an ERROR -- the invented-row and
                # invented-number cases, which no truncation can explain.
                if norm_text:
                    # F-R47, the escape hatch itself. The SAME invented clause, spliced into a real
                    # change_quote, hard-errors on the default path, hard-errors under
                    # `verbatim_prose`, and passed with ZERO errors the moment the extractor typed
                    # `table_transcription` -- one word switching rule 5 off. The checker's own
                    # comment records that `pair_source: table` "used to skip verification entirely
                    # -- an escape hatch that would pass ANY invented change_quote"; the hatch was
                    # open again under a new name.
                    # A transcription is exempt from span containment because a reading of a table
                    # is NOT a sentence of the paper, and C1-H shows the honest form it takes:
                    # separators, row stubs, `R = H`. A long run of flowing prose with no trace of
                    # a table is not that -- it is a quotation, and a quotation is verified by
                    # containment whatever kind it is declared. The inference is a SHAPE inference,
                    # so it is kept conservative (20+ words AND not one separator, assignment, or
                    # the words row/entry/column/table) and its consequence is decidable: either
                    # those words are in the paper or they are not. An honest extractor caught by
                    # it has two cheap repairs, both of which improve the record -- name the row or
                    # column in the quote, or declare `verbatim_prose` if it really is a span.
                    _words = len([x for x in re.split(r'\s+', cq) if x])
                    if _words >= 20 and not TRANSCRIPTION_STRUCTURE.search(cq):
                        for span in [x.strip() for x in cq.split('...') if x.strip()]:
                            if _norm(span) not in norm_text:
                                E.append(
                                    '%s: change_quote_kind=table_transcription, but this quote is '
                                    '%d words of continuous prose with no row, entry, column or '
                                    'table in it -- and it is not in the paper: %r. A reading of a '
                                    'table names its cells ("row 6a: R = H | row 10a: R = H, '
                                    'N-(coumarin-3-carbonyl)"); a sentence copied from the paper '
                                    'is change_quote_kind=verbatim_prose and must be there span by '
                                    'span. Declaring a transcription does not suspend rule 5.%s'
                                         % (w, _words, span[:60], _translit_hint(span)))
                    _tscope = _table_scope(tr, tbl_rows, _norm)
                    for key in ('row_before', 'row_after'):
                        rid = str(p.get(key) or '').strip()
                        if not rid:
                            continue
                        if _tscope is not None and any(_norm(y) in _tscope
                                                       for y in _stems_of(rid)):
                            continue
                        if any(_norm(y) in norm_text or _norm(y) in _hay_tables
                               for y in _stems_of(rid)):
                            if _tscope is not None:
                                W.append(
                                    '%s: %s=%r is not in the reconstructed table (table_ref %r) '
                                    'but is in the paper; the table is probably truncated. Verify '
                                    'against the printed table before training use (rule 4b).'
                                         % (w, key, rid, tr[:30] or 'table'))
                            continue
                        # WARNING, deliberately, and measured: a row identifier is a FREE-TEXT
                        # description of a row ("entry 4 (R = H)"), and a reconstruction whose row
                        # stubs are the compound labels contains no such string even when the
                        # record is perfect -- the checker's own fixture is exactly that shape. An
                        # error here would be the fifth hard-error-on-a-correct-record of the day.
                        # The invented transcription is caught by the prose test above and by the
                        # value placement below, both of which are decidable.
                        W.append('%s: VERIFY -- %s=%r appears nowhere in the paper, so this '
                                 'transcription cannot be placed in the table it cites. Give the '
                                 'row identifier AS THE TABLE PRINTS IT (its entry number or row '
                                 'stub); if the reconstruction dropped the column that carries it, '
                                 'say so in the note (rule 4b).' % (w, key, rid))
                    _vals = [str(p.get(k) or '').strip()
                             for k in ('reported_before', 'reported_after')]
                    _vals += [str(o.get(k) or '').strip() for o in outs
                              for k in ('value_before', 'value_after')]
                    for v in [x for x in _vals if x]:
                        toks = re.findall(r'\d+(?:\.\d+)?', v)
                        if not toks:
                            continue
                        # The haystack is the cited table, the whole paper AND every reconstructed
                        # table: a packet can carry a table the extractor read whose cells never
                        # reached paper_text (image-only tables are rebuilt into `tables`, and
                        # `tables_original` keeps activity columns the repaired objects dropped).
                        # Erroring on a value that is sitting in one of them would punish a correct
                        # record for where the builder happened to put the cell. What is left is
                        # the number that is in NO rendering of the paper at all, which is the
                        # invented measurement and nothing else.
                        if any(t in _hay_tables or _norm(t) in norm_text for t in toks):
                            continue
                        E.append('%s: the transcribed value %r appears nowhere in the paper, so it '
                                 'cannot be placed in %s. Give the measurement AS THE TABLE PRINTS '
                                 'IT -- do not convert, round or reconstruct it (rule 4b / 5).'
                                 % (w, v[:30], tr[:30] or 'the table it cites'))
                    # And the richer placement, from the module that already owns this rule:
                    # `identity_policy.check_values_before_provenance` puts value_before in the
                    # parent's OWN row at the column where value_after sits exactly. A `mismatch`
                    # is a determinate contradiction, not a truncation artifact -- but it is still
                    # a warning, because a repeated value elsewhere in the product's row can pick
                    # the wrong column, and the audit treats a mismatch as a finding to read, not
                    # as a verdict. Optional import: the external candidate bundle ships the
                    # checker and outcome_semantics only (see the report to the lead).
                    if IDP is not None and (task.get('tables') or task.get('tables_original')):
                        _rend = IDP.packet_table_renderings(task)
                        for oi, o in enumerate(outs):
                            res = IDP.check_values_before_provenance(
                                b_lab, a_lab, o.get('table_id') or tr,
                                o.get('value_before'), o.get('value_after'), _rend)
                            if res.get('verdict') == 'mismatch':
                                W.append('%s outcome %d: VERIFY -- %r\'s own row in %s carries %r '
                                         'at the column where %r sits exactly, not the %r you '
                                         'report. Read the two cells again against the printed '
                                         'table (rule 4b / 9c).'
                                         % (w, oi, b_lab, o.get('table_id') or tr[:20],
                                            res.get('parent_cell'), o.get('value_after'),
                                            o.get('value_before')))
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
                scope, scope_name = _table_scope(ref, tbl_rows, _norm), 'the referenced table'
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
                # The whole numerical axis -- direction, units, values -- comes from
                # outcome_semantics, which is the single place those rules live. The checker
                # routes by the finding's own severity, with the documented overrides above.
                for f in OSEM.check_outcome(o, where=ow):
                    (E if f.severity == 'error' else W).append(f.message)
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
