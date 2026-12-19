#!/usr/bin/env python3
"""Prepare -- and ONLY prepare -- the v9.3.1 confirmation run: two cohorts of 25.

THIS SCRIPT DISPATCHES NOTHING. It selects papers, builds workspaces, writes one identical
brief and one pre-registered evaluation criteria document, and then runs a gate. The gate
REFUSES to declare the run dispatchable until every input it needs is physically present. It
never skips a paper it cannot reach.

----------------------------------------------------------------------------------------
WHY TWO COHORTS, REPORTED SEPARATELY AND NEVER POOLED
----------------------------------------------------------------------------------------
The confirmation run answers one question: does the v9.3.1 patch reduce DEMONSTRATED
scientific errors without reducing scientific reasoning coverage or introducing regressions?
Those are three different measurements and two of them need different papers.

  AFFECTED-25   papers on which a fault was demonstrated by the blinded 200-pair audit or by
                the 120-extraction validation run. These can show CORRECTION. They cannot show
                generalisation: the fixes were designed by reading these papers, so a fault
                disappearing here is consistent with overfitting to them.

  FRESH-25      papers never read in any round, drawn by the recorded v9.3 fresh-cohort
                procedure. These can show REGRESSION and generalisation. They cannot show
                correction, because no fault was demonstrated on them.

Pooling them would let a correction on the affected papers pay for a regression on the fresh
ones. The two numbers are reported side by side, never summed, never averaged together.

----------------------------------------------------------------------------------------
THE DISPATCH DEFECTS THIS BUILD IS DESIGNED AGAINST (all real, all from the last run)
----------------------------------------------------------------------------------------
F-R7  / F-R22  One workspace drew the same paper as BOTH its primary and its duplicate
               assignment. 2 of 20 duplicates measured nothing. A dict keyed (workspace,
               paper) silently collapsed the two and misrouted the survivor. Here a paper may
               appear at most ONCE in a workspace -- asserted, not conventioned -- so the
               collision cannot be represented, and the duplicate relationship is resolved
               from the answer-side index rather than from a filename prefix.

F-R31          104 of 105 submissions were written as `out/<doc_id>.json` while one used the
               `dup__` prefix the packet had. An aggregator globbing by packet filename would
               have reported agreement over ONE duplicate instead of twenty. Here no packet
               carries a prefix at all.

FIX-3 defect 1 The v9.3 answer key spells documents `doc_36854` while v9.2 spells them `36854`.
               A loop building `'doc_%s.json' % doc_num` therefore looked for
               `doc_doc_36854.json`, swept 0 of 100 papers and exited 0. Every id this script
               writes is normalised through `doc_id()` and asserted against `^doc_[0-9]+$`;
               a sweep that reaches 0 papers is an error, not a result.

A-24 / F-R8    "Absent becomes a pass": a zero denominator printed as 100% coverage. Every
               ratio this script prints carries its denominator, and a zero denominator raises.

----------------------------------------------------------------------------------------
WHAT IS DELIBERATELY DIFFERENT FROM THE v9.3 WORKSPACE LAYOUT, AND WHY
----------------------------------------------------------------------------------------
The v9.3 `ASSIGNMENT.json` carried `{"kind": "fresh"|"existing"|"duplicate", "doi", "packet"}`
and duplicate packets were shipped as `dup__<doc_id>.json`.

Both fields are removed here, and this is a BLINDING fix, not a style preference:

  * `kind: existing|fresh` tells an extractor which cohort a paper is in. In this run that is
    the answer side -- "previously affected" is exactly the information that would make an
    extractor look harder at precisely the pairs we are measuring. The v9.3 run could afford
    the label because its contrast was v9.2-vs-v9.3 on the same papers; this run cannot.
  * `dup__` tells an extractor its reading is a duplicate, and F-R31 shows the prefix also
    corrupted the aggregation it was supposed to help.

Cohort membership, duplicate pairing and every fault class live in
`COHORT_INDEX_DO_NOT_SHIP.json`, which is asserted absent from every workspace.

Usage
    python3 experiments/covalentformer/v9_3_1/prepare_confirmation.py            # build + gate
    python3 experiments/covalentformer/v9_3_1/prepare_confirmation.py --gate-only
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import shutil
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ----------------------------------------------------------------------------- inputs (read only)
UNIVERSE_CSV = 'data/literature_intent_papers_reranked_full.csv'
CHEMBL_DB = 'data/chembl_db/chembl/36/chembl_36.db'
PDF_POOL_GLOB = os.path.expanduser('~/Documents/github/paper_extract/pdfs_*/*.pdf')
RUN_EXPORT = 'data/v9_3_run_export/v9_2_all_pairs.csv'          # the v9.3 RUN export (3,021 pairs)
AUDIT_CSV = 'data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv'
RUN_META_GLOB = 'data/v9_3_run/workspaces/*/out/*.meta.json'
RUN_SUBS_GLOB = 'data/v9_3_run/workspaces/*/out/*.json'
V93_PACKETS = 'data/v9_3_packets_repaired/tasks'                # affected-cohort packets live here
V93_FRESH_PACKETS = 'data/v9_3_run/tasks_fresh'

PRIOR_TASK_DIRS = [
    'data/v9_3_packets_repaired/tasks', 'data/v9_3_run/tasks_fresh', 'data/v9_3_run_tasks',
    'data/v9_repr100/tasks', 'data/v9_repr20/tasks', 'data/v9_pilot100/tasks',
    'data/v9_extraction/tasks', 'data/v9_gold/papers',
]

OUT = 'data/v9_3_1_confirm'
# ALL 50 packets -- affected and fresh alike -- must be built here, by the FINAL v9.3.1 packet
# builder, for two independent reasons:
#   1. CORRECTNESS OF THE TEST. The patch changes the PACKET LAYER (workstream C annotates a
#      packet with render directives for a lost table). Dispatching the affected 25 on their
#      ORIGINAL v9.3 packets would leave the single highest-value fix -- the one every one of
#      ten auditors reached independently, and the one upstream of all eight confirmed wrong
#      directions -- untested on the papers chosen to test it.
#   2. BLINDING. Packets built at different times by different builder versions are
#      distinguishable from their own metadata. One builder, one run, one directory.
PACKET_DIR = os.path.join(OUT, 'tasks_v931')

SEED_FRESH = 25122026
SEED_ASSIGN = 20261220
N_PER_COHORT = 25
N_WORKSPACES = 12
N_DUPLICATES_PER_COHORT = 5
READINGS_PER_WS = 5     # 12 x 5 = 60 = 50 primaries + 10 duplicates

# The dpi the packet build must render at. 200 sits inside the 170-400 dpi band in which six
# independent auditors read every value they needed off a rendered page, and it is what
# workstream C's detector defaults to. The gate accepts anything >= MIN_RENDER_DPI and records
# what was actually used, rather than demanding one number.
RENDER_DPI = 200
MIN_RENDER_DPI = 170
PAGE_EVIDENCE_VERSION = 'v9.3.1-page_render'

# v9.3 fresh-50 eligibility, from data/v9_repr100/V93_COHORTS.json["design"], reproduced exactly.
MIN_COMPOUNDS, MAX_COMPOUNDS = 8, 600
V93_FRESH_QUINTILE_MEDIANS = [14, 22, 31, 42, 68]
V93_FRESH_POOL_SIZE_RECORDED = 12768

DOC_RE = re.compile(r'^doc_[0-9]+$')


# =========================================================================================
# THE FAULT LEDGER
# =========================================================================================
# Every entry is a fault class DEMONSTRATED on a named paper, with the finding that
# demonstrated it. Nothing here is inferred: each cite is either an adjudication row in
# AUDIT_CONSOLIDATED_200.csv (verified programmatically by `verify_ledger`) or a numbered
# finding in AUDIT_FINDINGS.md / RUN_FINDINGS.md.
#
# `csv_col` names the adjudication column that carries the class where one exists. Where it is
# None the class is narrative-only -- table loss, constructed quotes and ordered mapping have
# no adjudication column, which is itself one of the audit's findings (A-24).
FAULT_CLASSES = {
    'C01_table_loss_raster': dict(
        label='Image-only (raster) table lost from the packet',
        required=True,
        fix='workstream C: rendered-page access + loss-class detector (page_render.py)'),
    'C02_table_loss_vector': dict(
        label='Pure-vector table lost from the packet (no embedded image, glyphs are drawings)',
        required=True,
        fix='workstream C: vector branch of the loss-class detector'),
    'C03_unit_1000x': dict(
        label='1,000x unit fault (micro sign lost; uM printed/stored as mM)',
        required=True,
        fix='workstreams B+E: unit enforcement + unit_suspect propagation to the export'),
    'C04_direction_reversed': dict(
        label='Outcome direction REVERSED against the printed table',
        required=True,
        fix='workstream B: direction semantics (direction anchored to the number)'),
    'C05_direction_flattened': dict(
        label='Real change flattened to `unchanged`, or a direction manufactured / dropped '
              'because the enum has no not-available value',
        required=True,
        fix='workstream B: additive direction enum (`unverifiable` / `not_stated`)'),
    'C06_wrong_parent_values': dict(
        label="values_before taken from a different compound's table row",
        required=True,
        fix="workstream E: assert values_before comes from parent_label's own row (A-28)"),
    'C07_product_contradicted': dict(
        label='Mapped parent or product structure contradicted by the paper',
        required=True,
        fix='workstream F: identity review-first policy'),
    'C08_stereo_fault': dict(
        label='Stereochemistry asserted, erased, half-specified or given the wrong hand',
        required=True,
        fix='workstream F: identity review-first policy + CIP-vs-printed-column check'),
    'C09_constructed_quote': dict(
        label='`change_quote` constructed rather than verbatim (rule 5 uncheckable)',
        required=True,
        fix='workstream D: contract + checker (forbid constructed quotes / require raw cell text)'),
    'C10_attribution_episode_wide': dict(
        label='Episode-wide `source_remove` attribution error (rule 9e)',
        required=True,
        fix='workstream D: contract worked example for rule 9e'),
    'C11_ordered_mapping': dict(
        label='Ordered ("respectively") mapping where printed order is wrong or counts mislead',
        required=True,
        fix='workstreams D+E: rule 8c widening + order_counts/order_corroboration propagation'),
    'C12_null_edit': dict(
        label='parent_smiles == product_smiles byte-for-byte with a non-zero delta',
        required=True,
        fix='workstream E: cardinality / null-edit assertion'),
    'C13_salt_stoichiometry': dict(
        label="Salt / counterion state inconsistent between the pair's two legs",
        required=False,
        fix='workstream F: identity review-first policy'),
    'C14_formula_line_unreliable': dict(
        label='Printed elemental formula contradicts the named compound (the mass is right)',
        required=False,
        fix='workstream F: validate formula-vs-mass, not formula-vs-SMILES (A-27)'),
    'C15_quote_swallows_furniture': dict(
        label='Verbatim quote swallows page furniture or a whole table and still passes',
        required=False,
        fix='workstream D: quote-length / table-boundary guard'),
    'C16_source_conflict': dict(
        label='The paper contradicts itself and the record cannot say which source it followed',
        required=False,
        fix='workstream D: make `source_conflict` a first-class identity value (A-18)'),
    'C17_extra_change': dict(
        label='Undeclared extra structural change beyond the one the reasoning describes',
        required=False,
        fix='workstream F: identity review-first policy'),
}


# ---------------------------------------------------------------------------------------
# HOW A LEDGER CLAIM IS VERIFIED. Each entry says so itself, so an over-claim is a BUILD
# ERROR rather than a sentence nobody checks. The first version of this ledger made 13
# over-claims -- classes asserted on papers whose adjudication rows do not carry them -- and
# the verifier caught every one. They are now either re-pointed at the column that does carry
# the fault, or declared narrative. That is the whole point of making the ledger executable.
# ---------------------------------------------------------------------------------------
def adj(col, val, cite):
    """Verified against AUDIT_CONSOLIDATED_200.csv: >= 1 adjudicated row with col == val."""
    return dict(kind='adjudicated', col=col, val=val, cite=cite)


def exp_(what, cite):
    """Verified against the v9.3 run export: 'null_edit' or 'assignment_by_order'."""
    return dict(kind='export', what=what, cite=cite)


def sub(cite):
    """Verified against the run submissions: >= 1 outcome carrying `unit_suspect`."""
    return dict(kind='submission_flag', cite=cite)


def note(cite):
    """NOT machine-verifiable: a numbered finding in AUDIT_FINDINGS.md / RUN_FINDINGS.md.

    Table loss, constructed quotes and ordered mapping have NO adjudication column at all --
    which is itself finding A-24: the export omitted `order_counts`, `order_corroboration` and
    `unit_suspect`, the three fields the audit most needed. A narrative cite is weaker evidence
    than an adjudicated row and is labelled as such everywhere it is reported.
    """
    return dict(kind='narrative', cite=cite)


LEDGER = {
 'doc_98319': {
  'C03_unit_1000x': adj('numeric_units', 'bad', 'A-20: found independently by a01 (/e0/p5, /e3/p16) and a06 (/e0/p5, /e4/p18), both rendering the table header (a01 at 400 dpi). The PDF prints "IC50 (uM)", its own text layer renders the micro sign as "m", the packet says mM, and the structured units field stores "mM as printed". 5 numeric_units=bad rows'),
  'C01_table_loss_raster': note('A-20: the header reached the packet as text only; both auditors needed the rendered page to see the micro sign'),
 },
 'doc_73823': {
  'C03_unit_1000x': adj('numeric_units', 'bad', 'lead-confirmed uM printed as mM; 1 numeric_units=bad row; 30 unit_suspect outcome rows in the submission'),
 },
 'doc_52902': {
  'C03_unit_1000x': adj('numeric_units', 'bad', 'A-20: before = 0.083 (uM) and after = 12 (nM) with the units field EMPTY -- a latent 145x that only free text prevents. a01 recovered the true matched pair (0.083 -> 0.012 uM) from the image-only Table 2'),
  'C01_table_loss_raster': note('A-20: Table 2 is image-only and a01 recovered it by rendering'),
 },
 'doc_13344': {
  'C03_unit_1000x': sub('262 unit_suspect outcome rows, the largest carrier in the run. NOTE, because it changes what this paper tests: there is NO adjudicated numeric_units=bad row here, so doc_13344 tests unit-flag PROPAGATION (fix 2) rather than a demonstrated 1000x error in the record'),
  'C05_direction_flattened': adj('numeric_direction', 'bad', '2 numeric_direction=bad rows'),
  'C08_stereo_fault': note('A-10 (a04 e3/p5): Table 4 prints conf(*) = R for compound 72 while the product SMILES encodes S, copied from 54; a04 checked CIP priorities in BOTH the alpha- and gamma-amide frames and confirmed they are genuinely opposite configurations, not a CIP artefact. Also a05 e2/p8, a06 and a01 e1/p23 -- four auditors, four pairs, one paper. The spiroglumide centre is defined in the parent and undefined in the product across ALL 77 pairs'),
  'C11_ordered_mapping': note('A-5 (a00): a "respectively" clause with inverted adjectives, caught by rule 8c'),
  'C12_null_edit': exp_('null_edit', '1 byte-identical parent/product pair in the run export'),
  'C15_quote_swallows_furniture': note('A-7 (a00): e2/p9 swallows Scheme 1 caption, the masthead and the copyright line'),
  'C16_source_conflict': adj('identity_product', 'source_conflict', 'lead-confirmed undeclared significance threshold inside one record plus a paraphrase error; 1 source_conflict row'),
  'C01_table_loss_raster': note('A-8 (a04): one of the 8 of 15 papers whose tables render perfectly from the PDF at 3x zoom'),
 },
 'doc_60171': {
  'C04_direction_reversed': adj('numeric_direction', 'bad', 'A-21 (a05 e4/p6): recorded increase; the recovered Table 2 gives 7a Ki 2.1 / U-87 377 and 16i Ki 1.0 / 136, so the enzyme-to-cell shift FELL 180 -> 136 and cellular potency improved 2.8x. The authors sentence compares 16i to the other piperazines 16h/16e, not to 7a -- "a result statement re-attached to the wrong pair"'),
  'C01_table_loss_raster': note('A-21: found only because the auditor recovered an image-only table'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '1 extra_change row'),
 },
 'doc_124288': {
  'C04_direction_reversed': adj('numeric_direction', 'bad', 'A-14/A-21 (a02 e3/p1): mouse CLi recorded increase; Table 6 prints 28 = 2.5 -> 29 = 1.8 mL/min/g, a DECREASE. Cause: "the Cli was above our targeted level of <1 mL/min/g" read as a comparison with 28 when it is an ABSOLUTE THRESHOLD'),
  'C01_table_loss_raster': note('A-14 (a02): Tables 2 and 6 are raster and were recovered in full at 190-200 dpi'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '1 extra_change row'),
  'C16_source_conflict': note('F-R33 (x02): 11 pairs carry a flag solely because prose and table disagree about one compound structure, and nothing in the schema records which source the extractor followed'),
 },
 'doc_129493': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', 'A-9 (a04 e3/p5): Table 1 prints p-ERK IC50 45 -> 73 nM and the record says unchanged, anchored on the authors "no further benefit" BECAUSE Table 1 was missing from the packet -- and it renders fine from the PDF. A-14 (a02 e3/p4): p-ERK 45 -> 92 nM and SOS1 3.8 -> 10 nM. 2 numeric_direction=bad rows'),
  'C01_table_loss_raster': note('A-8/A-14: Tables 1-2 are raster; the rendered table also resolved a paper-internal contradiction that the extractor had correctly flagged as unresolvable'),
 },
 'doc_97455': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', 'A-14 (a02 e3/p0): unchanged taken from "provided no significant increase in binding"; Table 3, an image, gives 6.1 -> 8.6 uM, an increase'),
  'C01_table_loss_raster': note('A-14 (a02): Table 3 is an image'),
 },
 'doc_13917': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', 'A-33 (a09 e5/p1): the rendered Table 2 gives EC25 4.3 -> 1.4 uM, a 3x decrease well outside the paper own +-20% band, recorded unchanged from the authors gloss "retain the full antiischemic potency" -- and with NO values recorded, so it is invisible downstream. 2 numeric_direction=bad rows'),
  'C02_table_loss_vector': note('A-29 (a09, instrumented): p.6 has 0 embedded images, 1,073 vector drawing objects and 1,102 text characters, and a text search for "4Cl-Ph" or "1.4" returns NOTHING. No text-based extraction can ever recover it; rendering works because it flattens the vectors to pixels'),
  'C01_table_loss_raster': note('A-8 (a04): the paper_note says 21 of 29 pairs lost value_after and a04 reports all 21 recoverable by rendering'),
 },
 'doc_121876': {
  'C02_table_loss_vector': note('A-23 (a06): apcin Table 1 is a pure VECTOR table with zero embedded images, yet the packet dropped it -- "for a reason that is not rasterisation". The second confirmed vector case, and the one that proves an OCR pass alone closes only half the table problem'),
  'C05_direction_flattened': adj('numeric_direction', 'bad', 'A-33 (a09 e2/p0): unchanged on both endpoints, declared as "cell viability IC50 ... uM", where the rendered Table 1 shows 52%@300 / 40%@300 for one compound and NA for the other -- neither compound has an IC50 at all, so the endpoint and the unit do not exist for this pair, and the table shows a LOSS, not no change'),
  'C03_unit_1000x': adj('numeric_units', 'bad', '1 numeric_units=bad row'),
  'C07_product_contradicted': note('F-R27 (x07): 6, 6a and 6b are three DIFFERENT compounds and 6 is NOT the parent of 6a/6b -- reading it that way inverts the design history. ambiguous_labels and repair.flags are both EMPTY for that paper, so nothing marks the trap'),
 },
 'doc_72701': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', 'A-35 (a07 e2/p9): unchanged where the rendered Table 1 gives 38.90 -> 16.64 nM, a 2.3x improvement'),
  'C01_table_loss_raster': note('F-R29 (x07): the whole 39-compound four-kinase matrix lost; 25 of 35 pairs carry a direction read off a prose adjective with no number on either side'),
  'C11_ordered_mapping': note('F-R19 (x09): the "respectively" list maps three ENDPOINTS to three values ("DDR2, Bcr-Abl, and c-Kit were 101.4, 355, and over 10000 nM"), not compounds to substituents. The warning was RIGHT, and an extractor reading rule 8c literally dismisses it as a false positive'),
  'C15_quote_swallows_furniture': note('F-R16 (x09): four quotes ran through a page break into footnotes -- verbatim, checker-clean, and found only by printing quote lengths by hand'),
 },
 'doc_57816': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', 'A-35 (a07 e15/p0): anchored to "potency" rather than to the number'),
  'C01_table_loss_raster': note('A-1 (a00): 18 absent tables, plausibly the same raster class'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '1 extra_change row'),
 },
 'doc_45103': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', '1 numeric_direction=bad row'),
  'C01_table_loss_raster': note('F-R8 (x08): caption-only table loss with NO FLAG AT ALL -- the silent case, against doc_57829 where table_selection at least printed a (wrong) 100% coverage over a zero denominator'),
 },
 'doc_122084': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', '1 numeric_direction=bad row'),
 },
 'doc_16342': {
  'C05_direction_flattened': adj('numeric_direction', 'bad', '1 numeric_direction=bad row'),
  'C01_table_loss_raster': note('A-1/A-8/A-14: Tables 1-4 are images. Confirmed independently by a00, a04 and a02, and recovered by all three at 170-400 dpi'),
  'C07_product_contradicted': adj('identity_product', 'contradicted', '2 identity_product=contradicted rows'),
  'C08_stereo_fault': note('A-4 (a00): oximes 62/64 are an E/Z mixture (NMR doubled ~70:30) and the mapped SMILES asserts one geometry the paper never assigns and often explicitly denies'),
  'C16_source_conflict': adj('identity_product', 'source_conflict', 'A-18 (a02): 28 is thieno[2,3-d] in the Results and [2,3-b] in the Scheme and Experimental; 1 source_conflict row'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '2 extra_change rows'),
 },
 'doc_17246': {
  'C06_wrong_parent_values': adj('numeric_values', 'bad', 'A-2/A-22 (a00 AND a05, independently, e0/p14): values_before are compound 1 Table 6 values (breast 3.5, melanoma 7) while the recorded parent is 14, whose own Table 1 values are 0.7 and 6 -- BREAST WRONG BY 5x. The record pair_note says "The parent here is 14, not 1" while its outcome_note explains the values as compound 1 -- carried over from the 13 sibling pairs whose parent IS 1. Direction survives by coincidence. The silently-wrong class: a plausible number attached to the wrong molecule'),
  'C07_product_contradicted': adj('identity_product', 'contradicted', 'A-35 (a07 e2/p2), a01 (e2/p4) and a05 (e1/p2) -- THREE different pairs of this one paper: acetoxy encoded as acetyl, two oxygens short. 3 identity_product=contradicted rows'),
  'C08_stereo_fault': note('A-4 (a00): the hydrazone geometry is asserted by the mapping and the paper does not assign it'),
  'C14_formula_line_unreliable': note('A-27 (a05): the trivial name says diacetyl, everything else says diacetoxy'),
  'C01_table_loss_raster': note('F-R35 (x06): the repaired objects for Tables 1 and 2 dropped EVERY IC50 column; 23 pairs survive only in tables_original or the paper_text table blocks'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '2 extra_change rows'),
 },
 'doc_16893': {
  'C10_attribution_episode_wide': adj('attribution', 'incorrect', 'A-22: SIX auditors (a00, a01, a02, a05, a06, a07) across pairs p8, p9, p11, p17, p19, p23 -- e4 source_remove = reported where the authors made the Zn complexes THEMSELVES and only the motivation is borrowed, which hypothesis_role = prior_knowledge_applied already carries. 10 attribution=incorrect rows. a00 notes it reproduces across an independent second reading, so it is a contract-comprehension failure on rule 9e, not a slip -- the strongest case in the audit for a worked example'),
  'C07_product_contradicted': adj('identity_product', 'contradicted', 'A-2/A-22 (a00 AND a05, both by exact formula arithmetic, e3/p37): the mapped product esterifies the ring oxygen directly and drops both -OCH2CH2- spacers; mapped = C28H31N7O14S4 against DTPA+2R-2H2O = C32H39N7O16S4, and the mapped formula is exactly DTPA+2Q-2H2O for Chart 3 6-hydroxy analogue. The record "5R2" is 5Q2. a05 adds the mechanism: R and Q differ only by an ethyleneoxy, so a core-match resolver makes exactly this error. 4 identity_product=contradicted rows'),
  'C12_null_edit': exp_('null_edit', '1 byte-identical parent/product pair in the run export; the lead also records a bare [Zn] product on this paper'),
  'C15_quote_swallows_furniture': note('A-7/A-17 (a00, a02): the objective_quote dumps the IOP and ocular-distribution tables mid-sentence, with a page header inside one span'),
 },
 'doc_8136': {
  'C12_null_edit': adj('structural_consistency', 'no_change', 'A-32 (a09 e5/p3): parent_smiles == product_smiles byte-identical (CCCN1CCOC2c3cc(OC)ccc3CC[C@H]21) carrying a 4.3x dopamine-binding loss across a NULL EDIT -- Table I distinguishes VI-11 as the racemate from VI-14 as the (-)-enantiomer. Also a01 e5/p0 and a07 e7/p0. 3 structural_consistency=no_change rows and 6 byte-identical pairs in the export, the largest count of any paper'),
  'C08_stereo_fault': note('A-15 (a02 e6/p4): only one of two ring-fusion centres is defined, so the SMILES cannot distinguish VI-13 from VI-14, VII-15 from VII-16 ((+)/(-)-PHNO), or trans from cis VI-17 -- four separately assayed compounds collapse onto two strings'),
  'C07_product_contradicted': adj('identity_product', 'contradicted', '2 identity_product=contradicted rows'),
  'C16_source_conflict': note('A-32: episode_id doc_8136__ep4 against pair_uid doc_8136/e5/* -- an ID integrity fault found by two auditors; a join on episode number silently mismatches'),
 },
 'doc_47097': {
  'C12_null_edit': adj('structural_consistency', 'no_change', 'A-32 (a01 e1/p1): byte-identical parent/product. 1 no_change row and 3 byte-identical pairs in the export'),
  'C07_product_contradicted': adj('identity_product', 'contradicted', '1 identity_product=contradicted row'),
  'C16_source_conflict': note('A-18 (a02): "3,5-" printed twice where Table 1 says 3,4-. A-5 (a00): pair_basis applied inconsistently WITHIN one submission -- stated_series on 13->16 and systematic on 13->23, "same table, same stated parent, same shape of prose sentence"'),
 },
 'doc_83963': {
  'C12_null_edit': adj('structural_consistency', 'no_change', 'A-4 (a00 e3/p5): a chiral-resolution pair with parent_smiles == product_smiles byte-for-byte and a NON-ZERO delta -- "the model sees identical input and output". 1 no_change row and 2 byte-identical pairs in the export'),
  'C08_stereo_fault': note('A-4 (a00): resolution pairs need stereo-aware mapping or exclusion -- the identity layer drops the stereocentre that IS the entire edit'),
  'C05_direction_flattened': note('F-R23 (x03): 5 pairs with NO outcome, because the tables holding every value were lost while the prose states directions explicitly. The complementary failure to a flattened direction, from the same missing enum value'),
 },
 'doc_110994': {
  'C08_stereo_fault': note('A-15 (a02 e2/p0): parent 12 recorded as (S); the paper says "racemic compound 12", Table 2 draws no stereobond (a02 checked at 900 dpi) and the BOUND enantiomer is (R). A single enantiomer asserted for a racemate, and the wrong hand'),
  'C01_table_loss_raster': note('F-R43 (x17): BOTH SAR tables lost (image tables) while Tables 3-5, which carry one compound ADME/PK, survived -- "the reverse of what extraction needs". 4 of 10 compounds have no number anywhere. The repair survival rate is anti-correlated with a table value to this corpus, systematically'),
  'C16_source_conflict': note('F-R40 (x17): POC assay conditions change mid-paper (3 h / 5 uM -> 15 min / 3 uM) so compound 8 carries two non-comparable values, and assay conditions are not a field'),
 },
 'doc_76467': {
  'C09_constructed_quote': note('A-26 (a06): a CONSTRUCTED change_quote -- "Table 1, compd/R columns: 43, R = H; 64, R = 4-NHSO2Me" -- on which rule 5 cannot be checked AT ALL. a06: "a paid extractor can fabricate here with no detection." The single most important external-readiness finding in the audit'),
  'C08_stereo_fault': note('A-4 (a00): the 5-arylidenes, where the authors say "observe E- and Z- isomers separately", are mapped with one geometry asserted'),
  'C17_extra_change': note('A-13 (a04 e2/p37): different_modification -- the recorded reasoning is about an ester->amide isostere, the pair is a lactam RING EXPANSION, and the record admits it in pair_note yet still attaches all three reasoning levels'),
 },
 'doc_17443': {
  'C09_constructed_quote': note('A-26 (a06): a constructed change_quote of the same shape as doc_76467 -- a table-derived pair given a manufactured quote instead of the raw cell text'),
  'C11_ordered_mapping': note('F-R37 (x06): one sentence maps "both compounds 7 and 28" onto ELEVEN numbers in parentheses. Reading by order gets 5 of 11 parents wrong -- the isovaleryl pair is printed in reverse, one single compound belongs to the second parent, and "(compounds 42, 43)" is two isomers of ONE compound rather than a two-parent pair. Table 1 sequence column settles every case, and the 2-vs-11 count mismatch is the first signal that order cannot be the mechanism, which is exactly what order_counts is for'),
  'C15_quote_swallows_furniture': note('F-R36 (x06): paper_text splices ALL 48 rows of Table 1 into the middle of a reasoning sentence; rule 5 and the checker are both satisfied because the junk genuinely sits at that offset'),
  'C03_unit_1000x': sub('6 unit_suspect outcome rows, carrying exactly the flag fix 2 must propagate'),
  'C16_source_conflict': note('A-18 (a02): 51 regiochemistry -- Tables and Results say piperidine-2-carbonyl, the Experimental synthesis and NMR say isonipecotyl (4-carbonyl), and MS cannot discriminate'),
 },
 'doc_129713': {
  'C11_ordered_mapping': note('A-5 (a00): the "respectively" list is printed in an order THE STRUCTURES REFUTE. The extractor rejected the printed order and mapped by fluorine count, and Table 1 drawn R groups plus the Experimental names PROVE THE EXTRACTOR RIGHT AND THE PAPER WRONG. a00: "Keep the rule; it is catching exactly what it was written for"'),
  'C01_table_loss_raster': note('A-1 (a00): Table 1 is an image with no text layer, read off the page rendered at 250 dpi'),
 },
 'doc_76255': {
  'C10_attribution_episode_wide': adj('attribution', 'incorrect', 'A-13 (a04 e3/p7): source_remove = reported where the work is the authors own. 1 attribution=incorrect row -- the ONLY confirmed instance outside doc_16893 in the audited 200, which is why this paper is in the cohort at all'),
  'C11_ordered_mapping': note('A-12 (a04 e3/p7): deliberately REVERSES the paper printed "52 vs 53" order to follow the named change and declares the reversal in episode_note. a04: "That one is correct, not a fault; if a checker flags it, the checker is wrong." This is the CONTROL case for C11 -- a fix that turns it into an error is a regression'),
  'C01_table_loss_raster': note('A-8 (a04): one of the 8 of 15 papers whose tables render from the PDF'),
 },
 'doc_10058': {
  'C13_salt_stoichiometry': note('lead-confirmed salt-form stoichiometry fault'),
  'C05_direction_flattened': note('F-R13 (x18): compound 39 5-HT1A cell destroyed, so every available value is a fabrication and unchanged would read downstream as a measurement. The outcome was DROPPED -- the enum has no direction_unknown. One of the three INCOMPATIBLE conventions three extractors invented for the same situation (F-R30), so the corpus already contains three readings of it'),
  'C01_table_loss_raster': note('F-R14 (x18): Table II/III R1 column is ditto marks (cc, oc, <x, cEC) with numeric columns de-interleaved and the running head spliced in; cost 2 pairs'),
  'C03_unit_1000x': sub('1 unit_suspect outcome row'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '1 extra_change row'),
 },
 'doc_129458': {
  'C14_formula_line_unreliable': note('A-35 (a07) and A-7 (a00): the SAME formula C29H27N5O6 printed for FIVE different compounds 10j-10n with five different masses, copy-pasted from 10j where that formula is 541 and not 555. The printed MASSES match the recorded structures to +-0.01 in every case checked, so formula-vs-mass validates and formula-vs-SMILES does not. Bears directly on the correction layer formula channel'),
  'C15_quote_swallows_furniture': note('A-16 (a02): outcome language inside change_quote -- the rule 9 vs rule 2 conflict, where the only compound-naming sentence is a results sentence'),
 },
 'doc_52754': {
  'C14_formula_line_unreliable': note('A-27 (a05): 5d Anal. formula is not the named compound, though the found percentages are. The second confirmed instance of this class'),
 },
 'doc_113700': {
  'C01_table_loss_raster': note('F-R24 (x03) and A-14 (a02): all three SAR tables gone -- the objects at those indices contain NO DATA AT ALL, just running prose from the facing column plus the publisher download WATERMARK AS DATA CELLS. 62 of 75 labels unattached; the whole paper yields THREE numbers attachable to a compound. The worst single table loss reported in the run'),
  'C11_ordered_mapping': note('A-19 (a02, verified at CODEPOINT level in the PDF) and F-R20: compound ranges printed with U+2212 MINUS, "(5m-5p)". 2 pairs lost; the checker separator class is hyphen / en dash / letter e with no U+2212, so the remedy the checker itself suggests is blocked by the same bug'),
  'C05_direction_flattened': note('F-R23 (x03): 28 null-valued outcomes on this one paper, decided by a rule the extractor invented because the contract has none -- "the single largest unwritten rule discovered in the run"'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '1 extra_change row'),
 },
 'doc_126343': {
  'C01_table_loss_raster': note('F-R3 (x05): three of four SAR tables have NO data rows in BOTH tables and tables_original, and the object labelled "table 3" duplicates Table 4 rows. 9 conversions lost outright (20a-i tie to parents only via "the corresponding targeting compounds") and ~34 pairs recorded with no substituent and no value'),
  'C16_source_conflict': note('F-R6 (x05): the paper mislabels the 7-CH3 compound "25c" where Table 4 says 25b, and gives 25g as 248.2 nM against the table 348.2 -- correctly flagged rather than silently reconciled'),
 },
 'doc_98458': {
  'C01_table_loss_raster': note('F-R29 (x07): all four data tables reduced to footnotes'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '1 extra_change row'),
 },
 'doc_104130': {
  'C01_table_loss_raster': note('F-R29 (x07): both tables rebuilt with R-group columns but NO VALUE COLUMN AT ALL; 4 further pairs lost to compound 9 absence from compound_labels'),
  'C16_source_conflict': note('1 faithfulness=overstated row'),
 },
 'doc_66602': {
  'C11_ordered_mapping': note('F-R1/F-R20 (x05, confirmed independently by x03 and verified in the checker source at F-R49): compound ranges printed with U+2212, and FOUR spurious rule-2 errors fired on pairs that were READ CORRECTLY. Range ENDPOINTS pass as bare tokens while MIDDLE members are rejected, so the checker own suggested remedy cannot work and an extractor following the error message fails again'),
  'C15_quote_swallows_furniture': note('F-R1: the first-attempt failure was resolved exactly as the contract prescribes -- a second verbatim span from the Experimental IUPAC headings, corroborated compound by compound. This paper therefore also tests that the fix does not break the contract working remedy'),
 },
 'doc_14086': {
  'C08_stereo_fault': note('F-R56 (x15) and A-8 (a04): the labels carry real R/S descriptors and alpha prints as capital R, so "9R" means 9-alpha. In doc_14086 a genuine CIP R and an alpha-printed-as-R occur IN THE SAME STRING. x18 predicted exactly this case (F-R11) and x15 hit it on a different paper. The corruption does not look like corruption; it looks like chemistry, and it is checker-clean'),
  'C01_table_loss_raster': note('A-8 (a04): a hand-rebuilt truncated table. F-R55 (x15) names doc_14086 as the intact-table CONTROL against doc_116311 -- same kind of paper, 64 pairs against 3, "the difference is purely table reconstruction"'),
 },
 'doc_128818': {
  'C03_unit_1000x': note('A-3 (a00): Fig. 3 gives AV-2 hBACE-1 IC50 = 254 uM while section 2.3.4 of the SAME PAPER says "(IC50: 0.254 uM)". A text-only extractor takes the prose and is 1000x off; this record escaped only because it recorded no outcome. The 1000x fault is in the PUBLISHED LITERATURE here, not in our pipeline, which is exactly why unit_suspect must survive to the consumer rather than be treated as noise'),
  'C07_product_contradicted': adj('identity_parent', 'contradicted', 'A-13 (a02 e0/p12): an undeclared 2-phenyl deletion and 6,7-dimethoxy addition; 1 identity_parent=contradicted row'),
  'C01_table_loss_raster': note('A-13/A-29: AV-2 structure AND its three IC50 values exist only in Fig. 3, which the packet dropped. Design-strategy FIGURES carry lead-compound data, not only tables'),
  'C09_constructed_quote': note('F-R25 (x04): every compound mention in the SAR prose carries its IC50 inline, so all 28 change_quotes contain one. x04 complied with the contract on doc_13917 by mangling quotes and did not here, so doc_13917 pair_basis is systematically more conservative than doc_128818 -- a within-extractor inconsistency manufactured entirely by the contract/checker gap'),
  'C17_extra_change': adj('structural_consistency', 'extra_change', '2 extra_change rows'),
 },
 'doc_83263': {
  'C13_salt_stoichiometry': note('A-7 (a00): compound 15 is a free base in the body and a hydrochloride in the Experimental title of the SAME paper, and the mapping carries .Cl on the product but not the parent of the same pair. The second confirmed instance of this class'),
  'C11_ordered_mapping': note('F-R20 (x03): 3 pairs lost to U+2212 ranges ("compounds 14-16 vs 19-21")'),
  'C16_source_conflict': adj('identity_product', 'source_conflict', 'A-7 (a00): the record calls a 6-position reading "an inference, not something the table states" when the Experimental names settle it outright (15 = 6-methoxy, 16 = 5-methoxy); 1 source_conflict row'),
 },
}


# Papers the lead named that the ledger places, plus two disclosed additions.
LEAD_CANDIDATES = {
    'doc_98319', 'doc_73823', 'doc_45103', 'doc_13917', 'doc_72701', 'doc_57816', 'doc_122084',
    'doc_16342', 'doc_97455', 'doc_121876', 'doc_124288', 'doc_60171', 'doc_129493', 'doc_17246',
    'doc_16893', 'doc_8136', 'doc_47097', 'doc_13344', 'doc_110994', 'doc_76467', 'doc_17443',
    'doc_10058', 'doc_129458', 'doc_113700', 'doc_126343', 'doc_52902', 'doc_52754', 'doc_83963',
    'doc_98458', 'doc_104130', 'doc_66602', 'doc_14086', 'doc_128818',
}
DISCLOSED_ADDITIONS = {
    'doc_129713': 'ordered-mapping: the only case where the printed order was REFUTED BY THE '
                  'STRUCTURES and the extractor was proved right against the paper (A-5). Without '
                  'it C11 has no case in which the correct handling is the non-obvious one.',
    'doc_76255': 'episode-wide attribution: the ONLY attribution=incorrect paper in the audited '
                 '200 other than doc_16893 (A-13). Without it C10 is tested on one paper, and the '
                 'lead\'s instruction is that no fix is tested only once.',
    'doc_83263': 'salt-form stoichiometry: the second confirmed instance (A-7), without which C13 '
                 'rests on doc_10058 alone.',
}
AFFECTED_POOL = sorted(LEAD_CANDIDATES | set(DISCLOSED_ADDITIONS))


# =========================================================================================
# helpers -- every one of them refuses to be silent
# =========================================================================================
class PrepError(RuntimeError):
    pass


def P(*parts):
    return os.path.join(ROOT, *parts)


def doc_id(x):
    """Normalise ANY spelling of a document id to `doc_<n>`, exactly once prefixed.

    FIX-3 defect 1: the v9.3 key spells `doc_36854`, v9.2 spells `36854`, and a loop building
    `'doc_%s.json' % doc_num` produced `doc_doc_36854.json`, swept 0 of 100 papers and exited 0.
    """
    s = str(x).strip()
    while s.startswith('doc_'):
        s = s[4:]
    if not s.isdigit():
        raise PrepError('not a document id: %r' % (x,))
    out = 'doc_' + s
    if not DOC_RE.match(out):
        raise PrepError('normalisation produced a bad id: %r -> %r' % (x, out))
    return out


def must_read(path, what):
    full = P(path)
    if not os.path.exists(full):
        raise PrepError('%s is missing: %s -- this stage cannot reach its input and will not '
                        'continue with a partial result' % (what, full))
    return full


def swept(n, what, expect_min=1):
    """A sweep that reaches fewer rows than it must is an ERROR, never a result (F-R31, FIX-3)."""
    if n < expect_min:
        raise PrepError('swept %d %s, expected at least %d -- refusing to report a partial sweep'
                        % (n, what, expect_min))
    return n


def ratio(num, den, what):
    """A-24/F-R8: a zero denominator printed as a rate is the absent-becomes-a-pass defect."""
    if den == 0:
        raise PrepError('zero denominator for %s -- a ratio over nothing is not a number' % what)
    return num / den


def sha256_file(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def write_json(rel, obj):
    full = P(rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'w') as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
    if os.path.getsize(full) == 0:
        raise PrepError('wrote an empty file: %s' % full)
    return full


def write_text(rel, text):
    full = P(rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'w') as fh:
        fh.write(text)
    if os.path.getsize(full) == 0:
        raise PrepError('wrote an empty file: %s' % full)
    return full


# =========================================================================================
# stage 1 -- the affected 25
# =========================================================================================
def load_audit_rows():
    rows = list(csv.DictReader(open(must_read(AUDIT_CSV, 'the 200-pair audit table'))))
    swept(len(rows), 'audit adjudication rows', 200)
    return rows


def verify_ledger(audit_rows):
    """Prove every machine-checkable ledger claim against the data. A mismatch is a BUILD ERROR.

    The ledger is prose a human wrote from findings logs; the adjudication table, the export and
    the submissions are data. Where the two can be compared they MUST agree, or the ledger is
    wrong and the cohort built from it is wrong. Narrative claims are counted and reported as
    narrative -- never silently promoted to the same standing as an adjudicated row.
    """
    by_paper = collections.defaultdict(list)
    for r in audit_rows:
        by_paper[doc_id(r['paper_id'])].append(r)

    pairs = list(csv.DictReader(open(must_read(RUN_EXPORT, 'the v9.3 run export'))))
    swept(len(pairs), 'exported pairs', 3000)
    null_edits = collections.Counter()
    order_pairs = collections.Counter()
    for r in pairs:
        pid = doc_id(r['paper_id'])
        if r['parent_smiles'] and r['parent_smiles'] == r['product_smiles']:
            null_edits[pid] += 1
        if (r['assignment_by_order'] or '').lower() in ('true', '1', 'yes'):
            order_pairs[pid] += 1

    unit_flags = collections.Counter()
    nsub = 0
    for f in glob.glob(P(RUN_SUBS_GLOB)):
        if f.endswith('.meta.json') or 'NOT_INDEPENDENT' in f:
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        nsub += 1
        pid = doc_id(os.path.basename(f)[:-5].replace('dup__', ''))
        stack = [d]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if o.get('unit_suspect'):
                    unit_flags[pid] += 1
                stack += list(o.values())
            elif isinstance(o, list):
                stack += o
    swept(nsub, 'run submissions', 100)

    problems, verified = [], {}
    counts = collections.Counter()
    for paper, classes in LEDGER.items():
        paper = doc_id(paper)
        if paper not in FAULT_CLASSES and paper not in LEDGER:
            raise PrepError('impossible')
        for cls, ev in classes.items():
            if cls not in FAULT_CLASSES:
                problems.append('%s cites unknown class %s' % (paper, cls))
                continue
            key = '%s/%s' % (paper, cls)
            counts[ev['kind']] += 1
            if ev['kind'] == 'adjudicated':
                n = sum(1 for r in by_paper.get(paper, []) if r[ev['col']] == ev['val'])
                verified[key] = dict(kind=ev['kind'], measured=n,
                                     check='%s == %s' % (ev['col'], ev['val']))
                if n == 0:
                    problems.append('%s claims %s as ADJUDICATED but has 0 rows with %s=%s'
                                    % (paper, cls, ev['col'], ev['val']))
            elif ev['kind'] == 'export':
                n = {'null_edit': null_edits, 'assignment_by_order': order_pairs}[ev['what']][paper]
                verified[key] = dict(kind=ev['kind'], measured=n, check=ev['what'])
                if n == 0:
                    problems.append('%s claims %s from the export but the export shows 0 %s'
                                    % (paper, cls, ev['what']))
            elif ev['kind'] == 'submission_flag':
                n = unit_flags[paper]
                verified[key] = dict(kind=ev['kind'], measured=n, check='unit_suspect outcomes')
                if n == 0:
                    problems.append('%s claims %s from a submission flag but carries 0 '
                                    'unit_suspect outcomes' % (paper, cls))
            elif ev['kind'] == 'narrative':
                verified[key] = dict(kind=ev['kind'], measured=None,
                                     check='findings log, not machine-checkable')
            else:
                problems.append('%s/%s has an unknown evidence kind %r' % (paper, cls, ev['kind']))
    if problems:
        raise PrepError('LEDGER DOES NOT MATCH THE DATA:\n  ' + '\n  '.join(problems))
    return verified, dict(counts)


def select_affected(n_target=N_PER_COHORT):
    """Deterministic greedy set-cover: cover every required class twice where two cases exist.

    No randomness. Ties break on (more classes, more audited rows, doc_id) so the selection is
    a function of the ledger alone and re-running cannot change it.
    """
    audit_rows = load_audit_rows()
    rows_per_paper = collections.Counter(doc_id(r['paper_id']) for r in audit_rows)

    pool = {p: set(LEDGER[p]) for p in AFFECTED_POOL}
    available = collections.Counter()
    for p, cs in pool.items():
        for c in cs:
            available[c] += 1

    # target coverage: 2 for required classes, capped by what the corpus actually demonstrates
    target = {}
    for c, spec in FAULT_CLASSES.items():
        want = 2 if spec['required'] else 1
        target[c] = min(want, available[c])
        if spec['required'] and available[c] == 0:
            raise PrepError('required fault class %s has no demonstrated case in the ledger' % c)

    chosen, cover = [], collections.Counter()

    def deficit(cands):
        return sum(max(0, target[c] - cover[c]) for c in cands)

    while len(chosen) < n_target:
        best = None
        for p in sorted(pool):
            if p in chosen:
                continue
            key = (deficit(pool[p]), len(pool[p]), rows_per_paper.get(p, 0), p)
            if best is None or key > best[0]:
                best = (key, p)
        if best is None:
            raise PrepError('affected pool exhausted at %d papers, wanted %d'
                            % (len(chosen), n_target))
        chosen.append(best[1])
        cover.update(pool[best[1]])

    chosen = sorted(chosen)
    shortfall = {c: target[c] - cover[c] for c in target if cover[c] < target[c]}
    if shortfall:
        raise PrepError('selection did not reach target coverage: %s' % shortfall)
    singly = sorted(c for c in FAULT_CLASSES if cover[c] == 1)
    return chosen, cover, available, target, singly, rows_per_paper


# =========================================================================================
# stage 2 -- the fresh 25
# =========================================================================================
def pdf_doi(path):
    stem = os.path.basename(path).split('__')[0]
    return stem.replace('_', '/', 1).lower()


def build_fresh_pool(exclude_ids):
    """Rebuild the v9.3 fresh-cohort eligibility pool, reproducibly, and draw 25 from it.

    The recorded v9.3 procedure (data/v9_repr100/V93_COHORTS.json["design"]) is:
        DOI in ChEMBL 36, PDF on disk, 8 <= distinct compound_keys <= 600, pilot papers
        excluded, DOIs deduped across pdf subdirectories, 5 compound-count quintiles.
    `n_compounds` is NOT the universe CSV's column -- that disagrees with the recorded cohort
    on 20 of 50 papers. It is COUNT(DISTINCT compound_records.compound_key) per ChEMBL doc_id,
    which reproduces all 50 recorded values exactly and all 50 doc_ids.
    """
    pdfs = sorted(glob.glob(PDF_POOL_GLOB))
    swept(len(pdfs), 'PDFs in the paper_extract pools', 10000)

    doi_to_pdf, dupes = {}, 0
    for p in pdfs:                       # sorted => first pool wins, deterministically
        d = pdf_doi(p)
        if d in doi_to_pdf:
            dupes += 1
            continue
        doi_to_pdf[d] = p

    con = sqlite3.connect('file:%s?mode=ro' % must_read(CHEMBL_DB, 'ChEMBL 36'), uri=True)
    con.execute('CREATE TEMP TABLE _doi(doi TEXT PRIMARY KEY)')
    con.executemany('INSERT OR IGNORE INTO _doi VALUES(?)', [(d,) for d in doi_to_pdf])
    rows = list(con.execute(
        'SELECT lower(d.doi), d.doc_id, COUNT(DISTINCT cr.compound_key) '
        'FROM docs d JOIN _doi ON _doi.doi = lower(d.doi) '
        'JOIN compound_records cr ON cr.doc_id = d.doc_id GROUP BY d.doc_id'))
    swept(len(rows), 'pool DOIs joined to ChEMBL 36', 10000)

    universe = {r['doc_id']: r for r in csv.DictReader(
        open(must_read(UNIVERSE_CSV, 'the intent-ranked paper universe')))}

    pool = []
    for doi, did, ncomp in rows:
        if not (MIN_COMPOUNDS <= ncomp <= MAX_COMPOUNDS):
            continue
        pid = doc_id(did)
        if pid in exclude_ids:
            continue
        u = universe.get(str(did), {})
        pool.append(dict(paper_id=pid, doi=doi, pdf=doi_to_pdf[doi], n_compounds=ncomp,
                         journal=u.get('journal', ''), year=u.get('year', ''),
                         rank_new=int(u['rank_new']) if u.get('rank_new') else None,
                         title=u.get('title', '')))
    swept(len(pool), 'eligible unread papers', 1000)

    pool.sort(key=lambda r: (r['n_compounds'], r['paper_id']))
    cuts = [pool[int(round(q * len(pool) / 5.0))]['n_compounds'] for q in (1, 2, 3, 4)]
    bands = collections.defaultdict(list)
    for r in pool:
        q = 1 + sum(1 for c in cuts if r['n_compounds'] > c)
        r['quintile'] = q
        bands[q].append(r)

    rnd = random.Random(SEED_FRESH)
    picked = []
    per = N_PER_COHORT // 5
    for q in (1, 2, 3, 4, 5):
        band = sorted(bands[q], key=lambda r: r['paper_id'])
        if len(band) < per:
            raise PrepError('quintile %d holds only %d papers, need %d' % (q, len(band), per))
        rnd.shuffle(band)
        picked += band[:per]
    if len(picked) != N_PER_COHORT:
        raise PrepError('fresh draw produced %d papers, expected %d' % (len(picked), N_PER_COHORT))

    design = dict(
        seed=SEED_FRESH,
        pdf_files=len(pdfs), duplicate_dois_dropped=dupes, distinct_dois=len(doi_to_pdf),
        joined_to_chembl36=len(rows),
        eligible_after_exclusions=len(pool), excluded_prior_papers=len(exclude_ids),
        quintile_cut_points=cuts,
        quintile_medians=[int(sorted(r['n_compounds'] for r in bands[q])[len(bands[q]) // 2])
                          for q in (1, 2, 3, 4, 5)],
        v93_fresh_quintile_medians=V93_FRESH_QUINTILE_MEDIANS,
        v93_fresh_pool_size_recorded=V93_FRESH_POOL_SIZE_RECORDED,
        pool_size_reconstructed_before_exclusions=len(rows),
    )
    return sorted(picked, key=lambda r: r['paper_id']), pool, design


def prior_paper_ids():
    ids, per_dir = set(), {}
    for d in PRIOR_TASK_DIRS:
        full = must_read(d, 'prior task directory %s' % d)
        found = set()
        for f in glob.glob(os.path.join(full, '*.json')):
            base = os.path.basename(f).split('.')[0]
            if base.startswith('doc_') and base[4:].isdigit():
                found.add(doc_id(base))
        swept(len(found), 'papers in %s' % d, 1)
        per_dir[d] = len(found)
        ids |= found
    return ids, per_dir


# =========================================================================================
# stage 3 -- the per-paper reference baseline
# =========================================================================================
def reference_baseline(papers):
    """Per-paper reference values the confirmation run is compared against, BY PAPER.

    Amendment 6 already fixes the paired unit as the PAPER, not the matched pair: keying on
    matched pairs would measure only the pairs the patch does not change. This function
    therefore produces per-PAPER aggregates and no pair-level join.
    """
    pairs = list(csv.DictReader(open(must_read(RUN_EXPORT, 'the v9.3 run export'))))
    swept(len(pairs), 'exported pairs', 3000)

    audit = collections.defaultdict(collections.Counter)
    for r in load_audit_rows():
        p = doc_id(r['paper_id'])
        audit[p]['audited_pairs'] += 1
        for col, val, key in (('numeric_direction', 'bad', 'direction_bad'),
                              ('numeric_units', 'bad', 'units_bad'),
                              ('numeric_values', 'bad', 'values_bad'),
                              ('identity_product', 'contradicted', 'product_contradicted'),
                              ('identity_parent', 'contradicted', 'parent_contradicted'),
                              ('structural_consistency', 'no_change', 'null_edit'),
                              ('structural_consistency', 'wrong_change', 'wrong_change'),
                              ('structural_consistency', 'extra_change', 'extra_change'),
                              ('attribution', 'incorrect', 'attribution_incorrect')):
            if r[col] == val:
                audit[p][key] += 1

    meta = collections.defaultdict(dict)
    nmeta = 0
    for f in glob.glob(P(RUN_META_GLOB)):
        d = json.load(open(f))
        p = doc_id(os.path.basename(f)[:-10].replace('dup__', ''))
        meta[p].setdefault('readings', []).append(
            dict(first_attempt_passed=bool(d.get('first_attempt_passed')),
                 n_first_attempt_errors=len(d.get('first_attempt_errors') or []),
                 n_attempts=d.get('n_attempts'), time_minutes=d.get('time_minutes')))
        nmeta += 1
    swept(nmeta, 'run meta files', 100)

    by_paper = collections.defaultdict(list)
    for r in pairs:
        by_paper[doc_id(r['paper_id'])].append(r)

    LEVELS = ('objective_text', 'hypothesis_text', 'strategy_text', 'constraints_text')
    out = {}
    for p in papers:
        rs = by_paper.get(p, [])
        rec = dict(n_pairs=len(rs),
                   n_reasoning_bearing=sum(1 for r in rs if int(r['n_levels_populated'] or 0) > 0),
                   n_null_edits=sum(1 for r in rs
                                    if r['parent_smiles'] and r['parent_smiles'] == r['product_smiles']),
                   n_assignment_by_order=sum(1 for r in rs
                                             if (r['assignment_by_order'] or '').lower()
                                             in ('true', '1', 'yes')),
                   audit=dict(audit.get(p, {})),
                   readings=meta.get(p, {}).get('readings', []))
        for f in LEVELS:
            rec['n_' + f] = sum(1 for r in rs if (r[f] or '').strip())
        out[p] = rec

    corpus = dict(
        n_pairs=len(pairs), n_papers=len({doc_id(r['paper_id']) for r in pairs}),
        n_reasoning_bearing=sum(1 for r in pairs if int(r['n_levels_populated'] or 0) > 0),
        mean_levels=round(sum(int(r['n_levels_populated'] or 0) for r in pairs) / len(pairs), 3),
        level_rates={f: round(100 * ratio(sum(1 for r in pairs if (r[f] or '').strip()),
                                          len(pairs), f), 1) for f in LEVELS},
        n_null_edits=sum(1 for r in pairs
                         if r['parent_smiles'] and r['parent_smiles'] == r['product_smiles']),
    )
    return out, corpus


def first_attempt_baseline():
    passed = total = 0
    cls_only = mixed = other = 0
    for f in glob.glob(P(RUN_META_GLOB)):
        d = json.load(open(f))
        total += 1
        if d.get('first_attempt_passed'):
            passed += 1
            continue
        cs = set()
        for e in (d.get('first_attempt_errors') or []):
            el = str(e).lower()
            cs.add('rule2' if ('rule 2' in el or 'prose_names_pair' in el) else
                   'rule5' if ('rule 5' in el or 'not found in the paper' in el) else 'other')
        if cs and cs <= {'rule2', 'rule5'}:
            cls_only += 1
        elif cs & {'rule2', 'rule5'}:
            mixed += 1
        else:
            other += 1
    swept(total, 'readings with a meta file', 100)
    return dict(readings=total, first_attempt_passed=passed,
                rate_pct=round(100 * ratio(passed, total, 'first-attempt pass rate'), 1),
                failures=total - passed,
                failures_only_rule2_rule5=cls_only, failures_mixed=mixed,
                failures_unrelated=other,
                ceiling_if_checker_false_failures_vanish_pct=round(
                    100 * ratio(passed + cls_only, total, 'ceiling'), 1),
                ceiling_if_mixed_also_clear_pct=round(
                    100 * ratio(passed + cls_only + mixed, total, 'ceiling+'), 1))


# =========================================================================================
# stage 4 -- workspaces
# =========================================================================================
def build_workspaces(affected, fresh, packet_of):
    """12 workspaces x 5 readings = 60 = 50 primaries + 10 duplicates.

    HARD CONSTRAINTS, enforced here and re-asserted in the gate:
      * a paper appears AT MOST ONCE in a workspace, so F-R7's collision cannot be represented
      * a duplicate's two readings sit in two DIFFERENT workspaces
      * every workspace holds papers from BOTH cohorts, so cohort is never confounded with
        extractor -- if one workspace held only affected papers, every difference that workspace
        produced would be inseparable from that extractor's own habits
      * no workspace file names a cohort, a fault class or a duplicate relationship

    A NOTE ON THE FIRST VERSION OF THIS FUNCTION, because the bug is instructive. It interleaved
    the two cohorts (A, F, A, F, ...) and then round-robinned over 12 workspaces. A period-2
    sequence dealt into an EVEN number of hands aliases perfectly: w00 drew five affected papers
    and no fresh ones, w01 the reverse. Every workspace satisfied "5 readings, no repeats" and
    the cohort contrast was fully confounded with the extractor. It is exactly the shape of
    F-R7 -- an assignment that passes every count and still measures the wrong thing -- so the
    cohort balance is now an assertion rather than an emergent property of the dealing order.
    """
    rnd = random.Random(SEED_ASSIGN)
    A, F = sorted(affected), sorted(fresh)
    dup_a, dup_f = A[:], F[:]
    rnd.shuffle(dup_a)
    rnd.shuffle(dup_f)
    duplicates = sorted(dup_a[:N_DUPLICATES_PER_COHORT] + dup_f[:N_DUPLICATES_PER_COHORT])

    ws = ['w%02d' % i for i in range(N_WORKSPACES)]
    holds = {w: [] for w in ws}

    # Deal each cohort round-robin, with the second cohort offset by half the ring, so neither
    # cohort's stride can align with the number of workspaces.
    a = A[:]
    f = F[:]
    rnd.shuffle(a)
    rnd.shuffle(f)
    offset = N_WORKSPACES // 2
    for i, p in enumerate(a):
        holds[ws[i % N_WORKSPACES]].append(p)
    for i, p in enumerate(f):
        holds[ws[(i + offset) % N_WORKSPACES]].append(p)

    cohort = {p: 'affected' for p in A}
    cohort.update({p: 'fresh' for p in F})
    for w in ws:
        kinds = {cohort[p] for p in holds[w]}
        if kinds != {'affected', 'fresh'}:
            raise PrepError('%s holds only %s papers -- cohort would be confounded with '
                            'extractor' % (w, kinds))

    # Duplicates: a bipartite matching, not a greedy rotation. A greedy pass can strand the last
    # duplicate in the one workspace that already holds its primary and then "resolve" it by
    # putting both readings together, which is the defect this run exists not to repeat.
    free = {w: READINGS_PER_WS - len(holds[w]) for w in ws}
    slots = []
    for w in ws:
        slots += [w] * free[w]
    if len(slots) < len(duplicates):
        raise PrepError('only %d free readings for %d duplicates' % (len(slots), len(duplicates)))

    match = {}            # duplicate -> workspace
    taken = collections.Counter()

    def augment(d, seen):
        for w in ws:
            if w in seen or d in holds[w] or taken[w] >= free[w]:
                continue
            seen.add(w)
            holder = next((x for x, y in match.items() if y == w and taken[w] >= free[w]), None)
            if holder is None:
                match[d] = w
                taken[w] += 1
                return True
            if augment(holder, seen):
                match[d] = w
                return True
        return False

    for d in duplicates:
        if not augment(d, set()):
            raise PrepError('no workspace can take the duplicate reading of %s without holding '
                            'its primary -- this is F-R7 and the build refuses it' % d)
    for d, w in match.items():
        holds[w].append(d)

    assignments = {}
    for w in ws:
        if len(holds[w]) != READINGS_PER_WS:
            raise PrepError('%s holds %d readings, expected %d'
                            % (w, len(holds[w]), READINGS_PER_WS))
        if len(set(holds[w])) != len(holds[w]):
            raise PrepError('%s holds the same paper twice: %s' % (w, holds[w]))
        # The packet path must NOT reveal where the packet came from. An affected paper's
        # source is the v9.3 packet set and a fresh paper's is a new build, so a source path in
        # ASSIGNMENT.json would hand every extractor the cohort label this run exists to
        # withhold. Packets are STAGED into the workspace's own in/ under their bare doc id.
        assignments[w] = [dict(paper_id=p, packet='in/%s.json' % p) for p in sorted(holds[w])]
    return assignments, duplicates


# =========================================================================================
# the brief -- ONE file, byte-identical in every workspace
# =========================================================================================
BRIEF = """# v9.3.1 confirmation brief — IDENTICAL FOR EVERY PAPER AND EVERY WORKSPACE

You are one of {nws} independent extractors on the v9.3.1 confirmation run. Your workspace is
`{out}/workspaces/<ID>/`. It holds `in/` (your packets), `out/` (your submissions) and
`ASSIGNMENT.json`.

**Every extractor on this run receives this same brief, byte for byte.** It says nothing about
which papers you have or why. If anything you read anywhere suggests your papers were selected
for a reason, that is not information you have and it must not change how you read them.

## The contract is the specification
Read `experiments/covalentformer/v9_3_1/CONTRACT.md` in full before your first extraction. Where
this brief and the contract differ, **the contract wins** and you should report the discrepancy
in `contract_questions`. Nothing in this brief adds, relaxes or reinterprets a rule.

## Isolation — hard boundaries, not preferences
- Read packets ONLY from your own `in/`. Write ONLY to your own `out/`.
- **Do NOT read any other workspace**, this run's or any earlier round's
  (`data/v9_3_run/workspaces/`, `data/v9_repr100/workspaces/`, `data/v9_3_audit200/auditors/`).
  Several of your papers may have been read before. Seeing an earlier reading destroys the
  comparison this run exists to make.
- **Do NOT read** any file whose name contains `ANSWER_KEY`, `DO_NOT_SHIP`, `QUARANTINE`,
  `COHORT_INDEX`, `verdicts`, `AUDIT_`, `RUN_FINDINGS`, `EVALUATION_CRITERIA`, or anything under
  `data/v9_final_validation/`. These are the measurement's own answer side.
- Do not try to work out whether a paper of yours was read before. It is not knowable from your
  workspace and guessing at it is a way to get the wrong answer confidently.

## Per paper
1. Read the packet. `tables` carries repaired tables; `tables_original` carries the verbatim
   pre-repair versions — **consult `tables_original` whenever a repaired table looks wrong or
   thin**. A table can keep every compound label and lose every number.
2. **If a table you need is absent, reduced to a caption, or reduced to footnotes, RENDER THE
   PAGE before you accept that a value is unavailable.**

       python3 experiments/covalentformer/v9_3_1/page_render.py --diagnose <your_packet.json>
       python3 experiments/covalentformer/v9_3_1/page_render.py --render <pdf> --page <n> --dpi 300

   Two distinct loss mechanisms exist and neither leaves text to repair: a RASTER table (the body
   is an embedded image) and a VECTOR table (the glyphs are drawing objects — a text search for a
   value in the table returns nothing even though you can see it). Rendering reaches both.
   **Render the page; do not trust the PDF's text layer.** In 1990s–2000s ACS PDFs the text layer
   itself prints `=` as `)`, `±` as `(`, α as capital `R` and β as `â`, so `"IC50 ) 20 nM"`,
   `"6.9 ( 0.3"` and `"the R-epimers"` are source artefacts, not packet damage. A genuine CIP `R`
   and an α-printed-as-`R` can occur in the same string.
3. `compound_labels` are ChEMBL-registered labels; `compound_labels_mined` are compounds
   recovered from the paper text below ChEMBL's label floor, usually prose-named design parents.
   **Both are valid for `before`/`after`.**
4. Extract episodes and pairs per the contract. **Every pair requires `pair_basis`.**
5. Quote faithfully. A silently corrected quote is indistinguishable from an invented one
   (rule 5). Quote damaged text as it appears and flag it; never silently repair a quote, and
   never CONSTRUCT a quote — if the evidence is a table cell, give the raw cell text.
   **Check the length of every quote you record.** A quote that runs through a page break can
   swallow a DOI footer, a caption or an entire table block and still be byte-verbatim, and
   nothing downstream will flag it.
6. **The direction of an outcome is anchored to the number.** If the number is not available to
   you — because the table is unreachable and rendering did not recover it — record the direction
   as the contract's not-available value and say so. Do not infer a direction from the authors'
   prose. Where the paper's own stated error or assay noise spans the difference, `unchanged` is
   the correct and honest answer; say which it is.
7. Preserve epistemic strength without stripping substance (rule 9f): keep half-lives, dihedral
   angles and SAR rankings. Do not hedge a claim the authors made firmly and do not firm up one
   they hedged. Attribute removals per rule 9g (`firsthand` / `reported` /
   `reviewer_interpretation`). **Work the authors did themselves is `firsthand` even when the
   motivation for it is borrowed from the literature** — the borrowed motivation is carried by
   `hypothesis_role`, not by `source_remove`.
8. A comparison with no stated reason is **permitted, not required** (rule 10b). Do not invent a
   rationale to make a pair eligible. Roughly a third of valid records carry no reasoning at all;
   that is expected and is not a gap in your work.

## Self-check before you finish each paper
    python3 experiments/covalentformer/v9_3_1/check_my_submission.py <your_out.json> <the_packet.json>
Positional arguments, not flags. **Record whether your FIRST attempt passed**, then fix and
re-run until clean. First-attempt failures are reported separately from final validity and are a
measurement of the contract's clarity, not a mark against you — do not hide them.

## Write to `out/<doc_id>.json`, and also `out/<doc_id>.meta.json` with
`{{"first_attempt_passed": bool, "first_attempt_errors": [...], "n_attempts": int,
  "contract_questions": [...], "packet_defects": [...], "pages_rendered": [...],
  "time_minutes": number}}`

`contract_questions` is for anything the contract left genuinely ambiguous and `packet_defects`
for damage that cost you a pair. Both feed the production decision for paid human extractors, who
will have no one to ask. **An honest "this was unclear" is more valuable to us than a confident
guess.**

## What not to do
Do not optimise for yield. Do not pad episodes. Do not promote a series mention to a design
rationale. If a paper genuinely supports no pairs, submit zero pairs and say why.
"""



FINDINGS = """# v9.3.1 confirmation preparation — findings (workstream G)

Recorded as part of the work that produced them, per the standing audit-log discipline. Defects
found while building are listed whether or not they were fixed here; the ones that are mine are
labelled as mine.

## G-1 — A PACKET'S SOURCE PATH IS A COHORT LABEL (mine, found and fixed here)
The first build wrote the real packet path into `ASSIGNMENT.json`, as the v9.3 run did. An
affected paper's path read `data/v9_3_packets_repaired/tasks/...` and a fresh paper's read a new
directory, so **every extractor could read its own cohort assignment off the file**, which is the
one thing this run must withhold. Packets are now STAGED into each workspace's own `in/` under a
bare `doc_<n>.json`, `ASSIGNMENT.json` carries only `{{paper_id, packet}}` with
`packet == in/<doc_id>.json`, and the gate asserts both. The v9.3 run's `kind: existing|fresh`
field and its `dup__` packet prefix are removed for the same reason.

## G-2 — PERIOD-2 ALIASING IN THE WORKSPACE DEAL (mine, found and fixed here)
Interleaving the two cohorts (A, F, A, F, ...) and dealing round-robin into an EVEN number of
workspaces aliases perfectly: **w00 drew five affected papers and no fresh ones, w01 the
reverse.** Every count assertion passed -- 5 readings, no repeats, 60 total -- and the cohort
contrast was fully confounded with the extractor. This is the same shape as F-R7: an assignment
that satisfies every count and still measures the wrong thing. Fixed by offsetting the second
cohort by half the ring, and the cohort balance is now assertion A3.5 rather than an emergent
property of the dealing order. Reproduced in `tests/test_v9_3_1_confirmation.py`.

## G-3 — THE FIRST FAULT LEDGER OVER-CLAIMED 13 TIMES, AND THE VERIFIER CAUGHT ALL 13 (mine)
The ledger began as prose compiled from the findings logs. Making it executable -- each entry
declaring the column and value that should carry it, checked against
`AUDIT_CONSOLIDATED_200.csv`, the run export and the submissions at build time -- rejected
**13 claims on the first run**: classes asserted on papers whose adjudication rows do not carry
them (e.g. `doc_124288` filed under product-contradicted when its row says `extra_change`, and
`doc_13344` filed under the 1000x fault when it carries 262 `unit_suspect` flags but no
adjudicated `numeric_units = bad`). Every one is now either re-pointed at the column that does
carry it or declared narrative. **113 claims verify: 40 adjudicated, 2 from the export, 3 from
submission flags, 68 narrative.** Narrative claims are weaker evidence and are labelled as such
wherever they are reported; the three classes with no adjudication column at all -- table loss,
constructed quotes, ordered mapping -- are narrative by necessity, which is finding A-24 again.

## G-4 — THE v9.3 FRESH-50 DRAW IS NOT REPRODUCIBLE FROM ANY COMMITTED SCRIPT (deferred)
The procedure survives only as the `design` string inside `data/v9_repr100/V93_COHORTS.json`;
no script in the repository performs it. This build reconstructs it from that description and
reaches **{pool_recon} papers joined to ChEMBL before exclusions against the {pool_recorded}
recorded** -- a residual of {pool_recon} - {pool_recorded} papers, of which 100 are the pilot
cohort both draws exclude. **The remainder is unexplained and no claim of exact replication is
made.** The reconstruction is committed here, so the next draw is reproducible even though this
one cannot be proven identical to the last.

## G-5 — `n_compounds` IN THE UNIVERSE CSV IS NOT THE ELIGIBILITY KEY (deferred, documented)
`data/literature_intent_papers_reranked_full.csv` carries an `n_compounds` column that
**disagrees with the recorded v9.3 fresh cohort on 20 of 50 papers.** The eligibility key is
`COUNT(DISTINCT compound_records.compound_key)` per ChEMBL doc_id, which reproduces all 50
recorded values and all 50 doc_ids exactly. Anyone re-drawing a cohort from the CSV column draws
a DIFFERENT cohort and the two are not comparable. Asserted in the test suite so the query
cannot be "simplified" back to the column.

## G-6 — [RESOLVED 2026-12-20] ALL 50 PACKETS MUST BE REBUILT BY THE FINAL v9.3.1 BUILDER
**Resolved as a blocker: workstream C confirms steps 1-4 of the build plan are correct as
written, step 3 verbatim, and nothing in C's layer blocks this package.** Two required arguments
were missing from my step 3 and are now in it -- `--render-lost`, without which the directives are
written but no PNG is produced, and `--cache-dir`, which is the one that **fails quietly**: the
module default writes into the shared repo cache `data/v9_3_1/render/`, leaving every packet's
`render.path` pointing outside this package. Both now carry gate assertions (A12.3, A12.4) rather
than a sentence in a plan. Step order is asserted too: A12.1 and A12.2 require BOTH a `repair`
block and a `page_evidence` block in the FINAL packet, which only step-3-after-step-2 produces,
since step 2 writes the very directory step 3 annotates. Workstream C further reports that
page_render resolves all 50 `provenance` PDF basenames itself, so step 1's single-directory
staging is needed only for the ChEMBL-side task build; and that it keys off `task_id` /
`source_pdf` and is blind to cohort labels, so it cannot reintroduce G-1. The original reasoning
is kept below, because it is why the rebuild is required at all.

### Why the rebuild is required (original entry)
The patch changes the PACKET LAYER -- workstream C annotates a packet with render directives for
a lost table. Dispatching the affected 25 on their ORIGINAL v9.3 packets would leave the single
highest-value fix untested on the 25 papers chosen to test it: the fix every one of ten auditors
reached independently, and the one upstream of all eight confirmed wrong directions. It would
also make the cohorts distinguishable by packet metadata. **One builder, one run, one
directory**; the build plan and per-paper provenance are in
`PACKET_STAGING_DO_NOT_SHIP.json`. The dispatch gate reports 60 of 60 staged packets absent and
FAILS CLOSED. It does not skip them and it does not pass by absence.

## G-7 — C06 (WRONG-PARENT VALUES) CANNOT BE TESTED TWICE
The audited 200 demonstrate it on exactly one paper, `doc_17246/e0/p14` -- found independently by
a00 and a05, both tracing it to an `outcome_note` copy-pasted from the 13 sibling pairs whose
parent really is compound 1, with breast wrong by 5x. There is no second case to draw. Its
criterion-2 verdict is pre-registered as **`single-instance, not generalisable`** whatever the
confirmation returns. This is a limit of the evidence, not a selection choice: assertion A9.2
fails the build if a class is tested once while two cases exist.

## G-8 — THE AUDIT TABLE CANNOT TELL A REVERSED DIRECTION FROM A FLATTENED ONE
Both are `numeric_direction = bad`. C04 (two outright reversals: doc_60171/e4/p6, doc_124288/e3/p1)
and C05 (six flattenings) are separated only by the narrative cites, and they have different
fixes -- anchoring direction to the number against adding a not-available enum value. **The
confirmation audit instrument should carry the distinction as a value**, or the same conflation
recurs in the next adjudication.

**[ACCEPTED 2026-12-20, and acted on here.]** The lead accepted this and routed it back, since the
criteria document is mine and the conflation would otherwise recur in exactly the run designed to
measure the two fixes. `EVALUATION_CRITERIA.md` section 7 now makes **`direction_fault_mode` a
REQUIRED field** on every record whose direction axis is adverse, with six fixed values --
`reversed`, `flattened`, `manufactured`, `dropped`, `endpoint_absent` and `not_a_fault` -- each
mapped to the fix it bears on, and `not_a_fault` carried explicitly as the control
(doc_76255/e3/p7, the declared deliberate reversal that a fix must not turn into an error). The 15
adverse direction rows of the 200-pair audit are to be re-coded into the field BEFORE the
confirmation is scored, so reference and measurement share one vocabulary; the original
`numeric_direction` token is kept beside it and the mapping is recorded pair by pair, because
re-coding a frozen adjudication is a reinterpretation and not a correction.

## G-9 — THE CHECKER PASS RATE CANNOT BE RESOLVED AT 60 READINGS
Baseline {fa_rate}%, ceiling {fa_ceil}% if every rule-2/rule-5 false failure clears -- an
available effect of about 7.5pp. The 95% interval on {fa_rate}% at n=60 is roughly +-10.7pp, so
the whole effect sits inside the noise and separating it would need several hundred readings per
arm. The pass rate is therefore pre-registered as DESCRIPTIVE, with its error-class breakdown.
What IS decidable at this sample size is the composition: **zero first-attempt failures
attributable to the four verified checker defects** is a clean, countable result, and that is
the registered expectation.

## G-10 — {n_dropped} OF THE LEAD'S CANDIDATES DO NOT FIT IN 25 SLOTS
Selection is a deterministic greedy set-cover on fault-class coverage, not a preference over
papers. Every class each dropped paper carried is covered by at least one SELECTED paper, and the
build FAILS if that is not true. `COHORT_AFFECTED_25.json -> dropped_from_pool` names each
dropped paper, its classes, and exactly which selected papers cover them, so any swap can be made
with full information. Two consequences worth the lead's eye: **doc_73823, one of the two papers
named for the 1,000x unit fault, is not selected** (C03 is carried by six others including
doc_98319, the case confirmed end to end by two auditors); and **doc_129713 is not selected**,
although doc_76255 supplies the same C11 control case -- a deliberate order reversal, correctly
declared, which a fix must not turn into an error.

## G-11 — TWO IDENTICAL BUILDS PRODUCED TWO DIFFERENT FILE HASHES (mine, found and fixed here)
The cohort selection is deterministic and the cohort files were byte-identical across rebuilds,
but `COVERAGE_MATRIX.json` was not: a coverage Counter was built by iterating SETS, whose
insertion order varies with Python's per-process string hash seed. The values never changed, only
the key order -- which is exactly the kind of difference that would later be argued about instead
of the result. Dicts are now emitted in sorted key order and the whole build is verified
byte-identical across two runs.

## G-12 — TABLE LOSS AND DIRECTION ARE NOT INDEPENDENT CLASSES (workstream C's measurement)
C measured that **13 of the 15 adjudicated direction faults sit on a paper whose source table the
loss detector flags**, and that the two it does not flag are true negatives: doc_13344's faults
are in `strategy_text`, not in a lost table. Table loss therefore accounts for every direction
fault it could account for. Two scoring consequences, now registered in criterion 2: C01/C02 and
C04/C05 share ONE mechanism, so a correction arriving via the render step must not be counted
twice in a tally of classes fixed; and doc_13344 is the one direction case the render step should
NOT be expected to fix, so if it clears, the report must say whether the enum or the contract did
it. This sharpens the primary criterion rather than loosening it -- the strongest expected result
is also the least independent one.

## STATE
**PREPARED, NOT DISPATCHED.** No extraction has been run, no agent has been spawned, and none is
authorised. The 50-paper confirmation remains on hold pending the lead's explicit approval, and
the standing constraint on external extraction is untouched.
"""


# =========================================================================================
# the pre-registered evaluation criteria
# =========================================================================================
# -----------------------------------------------------------------------------------------
# AMENDMENTS 10-15 to EVALUATION_CRITERIA.md, and the CONFIRMATION_PROTOCOL.
#
# These are appended AFTER criteria_doc()'s .format() call, deliberately: the criteria template
# is a format string and every literal brace in it would have to be doubled. Appending keeps the
# amendment text byte-for-byte what is published, so a diff of the document is a diff of this
# constant and nothing else.
#
# NOTE FOR ANY LATER EDITOR: EVALUATION_CRITERIA.md and CONFIRMATION_PROTOCOL.md are GENERATED.
# Hand-editing either file is erased by the next build. Gate assertions A13.1-A13.3 fail when the
# on-disk files drift from these constants, so the drift is caught rather than silently lost.
# -----------------------------------------------------------------------------------------
# Sections 0-9 are the original pre-registration and are left verbatim. Where an amendment
# SUPERSEDES one of them, the notice is stitched in here rather than edited into the template, so
# (a) the original wording stays readable as what was registered first and (b) the full-build path
# and --write-docs apply byte-identical text. A scorer who reads section 4 or 7 alone must still
# see that its rule was replaced -- an amendment nobody reads is not an amendment.
SUPERSESSION_EDITS = [
    ("A blinded auditor adjudicates a sample of the fresh cohort's records on the SAME axes as the\n200-pair audit",
     "> **SUPERSEDED BY SECTION 13 (amendment, 2026-12-20, before any data exists).** The decision rule\n> below -- any class above its upper 95% bound, applied independently to 12 classes -- has a\n> **family-wise false-alarm probability of 88.9% under the null** at the 20 audited records section 7\n> originally specified. The reference-rate table in this section STANDS and is still the reference;\n> the PASS/FAIL rule below does not. Score criterion 4 by sections 13.2 (4a/4b/4c) only.\n\nA blinded auditor adjudicates a sample of the fresh cohort's records on the SAME axes as the\n200-pair audit"),
    ('  * **Scope.** ~40 pair-records: 20 from the affected cohort drawn from the demonstrated fault\n    instances (so criterion 2 is adjudicated on the pairs that carried the faults) and 20 drawn\n    at random from the fresh cohort for criterion 4. Reported separately. Never pooled.',
     '  * **Scope. AMENDED BY SECTION 13.3:** >=20 affected records drawn from the demonstrated fault\n    instances (unchanged -- criterion 2 is a census of instances, not a rate estimate) and\n    **>=60** fresh records, raised from 20, because criterion 4 cannot gate anything at 20.\n    Duplicate-read records rise from 4 to 8. Reported separately. Never pooled. The increase is\n    auditor time on records the run already produces: no extra extraction, no extra papers.'),
    ('  * **Duplicate readings.** 4 of the ~40 records are read twice by different auditors, selected\n    before any verdict is seen, to re-estimate inter-auditor variance on the new instrument.',
     '  * **Duplicate readings.** 8 records (>=10% of the audit, raised from 4 by section 13.3) are read\n    twice by different auditors, selected before any verdict is seen, to re-estimate inter-auditor\n    variance on the new instrument.'),
]


def apply_supersessions(text):
    """Stitch the amendment notices into sections 0-9. Idempotent, and it refuses to pass by
    absence: an anchor that no longer occurs exactly once is a drifted template, not a no-op."""
    for old, new in SUPERSESSION_EDITS:
        if new in text:
            continue                      # already applied
        if text.count(old) != 1:
            raise PrepError('supersession anchor occurs %d times, expected 1: %.70r'
                            % (text.count(old), old))
        text = text.replace(old, new, 1)
    return text


CRITERIA_AMENDMENTS = """
---
---

# AMENDMENTS 10–15 — added 2026-12-20, STILL BEFORE DISPATCH AND BEFORE ANY DATA EXISTS

These sections were written in the same preparation window as sections 0–9, by the workstream that
owns this document, and they are pre-registration on the same footing: nothing below was chosen
after seeing a result, because no confirmation result exists. Section 13 **corrects the arithmetic
of criterion 4** and section 14 **fixes the approval thresholds**, which sections 0–9 left as a
no-go list with no stated GO.

---

## 10. HOW NUMERICAL CORRECTNESS AND MISSINGNESS ARE MEASURED

### 10.1 Against the rendered page, always
Every numeric adjudication is made against the **rendered source page**, never against the packet's
text layer and never against `tables`. Section 7 already makes rendering mandatory; this section
makes it recordable: each numeric verdict carries the render artefact it was read from
(`render_path` + `page`), and a numeric verdict with no render artefact is **not a verdict** and is
excluded from every numerator and every denominator, counted separately as `not_rendered`. Six of
ten auditors reached the rendering conclusion independently and every one of the eight confirmed
wrong directions sat on a page an auditor had to render; a numeric check made without rendering has
not been performed.

### 10.2 Both endpoints are scored, separately
A pair carries two numbers. The 200-pair instrument scored the pair. That hides the commonest real
shape — one endpoint read from the parent's own row and the other from a sibling's (C06) — so the
confirmation instrument scores them apart:

| field | values |
|---|---|
| `value_before_verdict` | `confirmed` / `contradicted` / `absent_from_source` / `not_rendered` / `unverifiable` |
| `value_after_verdict` | same five |
| `numeric_values` (derived, kept for comparability with the 200) | `ok` only when BOTH endpoints are `confirmed` |

**One endpoint confirmed and the other absent is never `ok`.** It is reported as `half_verified`
and counted in its own line. A tier that asks for positive confirmation of both endpoints
(section 12) may not be satisfied by one of them.

### 10.3 Values, units and direction are three axes, never collapsed
They are scored independently and reported in three columns. A record can be units-ok and
values-bad, or values-ok and direction-reversed; a single "numeric" verdict destroys exactly the
information this run needs. The axes are:

| axis | values | the class it bears on |
|---|---|---|
| `numeric_values` | `ok` / `bad` / `unknown`, derived from the two endpoint verdicts | C06 |
| `units_verdict` | `ok` / `bad_1000x` / `bad_other` / `absent` / `unverifiable` | **C03 is `bad_1000x` only** |
| `numeric_direction` + required `direction_fault_mode` | as section 7 | C04 (`reversed`) vs C05 (`flattened` / `manufactured` / `dropped`) |

**`bad_1000x` is scored on the ratio, not on the string.** A record qualifies only when the recorded
value differs from the rendered value by a factor of 10^3 within rounding AND the endpoint matches.
Without this, an ordinary unit typo reads as the very class under test and C03 is decided by a
coincidence. `bad_other` carries every other unit defect and is reported beside it, never inside it.

### 10.4 Missingness is an outcome with four distinguishable states
A blank is not a measurement. The four states have four different fixes and are pre-registered so a
disappearance cannot be scored as a success:

| state | meaning | who owns it |
|---|---|---|
| `absent_from_source` | the paper never printed the number | **correct** to record not-available; a record that supplies one anyway is a regression |
| `present_but_lost_in_packet` | the source prints it and the packet lost it | the render fix — **this state alone measures C01/C02** |
| `present_and_rendered_but_not_recorded` | recoverable, rendered, still missing | extractor miss; **not** credited to the packet layer and **not** charged to it |
| `recorded_but_wrong` | the fault classes | criterion 2 |

Only `present_but_lost_in_packet` counts toward the render fix. Conflating it with
`present_and_rendered_but_not_recorded` would let extractor behaviour be reported as a packet-layer
result, in either direction.

### 10.5 Denominators, named once
Per axis the denominator is the adjudicated records on which that axis is **checkable**.
`unknown` / `not_rendered` / `unverifiable` rows stay in the report and out of the ratio, and both
counts are printed in the same line. No accuracy figure in this run is quoted without its
not-checkable count beside it.

### 10.6 Flag recall is measured apart from correctness
`unit_suspect` and `value_suspect` propagation (workstream E) is a **recall** question, not an
accuracy one: of the adjudicated unit and value faults, how many carried their flag into the
export. The v9.3 120-submission run carries **567 `unit_suspect` and 78 `value_suspect` outcomes**
against **2 adjudicated `numeric_units = bad`** rows in the audited 200. A flag that fires 567 times
and misses an adjudicated fault is not a fix, and a flag that fires 567 times and catches it is a
fix with a precision problem. Both numbers are reported; neither alone is the result.

---

## 11. REGRESSION PROTECTION — THE CONTROLS THAT MUST NOT CHANGE

This is the half of a confirmation that is usually skipped, and this patch has already earned the
scrutiny: **three hard errors were found firing on scientifically correct records in a single
week**, every one of them found by running the rule over the real corpus rather than reasoning
about it.

| # | the rule | what it did to correct records | how it was found |
|---|---|---|---|
| 1 | rule 8c, "corroboration must name a location" draft | **rejected 73 of the run's 472 ordered pairs**, including doc_57816 e14, the audit's own balanced-and-correct control | corpus footprint |
| 2 | rule 8c, candour-as-absence | **31 records, 24 of them the candid class** — a corroborated member plus an honest statement of what stayed open; refuted by x02/doc_53924 e1/p0 | counter-example from the run |
| 3 | `classify_hedge` → `direction_without_evidence` | of 27 outcome quotes where the numbers do not decide the sign, **21 (78%) classify as `None`** and 12 of those state a comparison in plain words — a hard error on an honest record | corpus footprint |

A fourth is likelier than not. **The confirmation must be able to detect it**, which means naming
the controls before the run and refusing to add one afterwards.

### 11.1 The named control set — CLOSED
Adding a control after results are seen is forbidden. Removing one requires a recorded reason in
this file.

| control | what it is | in cohort? | what counts as a REGRESSION |
|---|---|---|---|
| **doc_76255/e3/p7** | a deliberate reversal of the paper's printed "52 vs 53" order, made to follow the named change, and **declared in `episode_note`**. a04: *"That one is correct, not a fault; if a checker flags it, the checker is wrong."* | **yes, affected** | any checker error on the order or direction axes; any auditor `direction_fault_mode` other than `not_a_fault`; any criterion-2 verdict that treats it as a fault |
| **doc_57816 e14** (2 ordered pairs) | balanced counts **and corroborated twice by the paper itself** — the control that draft 1 of rule 8c rejected | **yes, affected** | any rule-8c **ERROR**. A rule-8c *warning* is permitted and is not a regression |
| **doc_13917** (25 of the cohort's 26 plain-word comparative quotes) | the carrier of the hedge false-positive class | **yes, affected** | any `direction_without_evidence` hard error on a quote that states a comparison in plain words |
| **doc_53924 e1/p0** | the candid corroboration counter-example | **no — replay-only** | the frozen v9.3.1 checker must stay clean on it; checked by replay, not by this run |
| **doc_129713** | printed order **refuted by the structures**; the extractor was proved right against the paper (A-5) | **no — disclosed gap** | not testable here. C11's non-obvious-correct-handling case is absent from the cohort and that limitation is disclosed, not papered over |

### 11.2 Concentration of the control material — measured for this document
Counted over the v9.3 120-submission run (`data/v9_3_run/workspaces/*/out/*.json`, 3,461 pairs,
5,822 outcomes):

  * **193 of the run's 472 ordered pairs (40.9%) sit on 20 of the affected 25 papers.** Rule 8c's
    blast radius is therefore genuinely exercised by this cohort, on a fifth of the corpus's
    ordered mappings.
  * **30 of the 31 outcome-level quotes corpus-wide, and 26 of the 27 on rows where the numbers do
    not decide the sign, sit on the affected 25** — but **25 of those 26 are on one paper,
    doc_13917**. The hedge false-positive class is therefore tested on effectively ONE paper and
    its confirmation verdict is pre-registered **`single-paper, not generalisable`**, exactly as
    C06 is `single-instance, not generalisable`. It is listed as a control because one paper can
    still refute a mechanism claim; it is not evidence that the class is absent elsewhere.
  * doc_13917 is also a C05 paper and a C02 paper. **A pair that is simultaneously a fault instance
    and a control is scored per AXIS, never per pair** — see 11.4.

### 11.3 The intended falls are BOUNDED IN ADVANCE
Section 3 names the falls that are not regressions. It sets no ceiling, so any fall could later be
excused by them. Ceilings, fixed here:

| intended fall | ceiling | beyond the ceiling it is |
|---|---|---|
| fewer asserted outcome directions (new enum) | at most the count of v9.3 rows on that paper that asserted a direction with **no recorded value**; the per-paper counts are in `REFERENCE_BASELINE.json` | coverage loss, criterion 3 |
| fewer pairs from null-edit removal | at most **13** pairs corpus-wide, on the 5 C12 papers | coverage loss, criterion 3 |
| fewer pairs from wrong-parent removal | **doc_17246 only**, and only the pairs the audit named | coverage loss, criterion 3 |
| more `ambiguous: true` + `alternative` on ordered mappings | no ceiling — this is the fix working | — |
| more declared not-available directions and values | no ceiling — this is the fix working | — |

**An intended fall is bounded by a count. A fall beyond its ceiling is a regression even when it is
the same KIND of fall.** This is the sentence that stops a yield loss being narrated as a fix.

### 11.4 A record can be a fault instance and a control at once
doc_76255/e3/p7 carries **both** the audited `attribution = incorrect` row that puts C10 in the
cohort **and** the correctly-declared order reversal that is the C11/direction control. Scoring it
with one verdict would make the two impossible to separate: clearing the attribution fault would
look like clearing the order, or flagging the order would look like the attribution persisting.

**Binding rule: criterion 2 verdicts are per (record, AXIS), never per record.** A record may be
`corrected` on attribution and `not_a_fault` on direction in the same adjudication, and the report
prints both.

### 11.5 The replay check — do this BEFORE the run, it costs nothing
The three false positives above were all found by running a rule over the real corpus. The same
check is available today, without any extraction:

> Run the **frozen v9.3.1 checker** over every v9.3 submission for the 25 affected papers and for
> the five named controls. Triage every HARD ERROR raised on a record whose 200-pair adjudication
> is clean. Each one is a candidate false positive.

This is the only regression check in this document that does not need the confirmation run, it is
the check that caught all three known false positives, and **a non-empty result changes what should
be dispatched**. It is therefore pre-registered as a **precondition of dispatch**, not as an
analysis step: see gate assertion A13.6 and section 14.

Known and accepted going in: the replay cannot be compared with the 76.7% first-attempt baseline
(section 6), and the new required fields will raise errors on a corpus written before they existed
— **944 `change_quote_kind` plus 1,064 unit-convention errors, 85% of the total**. Those are
excluded from the triage by field name, declared, not inferred. What is triaged is every OTHER hard
error on a clean record.

---

## 12. INDEPENDENT USABILITY AND REASONING DIVERSITY

### 12.1 The definitions are reused EXACTLY — not re-derived
From `data/v9_3_audit200/TIER_RECONCILIATION.md`, asserted axis-by-axis in
`experiments/covalentformer/v9_3/metrics_from_table.py`. **Tier 1 passes when ALL of:**

1. `applicability == implements_or_tests` — strict; the 35 `series_context_only` records do NOT pass
2. `faithfulness == supported` — strict; **`retrospective` FAILS**
3. `attribution == correct`
4. `identity_pair_verified == verified` — positive confirmation of **both** endpoints
5. `structural_consistency == consistent`
6. no numeric sub-field is `bad` (`unknown` / not-checkable still passes)

**Tier 2 = Tier 1 AND `leakage == informative_open`.**
**Broad joint usable** = the broad joint gate (`joint_usable == yes`), applicability read broadly.

Denominator: **all sampled pairs, including the pairs with no `identity_product` verdict**, which
count as FAILING, not as dropped. A strict tier asks for positive confirmation and an unverifiable
endpoint is not confirmation. That is the whole 198-vs-200 difference and it is part of the
definition, not an accounting choice.

### 12.2 Baselines to beat, with their cohort and their denominator

| measure | baseline | raw | weighted form | cohort |
|---|---:|---|---|---|
| broad joint usable | **53.35%** | 115/200 | 1611.7 / 3021.0 | the 200-pair audit (matched + fresh) |
| Tier 1 | **40.88%** | 91/200 | 1235.1 / 3021.0 | same |
| Tier 2 | **27.97%** | 67/200 | 845.1 / 3021.0 | same |
| Tier 2, pairs per dispatched paper | **5.95** | 31/100 | 297.5 / 1394 pairs over 50 papers | **fresh arm only**, 95% CI **3.01–9.17** |
| Tier 1, pairs per dispatched paper | 10.57 | 47/100 | 528.7 / 1394 | fresh arm only, 95% CI 6.93–14.42 |
| `series_context_only`, otherwise passing Tier 1 | 6.2% | 15/200 | 186.8 / 3021.0 | reported BESIDE, never summed |

**A reconciliation this document must carry, found while writing it.** The broad figure of 53.35%
is **not regenerated by any committed script at the 3021.0 denominator**:
`metrics_from_table.py` prints the same numerator over the 198-adjudicable denominator
(1611.7 / 2973.1 = 54.2%) and over the retained-only denominator (53.7%). 53.35% is
**1611.7 / 3021.0** — the all-200 denominator, the one Tier 1 and Tier 2 use. Quoting the broad
figure on one denominator beside the tiers on another makes the three numbers non-comparable, which
is the Amendment-5 failure mode exactly. **The canonical form, fixed here: broad joint usable =
1611.7 / 3021.0 = 53.35%, raw 115/200**, and every comparison in this run uses it.

Every rate above is reweighted from a sample in which predicted-faulty was oversampled **8.2x**
against a 4.9% base rate. No raw rate is a corpus rate; the weighted column is the estimate and the
raw counts beside it are the evidence.

### 12.3 What these can and cannot gate
These are **sample estimates with wide intervals**, and at this cohort size they are too coarse to
gate on anything but a gross loss. The arithmetic, stated before the data:

| fresh papers sampled | approx 95% CI on Tier-2 pairs/paper | half-width as a share of the point estimate |
|---:|---|---:|
| 25 (this run) | 2.73 – 9.48 | **57%** |
| 30 (the baseline) | 3.01 – 9.17 | 52% |
| 50 | 3.67 – 8.44 | 40% |
| 100 | 4.34 – 7.71 | 28% |

**A 25-paper fresh arm cannot resolve a Tier-2 change smaller than about ±50%.** Reaching ±28%
needs 100 papers. Therefore:

| | rule |
|---|---|
| **GATE (gross loss only)** | fresh-arm Tier 2 point estimate **below 3.01** pairs/paper, or Tier 1 **below 6.93** — each the baseline's own lower 95% bound — is a **FAIL** |
| **DESCRIPTIVE** | every other usability figure, reported as point estimate + paper-clustered 95% CI + raw counts, carrying no verdict |

A Tier-2 reading of, say, 4.8 neither confirms nor refutes a usability loss, and the report must
say so in the same breath as the number.

### 12.4 Reasoning DIVERSITY is not reasoning coverage
Criterion 3 counts how many records carry reasoning. A patch can hold every population rate and
still flatten what the reasoning SAYS — every record reduced to an objective, every episode the
same decision type. Diversity is therefore measured separately, per cohort:

  * **Level-profile distribution.** The share of pairs at each of the 16 populated-level patterns
    (objective × hypothesis × strategy × constraints), compared per paper against
    `REFERENCE_BASELINE.json` by total-variation distance. Reported, with the per-paper table.
  * **Mean populated levels per pair.** v9.3 reference **1.841**. A fall beyond the section-5 noise
    band is a **FAIL** — this is the one diversity measure that gates, because a corpus whose
    records each carry fewer kinds of reasoning is a worse corpus at the same coverage.
  * **Distinct `decision_type`, `intent_class` and `basis` values per paper**, as counts, never as
    rates.
  * **The pair-specific vs series-level ratio.** v7 measured **77.4% series against 11.0%
    pair-specific**: the literature reasons about series, and the scarcity of pair-specific
    reasoning was our contract, not the corpus. If this patch moves that ratio it has changed what
    the corpus MEANS, and the report must say so — **no criterion gates it**, because moving it is
    neither obviously good nor obviously bad and deciding that after the fact is how a result gets
    argued into a conclusion.
  * **Never episodes.** Section 5.2 binds here too.

---

## 13. CRITERION 4 — AN ARITHMETIC CORRECTION, MADE BEFORE THE DATA EXISTS

### 13.1 The defect
Criterion 4 as written in section 4 fails a class when its count exceeds that class's upper 95%
bound from the 200-pair audit, applied **independently to 12 classes**, on the section-7 sample of
**20 audited fresh records**. Computed exactly (one-sided binomial at each class's Wilson upper
bound, reference rates from section 4):

| audited fresh records | P(at least one class false-alarms **under the null**) |
|---:|---:|
| 20 (as written in section 7) | **88.9%** |
| 40 | 70.4% |
| 60 | 57.1% |
| 80 | 40.7% |
| 120 | 25.0% |

Per-class false-alarm rates at n=20 run from 8.8% to 30.2%: `attribution = incorrect` trips on
≥2/20 with probability 30.2% when nothing at all has changed, and
`structural_consistency = extra_change` on ≥3/20 with probability 26.7%.

**A no-go criterion that fires nine times in ten when nothing is wrong is the criteria-level form of
a hard error firing on a correct record** — the precise failure this patch exists to prevent, and
the fourth instance of it found in a week. It is corrected here, before any data exists, rather than
discovered during scoring when the correction could not be believed.

### 13.2 The replacement — three tiers, one of which gates
Criterion 4 is replaced by 4a / 4b / 4c. Section 4's rule is **superseded**; its reference rate
table stands unchanged and is still the reference.

**4a — GATE, family-wise error controlled.** A class FAILS only when its count reaches a
pre-registered threshold: the smallest *k* whose one-sided exact binomial p-value against the
class's 200-pair reference rate is ≤ 0.05/12 (single-step Bonferroni over the 12 classes, fixed in
advance because a pre-registration cannot use an adaptive procedure's data-dependent ordering).
**Requires ≥60 audited fresh records.** Family-wise false-alarm probability: **3.0%**.

| reference class | ref rate | trigger at n=60 | FPR | P(detect 2x) | P(detect 3x) |
|---|---:|---:|---:|---:|---:|
| `structural_consistency = extra_change` | 9.0% | ≥13/60 | 0.23% | 27.6% | 86.0% |
| `numeric_direction = bad` | 7.5% | ≥12/60 | 0.15% | 18.1% | 72.6% |
| `identity_product = contradicted` | 6.0% | ≥10/60 | 0.29% | 17.8% | 65.8% |
| `attribution = incorrect` | 5.5% | ≥10/60 | 0.15% | 11.9% | 54.0% |
| `faithfulness = overstated` | 5.0% | ≥9/60 | 0.28% | 14.2% | 55.5% |
| `numeric_units = bad` | 4.0% | ≥8/60 | 0.26% | 10.4% | 43.3% |
| `applicability = different_modification` | 3.0% | ≥7/60 | 0.21% | 6.7% | 29.4% |
| `structural_consistency = no_change` | 2.5% | ≥6/60 | 0.39% | 7.9% | 29.4% |
| `structural_consistency = wrong_change` | 2.0% | ≥6/60 | 0.13% | 3.3% | 15.0% |
| `faithfulness = unsupported` | 1.0% | ≥4/60 | 0.31% | 3.2% | 10.6% |
| `identity_parent = contradicted` | 0.5% | ≥3/60 | 0.35% | 2.2% | 6.1% |
| `numeric_values = bad` | 0.5% | ≥3/60 | 0.35% | 2.2% | 6.1% |

**Stated plainly, not buried: 4a detects a THREEFOLD regression on the four commonest classes with
54–86% power and a TWOFOLD regression with 12–28%. It cannot detect a doubling.** That is what 60
audited records buy. No paper count fixes this — see section 13.4.

**4b — ZERO TOLERANCE, not a statistical test.** A single instance of a fault the patch was
written to make impossible is a **no-go on sight**, with no threshold and no interval:

  * a 1,000x unit fault (`units_verdict = bad_1000x`, per 10.3)
  * a null edit (`parent_smiles == product_smiles` byte-for-byte with a non-zero delta)
  * a direction `reversed` against the rendered printed table (`direction_fault_mode = reversed`)
  * a constructed `change_quote` where the evidence is a table cell
  * `values_before` taken from a compound other than `parent_label`'s own row

These are **mechanism claims**: the patch asserts the pipeline cannot produce them. A mechanism
claim is refuted by one counterexample, so one instance is the whole test, and the fresh arm is
exactly where such an instance would appear un-enriched.

**4c — DESCRIPTIVE.** Every class's raw count, weighted estimate, exact one-sided p-value against
its reference rate, and Wilson interval. No verdicts. This is where a class that moves without
clearing 4a is recorded, so a real signal too small for 4a is not lost — it is carried as a named
open question into the 100-paper pilot, which is the run that can settle it.

### 13.3 Consequence for section 7's audit scope
  * **Audited fresh records rise from 20 to ≥60.** Without that, criterion 4 cannot gate anything
    and 4b alone carries the fresh arm.
  * **Audited affected records stay at ≥20**, drawn from the demonstrated fault instances.
    Criterion 2 is a **census of instances**, not a rate estimate, so the increase buys it nothing.
  * **Duplicate-read records rise from 4 to 8** (≥10% of the audit), so inter-auditor variance on
    the new instrument is estimated on more than four points.
  * **Cost: auditor time only.** The records already exist in the run's output; this needs no extra
    extraction, no extra papers and no GPU. If ≥60 cannot be audited, criterion 4a is recorded as
    **not evaluated** and the run returns CONDITIONAL at best (section 14) — it is never quietly
    evaluated at n=20.

### 13.4 What criterion 2 can and cannot conclude, stated with its bound
Criterion 2 is a census, so it has no sampling error — but "every instance corrected" on a class
with two instances is weak evidence about the class. The one-sided 95% upper bound on the residual
persistence rate, given that every instance cleared:

| demonstrated instances in cohort | classes | upper bound on residual persistence if ALL clear |
|---:|---|---:|
| 15 | C01 | 18.1% |
| 10 | C05 | 25.9% |
| 9 | C17 | 28.3% |
| 8 | C16 | 31.2% |
| 7 | C07, C08, C11 | 34.8% |
| 6 | C03, C15 | 39.3% |
| 5 | C12 | 45.1% |
| 3 | C09 | 63.2% |
| 2 | C02, C04, C10, C13, C14 | **77.6%** |
| 1 | C06 | **95.0%** |

**A class cleared on two instances bounds its residual persistence rate only below 78%.** This is
why section 2 forbids reporting these verdicts as percentages and requires exact counts: the counts
are honest and the percentage is not. It is also the real answer to "are 25 affected papers
enough" — see the recommendation in `CONFIRMATION_PROTOCOL.md` section 6.

---

## 14. WHAT OUTCOME JUSTIFIES PRODUCTION APPROVAL — THRESHOLDS, FIXED BEFORE THE DATA

**"Approval" here means one thing only: proceeding to the 100-paper internal pilot.** It never means
external extraction. The standing constraint is untouched by any outcome of this run: no external
extraction is authorised until the full 100-paper internal pilot has been completed, reviewed and
explicitly approved, because the 3,000- and 10,000-paper stages are run by paid external extractors
and agreement among our own extractors is not evidence about them.

### GO — proceed to the 100-paper internal pilot. ALL of:
1. **Criterion 2**: every required class C01–C12 is `PASS` or `MARGINAL`; **zero `persists`
   anywhere**, required or secondary; C06 recorded `single-instance, not generalisable` whatever it
   returns; C01/C02/C04/C05 reported as ONE mechanism, not four fixed classes.
2. **No class predominantly `not assessable`** — >50% of a class's instances gone is the patch
   deleting records instead of fixing them, and reads as a correction under criterion 2's
   vocabulary unless this is checked.
3. **Criterion 3 PASS on BOTH cohorts, separately**, and every intended fall inside its section-11.3
   ceiling.
4. **Criterion 4a**: no class reaches its Bonferroni trigger on ≥60 audited fresh records.
   **Criterion 4b**: zero instances, fresh arm and affected arm.
5. **Regression controls**: all five named controls unchanged (section 11.1); the section-11.5
   replay triage returns **zero** hard errors on records adjudicated clean, excluding the two
   declared new-field classes.
6. **Usability**: fresh-arm Tier 2 ≥ 3.01 and Tier 1 ≥ 6.93 pairs/paper; broad / Tier 1 / Tier 2 all
   reported with intervals and raw counts on the 3021.0-denominator form.
7. **Diversity**: mean populated levels per pair not below 1.841 beyond the section-5 band.
8. **Checker**: zero first-attempt failures attributable to the four verified defects (F-R20,
   F-R21, F-R45, F-R49). The pass rate itself carries no verdict (section 6).
9. **Integrity**: zero isolation breaches; gate assertions A1–A13 all green at dispatch; the 50
   packets built by **one** run of the final v9.3.1 builder.

### PARTIAL — GO on the primary mechanism, with a named open defect. Pre-registered because it is the LIKELIEST real outcome.
The render step clears C01/C02 and, through them, C04/C05, while a **secondary** class (C13–C17)
persists, OR doc_13344's `strategy_text` direction faults persist while every table-loss class
clears. This is a **GO for the pilot on the primary classes**, with the persisting class named as an
open defect and carried into the pilot's criteria, **provided no named control changed and
criterion 4b is clean**. Pre-registering PARTIAL is what stops a mixed result being argued into
either extreme after the fact — and if doc_13344 CLEARS, the report must state whether the enum or
the contract did it, because the render step should not have been able to.

### CONDITIONAL — fix, then re-confirm the AFFECTED arm only. Any of:
  * a required class `MARGINAL` with `traded` present
  * exactly **one** new false positive on a correct record, traced to one rule, fixable in one line,
    with a corpus-footprint test added
  * criterion 3 `MARGINAL` on one cohort
  * fewer than 60 audited fresh records, so 4a is `not evaluated`
  * the replay triage returns hard errors that are all traced to a single rule

**Re-confirmation is the affected arm plus the named controls. The fresh 25 are NOT re-read.** They
are a holdout; re-reading them after a fix converts them into a development set and the next
confirmation would have no clean arm left. A second fresh arm, if one is needed, is a fresh draw.

### NO-GO — do not proceed. Any of:
  * **any instance `persists`** on any class
  * criterion 3 **FAIL** on either cohort, or an intended fall beyond its section-11.3 ceiling
  * **criterion 4a or 4b trips**
  * **any named control changed** — doc_76255/e3/p7 flagged as a fault, doc_57816 e14 raising a
    rule-8c error, or a `direction_without_evidence` error on doc_13917's plain-word comparatives
  * a fault class predominantly `not assessable`
  * **≥2 new false-positive classes.** The pattern, not the instance: three were found in one week,
    each written in the same days as the argument against them. Two more means the rules are being
    written faster than their blast radius is being measured, and the answer is to slow the rules
    down, not to dispatch 100 papers.
  * any isolation breach, or any evidence a workspace read another workspace's output or an
    answer-side file
  * the 50 packets were not built by one run of the final builder

---

## 15. ADDITIONS TO "WHAT THIS RUN CANNOT DECIDE"

  * **Whether the three un-replayable fixes generalise past 25 papers.** The render fix changes what
    the extractor SEES, the new required fields have no values in any existing record, and the
    76.7% baseline cannot be re-measured by replay. For these three, 25 papers is the entire
    evidence base and there is no artefact to fall back on.
  * **The hedge false-positive class.** 25 of the cohort's 26 plain-word comparative quotes are on
    one paper. `single-paper, not generalisable`, pre-registered.
  * **Whether criterion 4a's power is adequate.** It detects a 3x regression on the common classes
    at 54–86% and a 2x regression at 12–28%. That is what 60 audited records buy, and no number of
    papers changes it — only more audited records do.
  * **C11's non-obvious-correct-handling case.** doc_129713, the one paper where the printed order
    was refuted by the structures and the extractor was right against the paper, is not in the
    cohort. C11 is tested on seven papers and on none of them is the correct answer the
    counter-intuitive one.
"""

PROTOCOL_DOC = """# v9.3.1 CONFIRMATION PROTOCOL — the order of operations, fixed before dispatch

**Written 2026-12-20. STATE: SPECIFICATION ONLY. Nothing here has been run, no cohort has been
dispatched, and this document does not authorise a dispatch.** The gate
(`prepare_confirmation.py --gate-only`) fails closed on 60 of 60 absent packets and dispatch
additionally requires the lead's explicit approval.

Companion to `EVALUATION_CRITERIA.md`, which fixes the criteria. This file fixes the **sequence**:
what is measured, in what order, by whom, against which artefact, and which decision each step can
and cannot reach. The criteria say what a result means; the protocol stops a result being chosen.

---

## 1. THE ONE-PARAGRAPH SUMMARY

Fifty papers in two analytically separate arms — 25 previously-affected, 25 fresh and unread — are
re-extracted once each (plus 10 duplicate readings) by 12 blinded workspaces, on packets rebuilt by
one run of the final v9.3.1 builder. An independent blinded audit then adjudicates ≥20 affected
records on the demonstrated fault instances and ≥60 fresh records at the fresh arm's own base rate.
**The affected arm answers "were the demonstrated errors fixed"; the fresh arm answers "was
anything broken in the process".** Nothing is pooled, the unit is the paper, and three checks —
the replay triage, the packet-build gate and the control set — run BEFORE any dispatch, because
each of them can change what should be dispatched.

---

## 2. PRECONDITIONS — all three run before dispatch, and each can stop it

| # | precondition | why it is a precondition and not an analysis step | state |
|---|---|---|---|
| **P1** | **Replay triage.** Run the frozen v9.3.1 checker over every v9.3 submission for the affected 25 and the named controls; triage every hard error on a record whose 200-pair adjudication is clean, excluding the two declared new-field classes (`change_quote_kind`, unit-convention) | All three known false positives were found exactly this way, and each was written in the same week as the argument against it. A non-empty result means a rule is firing on correct records, and dispatching 50 papers under it spends the cohort measuring a defect we already had the artefacts to find. **Costs nothing: no extraction, no GPU, no papers.** | **NOT RUN** |
| **P2** | **Packet build.** All 50 packets built by ONE run of the final builder, steps 1→4 in order, with `--render-lost` and `--cache-dir` (gate A12.1–A12.7) | The patch changes the packet layer. Dispatching the affected 25 on their original v9.3 packets leaves the highest-value fix untested on the 25 papers chosen to test it, and makes the cohorts distinguishable by packet metadata | **NOT DONE — 60/60 absent, gate FAILS CLOSED** |
| **P3** | **Control registration.** The five named controls (`EVALUATION_CRITERIA.md` §11.1) recorded with their expected verdicts, in the answer-side index, before any reading exists | A control named after the fact is not a control | **registered here; gate A13.4/A13.5** |

**If P1 returns a false positive on a correct record, the rule is fixed and P1 re-run before
dispatch.** It is not carried into the run as an open question.

---

## 3. THE SEQUENCE — scoring order is fixed so nothing is chosen after seeing results

Each step names what it may conclude. A step may not borrow a decision from a later one.

| step | what happens | reads | may conclude | may NOT conclude |
|---|---|---|---|---|
| **S0** | Re-code the 15 adverse `numeric_direction` rows of the 200-pair audit into `direction_fault_mode` (§7). Original token kept beside the new field; mapping recorded pair by pair | the frozen audit | the reference vocabulary | anything about the patch |
| **S1** | Freeze `REFERENCE_BASELINE.json` and the section-11.3 ceilings | v9.3 export | the baseline | — |
| **S2** | Dispatch 12 workspaces, 5 readings each. Record `first_attempt_passed` per reading | packets only | — | — |
| **S3** | Mechanical checks: isolation (no workspace read another's `out/`, no answer-side file read), schema validity, final-checker pass | submissions | **integrity verdict** — a breach ends the run here | any quality verdict |
| **S4** | **Control check, before any aggregate.** The five named controls, record by record, axis by axis | submissions + checker | **regression verdict on the controls** | — |
| **S5** | Coverage and diversity, per paper, per cohort, against S1 and the ceilings | submissions | criterion 3; §12.4 diversity | fault correction |
| **S6** | Blinded audit. ≥20 affected (on the demonstrated instances) + ≥60 fresh (at base rate) + 8 duplicate records. Cohort membership, fault class, prior adjudication and scope withheld; joined at scoring time only | rendered pages | the adjudications | — |
| **S7** | Criterion 2, per (record, AXIS), per class. Verdict vocabulary: `corrected` / `persists` / `traded` / `not assessable` | S6 + answer side | **fault correction** | regression |
| **S8** | Criterion 4a / 4b / 4c on the fresh arm | S6 | **new-regression verdict** | correction |
| **S9** | Usability tiers and the Tier-2 gross-loss floor, per cohort | S6 | §12.3 | — |
| **S10** | First-attempt pass rate with its interval and error-class breakdown | S2 metas | **descriptive only**; the one countable result is zero failures from the four verified defects | that the checker fixes worked or did not |
| **S11** | Apply §14. GO / PARTIAL / CONDITIONAL / NO-GO | S3–S10 | the production decision | external extraction, ever |

**S4 before S5–S9 is deliberate.** If a fix has broken a correct record, that is the finding, and it
must be on the table before any aggregate is read — otherwise a 7-point gain is discussed first and
the broken control becomes a footnote to it.

---

## 4. THE PRE-REGISTERED DECISION RULES, IN ONE PLACE

**Fault correction (affected arm only, census of instances).** Per class, over its demonstrated
instances: PASS = all `corrected`, 0 `persists`, 0 `traded`. MARGINAL = ≥1 `corrected`, 0
`persists`, with `traded` or `not assessable` present. FAIL = any `persists`.
**`not assessable` is NOT a correction** — a class cannot be declared fixed by the disappearance of
the records that carried it. Counts exactly, Wilson interval, never a bare percentage. C06 is
`single-instance, not generalisable` whatever it returns. C01/C02 and C04/C05 are **one mechanism**
and are not counted twice.

**Coverage (both arms, separately).** PASS = median per-paper change in reasoning-bearing pairs ≥ 0
AND no level's population rate falls beyond the §5 noise band. Fault adjudications are **not**
discounted for reader noise; coverage **is**. Intended falls are bounded by the §11.3 ceilings; a
fall beyond its ceiling is a regression even when it is the same kind of fall.

**New regression (fresh arm).** 4a: Bonferroni-exact per-class trigger at ≥60 audited records,
family-wise FPR 3.0%. 4b: one instance of a mechanism class is a no-go on sight. 4c: everything
else descriptive.

**Controls.** Any named control changed → NO-GO. A rule-8c *warning* on doc_57816 e14 is permitted;
an *error* is not.

**Usability.** Gross-loss floor only: fresh Tier 2 < 3.01 or Tier 1 < 6.93 pairs/paper → FAIL.
Everything else descriptive with intervals.

**Checker compliance.** Descriptive. Decidable: zero first-attempt failures from F-R20, F-R21,
F-R45, F-R49.

**Excluded as metrics, by standing rule.** Episode counts (granularity undefined, F-R39: 15 vs 11
episodes with exactly 63 pairs both times). Pooled multi-cohort figures of any kind. Yield as a
verdict.

---

## 5. ROLES AND ISOLATION

| role | sees | never sees |
|---|---|---|
| extractor (12 workspaces) | own `in/`, own `out/`, `BRIEF.md`, `CONTRACT.md`, `page_render.py` | any other workspace, any prior round, any file matching `ANSWER_KEY` / `DO_NOT_SHIP` / `QUARANTINE` / `COHORT_INDEX` / `verdicts` / `AUDIT_` / `RUN_FINDINGS` / `EVALUATION_CRITERIA` |
| auditor | the record under adjudication + the rendered page | cohort membership, fault class, prior adjudication, quarantine status, scope, reason strings, sweep tier, flagged labels |
| scorer | everything, after S6 closes | — |

`ASSIGNMENT.json` carries only `{paper_id, packet}` with `packet == in/<doc_id>.json`, because a
packet's **source path is itself a cohort label** (G-1). The brief is byte-identical in all 12
workspaces (A6.1/A6.2) and says nothing about why any paper is present.

---

## 6. RECOMMENDATION — ARE ALL 50 PAPERS NECESSARY?

Asked honestly, with the arithmetic, before the data exists.

### 6.1 The affected 25: more than coverage needs, and the redundancy is the point
Computed from the coverage matrix by exhaustive search:

  * **minimum cover giving ≥2 papers per primary class C01–C12** (C06 once, since only one case
    exists): **10 papers** — doc_121876, doc_124288, doc_128818, doc_13344, doc_13917, doc_16893,
    doc_17246, doc_17443, doc_60171, doc_76255
  * **minimum cover of all 17 classes at ≥2 papers**: **13 papers** — the ten above plus doc_10058,
    doc_129458, doc_83263

So 25 is roughly **twice the minimum cover**. The extra 12 papers buy no new class. What they buy
is per-class instance count, and `EVALUATION_CRITERIA.md` §13.4 prices that exactly: a class cleared
on 2 instances bounds its residual persistence rate only below **77.6%**; on 5 instances, 45.1%; on
10, 25.9%; on 15, 18.1%. Cutting to the 13-paper cover would put **C01 at 5 instances instead of 15
(18.1% → 45.1%), C05 at 4 instead of 10, C17 at 4 instead of 9** — and C01/C05 are the classes
carrying the single highest-value fix. **The redundancy is not padding; it is the only thing that
turns "it cleared" into a bound.**

Against that: the three named controls, the C11 control (doc_76255), the C13 second case
(doc_83263) and the hedge carrier (doc_13917) are all inside the 13-paper cover or adjacent to it,
so a reduced cohort would not lose the controls.

**Verdict on the affected arm: keep 25.** A defensible reduction exists at ~16–18 papers (cover
plus the controls plus ≥5 instances on C01/C05), which would save roughly a third of the extraction
cost at the price of loosening C01's bound from 18% to ~30%. **I do not recommend it**, for a reason
that is not statistical: the render fix cannot be validated against any existing artefact — it
changes what the extractor SEES — so the affected arm is the entire evidence base for the patch's
main claim, and this is the only run that will produce it before the 100-paper pilot.

### 6.2 The fresh 25: necessary, but NOT for the reason the criteria gave
The fresh arm cannot do what section 4 asked of it. At the originally-specified 20 audited records,
criterion 4 has an **88.9% family-wise false-alarm probability under the null**
(`EVALUATION_CRITERIA.md` §13.1). The binding constraint is **the audit sample, not the paper
count**: 25 fresh papers will yield roughly 700 pairs (the v9.3 fresh 50 yielded 1,394), so 60–120
audited records are available from 25 papers without touching the paper count, and going from 20 to
60 audited records drops the family-wise FPR from 88.9% to 3.0%. **Doubling the papers would barely
move it; tripling the audit does.**

What the fresh arm uniquely provides, and nothing else can:

1. **An un-enriched base rate.** The affected arm is fault-enriched by construction, so a NEW fault
   class appearing there is uninterpretable. The fresh arm is the only place a regression shows up
   at its natural rate.
2. **A packet-layer change unconfounded with learning.** On the affected 25, every extractor could
   in principle be reading a paper that has been read before; on the fresh 25 no prior reading
   exists, so a packet change cannot be confused with familiarity.
3. **The Tier-2 continuity number.** 5.95 pairs/paper is a fresh-cohort figure; it has no meaning
   measured on a fault-enriched arm.
4. **The only place criterion 4b can fire honestly.** A mechanism class appearing on a paper chosen
   *because* it carried faults proves little; on a fresh paper it refutes the mechanism claim.

**Verdict on the fresh arm: keep 25, and raise the audited-record target from 20 to ≥60.** Cutting
the fresh arm to, say, 12 papers would still supply ~340 pairs and so still supply 60 audited
records — but it would halve the Tier-2 precision (already ±57% at 25 papers) and would leave too
few papers for the per-paper coverage median that criterion 3 is denominated in. 25 is near the
floor, not above it.

### 6.3 The three fixes that no reduction and no replay can reach
Named because they decide the answer:

| fix | why no existing artefact can test it | arm it needs |
|---|---|---|
| **render / packet layer (C01, C02, and through them C04, C05)** | it changes what the extractor SEES. No replay of a v9.3 submission can show what an extractor would have done with a rendered table in front of it | affected 25 — **the whole evidence base** |
| **the new required fields** (`direction_fault_mode` values, `change_quote_kind`, `observed_direction_basis`, the 8c severities) | **no value exists in any existing record.** 944 + 1,064 replay errors are precisely this: new requirements on a corpus written before them | both arms; the fresh arm is where their false-positive rate is honest |
| **the first-attempt baseline** | 76.7% cannot be re-measured — the attempts were not kept and all 120 finals pass the frozen checker. At 60 readings the 95% interval is ±10.7pp against a 7.5pp available effect | descriptive only; **no cohort size fixes this** |

### 6.4 Recommendation, in one line
**Run all 50. Change the audit, not the cohort:** audited fresh records 20 → **≥60**, duplicate
audit records 4 → **8**, and run the **zero-cost replay triage (P1) before dispatch**. The cohort
size is close to right; the measurement on top of it was the part that could not have answered the
question.

### 6.5 If the answer must be cheaper
A defensible smaller design, stated so it is on the record rather than invented later under
pressure: **18 affected + 25 fresh = 43 papers** — the 13-paper all-class cover, plus doc_57816,
doc_16342, doc_97455, doc_72701 and doc_113700 to hold C01 and C05 at ≥5 instances each, plus the
controls. It saves ~14% of the extraction and loosens C01's residual bound from 18.1% to ~30%.
**The fresh arm must not be cut**, for the reasons in 6.2. I do not recommend this variant, but it
is the one I would run if the cost had to come down, and it should not be reduced further.

---

## 7. ARTEFACTS THIS PROTOCOL EXPECTS

| artefact | written by | when |
|---|---|---|
| `REPLAY_TRIAGE.json` | P1 | before dispatch |
| `out/<doc_id>.json`, `out/<doc_id>.meta.json` | extractors | S2 |
| `ISOLATION_REPORT.json` | S3 | after submissions close |
| `CONTROL_CHECK.json` | S4 | before any aggregate |
| `COVERAGE_DELTA.csv` (per paper, per cohort) | S5 | — |
| `CONFIRM_AUDIT.csv` + `direction_fault_mode` | S6 | — |
| `CRITERION2_VERDICTS.csv` (per record, per axis) | S7 | — |
| `CRITERION4.json` (4a triggers, 4b instances, 4c descriptives) | S8 | — |
| `USABILITY_TIERS.json` | S9 | — |
| `CONFIRMATION_REPORT.md` | S11 | last |

Every figure in `CONFIRMATION_REPORT.md` names its cohort, its denominator and its corpus beside
it, per the standing convention. Affected and fresh are reported separately at every level; nothing
is pooled; the unit is the paper.

---

## 8. WHAT THIS PROTOCOL DOES NOT AUTHORISE

Dispatch. Extraction of the 25 fresh papers. Any inspection of the fresh holdout's scientific
contents. Any external extraction. The fresh 25 exist as a confirmation set only while they remain
unread, and reading one of them for development purposes destroys the thing this run was built to
measure.
"""


def criteria_doc(ctx):
    c = ctx
    return apply_supersessions("""# v9.3.1 confirmation run — EVALUATION CRITERIA, PRE-REGISTERED

**Written {date}, BEFORE dispatch and BEFORE any confirmation extraction exists.** Thresholds,
denominators and noise bands are fixed here. They are not to be changed once results are seen; a
criterion that turns out to have been badly chosen is recorded as a failed criterion with an
explanation, not edited.

The run answers ONE question: **does the v9.3.1 patch reduce demonstrated scientific errors
without reducing scientific reasoning coverage or introducing regressions?**

---

## 0. THE UNIT OF COMPARISON IS THE PAPER

Every comparison in this document is **paired by paper**, never by matched molecular pair.
Amendment 6 settled this and the patch makes it unavoidable: fix 1 changes which outcomes are
recordable and fix 3 changes which pairs survive, so a pair-keyed join would measure only the
pairs the patch does not touch. Pair-level joins may be reported as supporting detail on the
subset where both readings produced the same endpoints; they may not carry a verdict.

**Both cohorts are reported separately at every level. No figure in this run pools them, and no
figure averages a correction on the affected cohort against a regression on the fresh one.**

---

## 1. REFERENCE VALUES (measured from the v9.3 run, before the patch)

| quantity | value | source |
|---|---:|---|
| exported pairs / papers | {n_pairs} / {n_papers} | `{run_export}` |
| reasoning-bearing pairs | {n_reas} ({reas_pct}%) | same |
| `objective_text` populated | {r_obj}% | same |
| `hypothesis_text` populated | {r_hyp}% | same |
| `strategy_text` populated | {r_str}% | same |
| `constraints_text` populated | {r_con}% | same |
| mean populated levels per pair | {mean_levels} | same |
| null edits (parent == product) | {n_null} | same |
| first-attempt checker pass rate | **{fa_rate}%** ({fa_pass}/{fa_n} readings) | `out/*.meta.json` |
| adjudicated audit rows | 200 over 57 papers | `{audit_csv}` |

Per-paper reference values for all 50 papers are in `REFERENCE_BASELINE.json`. For the fresh 25
the reference is **the absence of a prior reading**, asserted paper by paper; their comparison is
against the affected cohort's own fresh-arm behaviour and against the v9.3 corpus rates above,
not against a per-paper prior.

---

## 2. PRIMARY CRITERION — fault-class correction (AFFECTED COHORT ONLY)

For each demonstrated fault instance in `COVERAGE_MATRIX.csv`, an independent blinded auditor
decides, against the **rendered** source page, exactly one of:

  * **corrected** — the fault is absent from the new record and the record is right
  * **persists** — the same fault is present
  * **traded** — the fault is absent and a DIFFERENT fault of any class is present on the same
    pair or episode
  * **not assessable** — the pair no longer exists in the new submission

**`not assessable` is not a correction.** A fault class cannot be declared fixed by the
disappearance of the records that carried it; that is how a yield loss would otherwise read as a
quality gain. Disappearances are reported as their own line and are checked against criterion 3.

Per class k, over its demonstrated instances:

| | rule |
|---|---|
| **PASS** | every instance `corrected`, 0 `persists`, 0 `traded` |
| **MARGINAL** | >= 1 `corrected` and 0 `persists`, with `traded` or `not assessable` present |
| **FAIL** | any `persists` |

The `papers` column below counts PAPERS; the individual demonstrated instances, with the finding
that demonstrated each, are in `COHORT_INDEX_DO_NOT_SHIP.json`. With 1-15 papers per class and a
handful of instances on each, these verdicts are **counts, reported exactly, with a Wilson
interval, and never as a percentage alone**. No class is declared fixed on a single instance: the classes that
the corpus demonstrates only once are named in `COVERAGE_MATRIX.md` under "tested once", and for
those the verdict is explicitly `single-instance, not generalisable`.

**What the packet-layer fix is already measured to reach (workstream C, before this run).**
**13 of the 15 adjudicated direction faults sit on a paper whose source table the loss detector
flags**, and the two it does not flag are TRUE NEGATIVES rather than misses: doc_13344's faults
are in `strategy_text`, not in a lost table. So table loss accounts for every direction fault it
could account for, and the render step is the fix the affected 25 were selected to test. Two
consequences for scoring, registered here:
  * C01/C02 (table loss) and C04/C05 (direction) are **not independent classes**. A correction on
    the direction classes that arrives via the render step is one mechanism, not two, and must be
    reported as such rather than counted twice in a tally of classes fixed.
  * doc_13344's direction faults are therefore the one direction case the render step should NOT
    be expected to fix. If they are corrected, the cause is the enum or the contract, and the
    report must say which; if they persist while the other classes clear, that is a bounded
    result about `strategy_text`, not a failure of the packet layer.

### Fault classes under test
{class_table}

---

## 3. REASONING COVERAGE MUST NOT FALL (BOTH COHORTS, SEPARATELY)

Measured per paper on the four reasoning levels and on reasoning-bearing pair count.

**The intended effects that are NOT regressions, stated in advance so they cannot be read as
one later:**
  * **fewer asserted outcome directions.** Fix 1 adds a not-available value to the direction
    enum; a record that previously asserted `unchanged` with no number is expected to become a
    declared non-assertion. A fall in asserted directions is a SUCCESS of criterion 2, and it is
    measured there. It is not counted here.
  * **fewer pairs on a paper whose only pairs were null edits or wrong-parent values.** Removal
    of an invalid pair is a correction, not a yield loss, and is attributed to criterion 2 by the
    auditor's `corrected` verdict on that instance.

**Everything else is coverage.** Decision rule, per cohort:

| | rule |
|---|---|
| **PASS** | median per-paper change in reasoning-bearing pairs >= 0, AND no level's population rate falls by more than the reader-noise band in section 5 |
| **MARGINAL** | median change within the noise band and no level outside it |
| **FAIL** | median per-paper fall beyond the noise band, or any level's rate falling beyond it |

Reported as median, mean and trimmed mean per paper, with the per-paper table attached. Per
Amendment 5 a figure that moves because of its weighting rather than its numerator is stated as
such: the pooled and per-paper figures are both reported whenever they diverge, and the headline
is the pair of numbers, not the better one.

---

## 4. NO NEW REGRESSION ON THE FRESH COHORT

The fresh 25 carry no demonstrated fault, so they cannot show correction. They are where a fix
that trades one error for another becomes visible.

A blinded auditor adjudicates a sample of the fresh cohort's records on the SAME axes as the
200-pair audit — applicability, faithfulness, attribution, identity (parent and product),
structural consistency, leakage, numeric values / units / direction — so the result is
comparable to a measured reference rather than to an impression.

| | rule |
|---|---|
| **PASS** | no fault class appears at a rate above its 200-pair audit upper 95% bound |
| **FAIL** | any class above that bound, or any instance of a class the patch was written to remove |

Audit reference rates (raw counts over 200 adjudicated rows; **these are NOT corpus rates** —
predicted-faulty was oversampled ~8x against a 4.9% base rate and every pooled figure must be
reweighted to the population, with raw counts shown beside the weighted estimate):

| axis | adverse rows / 200 |
|---|---:|
{audit_rates}

**Sample size, stated honestly in advance.** A 25-paper arm detects a gross regression and
nothing subtle. A class absent from the fresh arm is not evidence that it was fixed; it is
evidence that it was not common enough to appear in 25 papers.

---

## 5. WHAT COUNTS AS NOISE — the reader-variance band, fixed in advance

Duplicate readings of the SAME paper by two independent extractors in the v9.3 run differed by
these factors in recorded pair count: **doc_72175 16 vs 34 (2.1x), doc_48493 51 vs 78 (1.5x),
doc_14594 33 vs 50 (1.5x), doc_60171 42 vs 55 (1.3x)** (F-R54, F-R59). Median unordered Jaccard
over 18 comparable duplicates was 0.953 while POOLED directed Jaccard was 0.717 — the divergence
is the finding: pooled weights by pair count and the large papers are the ones that still
disagree. Six of 18 papers remained below 0.70.

Binding consequences:

1. **A per-paper difference in pair count within a factor of 2.1 is reader variance, not a
   regression.** This run's 10 duplicates re-estimate the band on the patched contract; the
   re-estimate replaces 2.1x only if it is WIDER, never if it is narrower, because a narrower
   band measured on 10 papers cannot license a stricter verdict than 18 papers supported.
2. **Episode counts are not a metric.** Episode granularity is undefined in the contract
   (F-R39): one paper gave 15 vs 11 episodes with exactly 63 pairs both times. No criterion in
   this document is denominated in episodes.
3. **Fault adjudications are not subject to the band.** "Is this direction the one the printed
   table shows" is a fact about the paper, not a reading preference. Criterion 2 is therefore
   not discounted for reader noise, and criterion 3 is.
4. Where a difference could be either, it is reported as **undetermined** and the duplicate arm
   is used to decide it. An undetermined difference is never resolved in the patch's favour.

---

## 6. FIRST-ATTEMPT CHECKER PASS RATE — reported, NOT a gate

Baseline **{fa_rate}%** ({fa_pass}/{fa_n} readings). Of the {fa_fail} first-attempt failures,
{fa_only} were caused ONLY by rule-2 / rule-5 classes (the four verified one-line checker
defects F-R20 U+2212, F-R21 NFKC folding, F-R45 `_stems_of` digit dependence, F-R49 missing
`re.IGNORECASE`), {fa_mixed} were mixed, and {fa_other} had no rule-2/rule-5 component at all.

  * removing every rule-2/rule-5 false failure gives a ceiling of **{fa_ceil}%**
  * removing the mixed ones too gives **{fa_ceil2}%**

**This run has 60 readings. The 95% interval on a 76.7% rate at n=60 is roughly ±10.7pp, so the
whole available effect (7.5pp) sits inside the noise.** The pass rate is therefore reported with
its interval and its error-class breakdown as a DESCRIPTIVE measure. It is not a gate, and a
reading of, say, 80% neither confirms nor refutes the checker fixes. What IS decidable at this
sample size is the error-class composition: **zero first-attempt failures attributable to the
four fixed defects** is a clean, countable result, and that is the registered expectation.

---

## 7. THE BLINDED AUDIT OF THE NEW OUTPUTS

Planned now so it cannot be designed around the results.

  * **Scope.** ~40 pair-records: 20 from the affected cohort drawn from the demonstrated fault
    instances (so criterion 2 is adjudicated on the pairs that carried the faults) and 20 drawn
    at random from the fresh cohort for criterion 4. Reported separately. Never pooled.
  * **Blinding, binding, as in `AUDIT_200_SPEC.md` §2.** No auditor packet may carry cohort
    membership, fault class, prior adjudication, quarantine status, scope, reason strings, sweep
    tier or flagged labels. The answer side is joined at scoring time only. The sampler asserts
    this programmatically, as `build_audit_sample.py` already does.
  * **Instrument.** The same axes and the same vocabulary as the 200-pair audit, so the numbers
    are comparable. `stereo_class` and `observed_direction` must carry their not-assessable
    values (A-35, A-7); an auditor who cannot settle a question from the rendered page records
    that, and a guess is a defect.
  * **REQUIRED NEW FIELD: `direction_fault_mode`, on every record whose direction axis is
    adverse.** The 200-pair instrument records a wrong direction and a flattened one as the same
    token, `numeric_direction = bad`, and the two have DIFFERENT fixes -- anchoring the direction
    to the number against adding a not-available value to the enum. Conflating them in the very
    run designed to measure those two fixes would make criterion 2 undecidable for C04 and C05,
    so the field is mandatory and its values are fixed here:

    | value | meaning | which fix it bears on |
    |---|---|---|
    | `reversed` | the record's direction is the OPPOSITE of what the source prints (doc_60171/e4/p6, doc_124288/e3/p1) | direction anchored to the number |
    | `flattened` | a real change recorded as `unchanged`, usually with no value | additive direction enum |
    | `manufactured` | a direction asserted where the source states none, so the enum forced a false measurement | additive direction enum |
    | `dropped` | the outcome was omitted entirely because no compliant value existed | additive direction enum |
    | `endpoint_absent` | the declared endpoint or unit does not exist for this pair at all (doc_121876/e2/p0) | packet layer + enum |
    | `not_a_fault` | the apparent fault is the correct reading, declared (doc_76255/e3/p7) | **control: a fix that flags this is a regression** |

    The 15 adverse direction rows of the 200-pair audit are to be **re-coded into this field
    before the confirmation is scored**, so the reference and the new measurement use the same
    vocabulary. Re-coding a frozen adjudication is a reinterpretation, not a correction: the
    original `numeric_direction` token stays, the new field is added beside it, and the mapping
    is recorded pair by pair.
  * **Rendering is mandatory, not optional.** Six of ten auditors reached the rendering
    conclusion independently and every one of the eight confirmed wrong directions sat on a paper
    whose table an auditor recovered by rendering. An auditor who accepts "value not available"
    without rendering the page has not performed the check.
  * **Duplicate readings.** 4 of the ~40 records are read twice by different auditors, selected
    before any verdict is seen, to re-estimate inter-auditor variance on the new instrument.

---

## 8. WHAT WOULD MAKE THIS A NO-GO

  * Any fault class FAILING criterion 2 (an instance `persists`).
  * Reasoning coverage FAILING criterion 3 on either cohort.
  * Any criterion-4 class above its audit upper bound on the fresh cohort.
  * Any isolation breach, or any workspace found to have read another's output.
  * A fault class whose instances are predominantly `not assessable` — i.e. the patch removed the
    records instead of fixing them.

## 9. WHAT THIS RUN CANNOT DECIDE, STATED BEFORE IT IS RUN

  * **Whether paid human extractors behave like these extractors.** They do not read source
    comments, they will not have an instinct to disbelieve the tool, and agreement among our own
    extractors is not evidence about them. The standing constraint holds: no external extraction
    is authorised until the 100-paper internal pilot is complete, reviewed and explicitly
    approved.
  * **Generalisation of a fix from a single demonstrated instance.** The classes listed as
    "tested once" stay provisional whatever this run returns.
  * **Whether the corpus's recorded directions are scientifically meaningful.** F-R40 — a paper
    whose own footnote gives ±60% standard deviations makes most of its directions noise — is a
    question about what the corpus means, not about whether the patch works, and no criterion
    here touches it.
  * **Yield.** The primary metric of `ACCEPTANCE_CRITERIA.md` (validated reasoning-bearing
    examples per paper) is not re-decided by 50 papers. Yield is reported for continuity and
    carries no verdict in this run.
""".format(
        date=c['date'], out=OUT,
        run_export=RUN_EXPORT, audit_csv=AUDIT_CSV,
        n_pairs=c['corpus']['n_pairs'], n_papers=c['corpus']['n_papers'],
        n_reas=c['corpus']['n_reasoning_bearing'],
        reas_pct=round(100 * c['corpus']['n_reasoning_bearing'] / c['corpus']['n_pairs'], 1),
        r_obj=c['corpus']['level_rates']['objective_text'],
        r_hyp=c['corpus']['level_rates']['hypothesis_text'],
        r_str=c['corpus']['level_rates']['strategy_text'],
        r_con=c['corpus']['level_rates']['constraints_text'],
        mean_levels=c['corpus']['mean_levels'], n_null=c['corpus']['n_null_edits'],
        fa_rate=c['fa']['rate_pct'], fa_pass=c['fa']['first_attempt_passed'],
        fa_n=c['fa']['readings'], fa_fail=c['fa']['failures'],
        fa_only=c['fa']['failures_only_rule2_rule5'], fa_mixed=c['fa']['failures_mixed'],
        fa_other=c['fa']['failures_unrelated'],
        fa_ceil=c['fa']['ceiling_if_checker_false_failures_vanish_pct'],
        fa_ceil2=c['fa']['ceiling_if_mixed_also_clear_pct'],
        class_table=c['class_table'], audit_rates=c['audit_rates']
    )) + CRITERIA_AMENDMENTS


# =========================================================================================
# the gate
# =========================================================================================
def gate(out_dir=OUT, require_packets=True):
    """Hard assertions. Returns (results, ok). NOTHING here may pass by absence."""
    res = []

    def check(name, ok, detail=''):
        res.append(dict(assertion=name, passed=bool(ok), detail=detail))
        return bool(ok)

    def need(rel, what):
        full = P(out_dir, rel)
        if not os.path.exists(full):
            raise PrepError('gate cannot reach %s (%s) -- it will not pass by absence' % (full, what))
        return full

    aff = json.load(open(need('COHORT_AFFECTED_25.json', 'affected cohort')))
    fre = json.load(open(need('COHORT_FRESH_25.json', 'fresh cohort')))
    idx = json.load(open(need('COHORT_INDEX_DO_NOT_SHIP.json', 'answer-side index')))
    ref = json.load(open(need('REFERENCE_BASELINE.json', 'reference baseline')))
    brief_sha = sha256_file(need('BRIEF.md', 'the canonical brief'))

    A = [doc_id(p['paper_id']) for p in aff['papers']]
    F = [doc_id(p['paper_id']) for p in fre['papers']]

    # --- A1 counts and disjointness
    check('A1.1 affected cohort is exactly %d papers' % N_PER_COHORT, len(A) == N_PER_COHORT,
          'n=%d' % len(A))
    check('A1.2 fresh cohort is exactly %d papers' % N_PER_COHORT, len(F) == N_PER_COHORT,
          'n=%d' % len(F))
    check('A1.3 no paper is in both cohorts', not (set(A) & set(F)),
          'overlap=%s' % sorted(set(A) & set(F)))
    check('A1.4 no duplicate paper inside a cohort',
          len(set(A)) == len(A) and len(set(F)) == len(F))

    # --- A2 id spelling, the doc_doc_ trap
    bad = [p for p in A + F if not DOC_RE.match(p)]
    check('A2.1 every paper id matches ^doc_[0-9]+$', not bad, 'bad=%s' % bad)
    blob = ''
    for f in glob.glob(P(out_dir, '**', '*'), recursive=True):
        if os.path.isfile(f):
            blob += f + '\n'
    check('A2.2 no `doc_doc_` path anywhere in the output tree (FIX-3 defect 1)',
          'doc_doc_' not in blob)

    # --- A3 workspaces
    ws_files = sorted(glob.glob(P(out_dir, 'workspaces', '*', 'ASSIGNMENT.json')))
    check('A3.1 exactly %d workspaces carry an ASSIGNMENT.json' % N_WORKSPACES,
          len(ws_files) == N_WORKSPACES, 'n=%d' % len(ws_files))
    holds, every = {}, []
    for f in ws_files:
        w = os.path.basename(os.path.dirname(f))
        tasks = json.load(open(f))
        ids = [doc_id(t['paper_id']) for t in tasks]
        holds[w] = ids
        every += ids
    check('A3.2 every workspace holds exactly %d readings' % READINGS_PER_WS,
          all(len(v) == READINGS_PER_WS for v in holds.values()),
          str({k: len(v) for k, v in holds.items()}))
    twice = {w: [p for p, n in collections.Counter(v).items() if n > 1] for w, v in holds.items()}
    twice = {w: v for w, v in twice.items() if v}
    check('A3.3 no paper appears twice within one workspace (F-R7)', not twice, str(twice))
    coh = {p: 'affected' for p in A}
    coh.update({p: 'fresh' for p in F})
    unbalanced = {w: sorted({coh[p] for p in v}) for w, v in holds.items()
                  if {coh[p] for p in v} != {'affected', 'fresh'}}
    check('A3.5 every workspace holds papers from BOTH cohorts (cohort is not confounded with '
          'extractor)', not unbalanced, str(unbalanced))
    check('A3.4 total readings == %d' % (N_PER_COHORT * 2 + 2 * N_DUPLICATES_PER_COHORT),
          len(every) == N_PER_COHORT * 2 + 2 * N_DUPLICATES_PER_COHORT, 'n=%d' % len(every))

    # --- A4 every assigned paper present, every cohort paper assigned
    check('A4.1 every assigned paper belongs to a cohort',
          set(every) <= set(A) | set(F), 'orphans=%s' % sorted(set(every) - set(A) - set(F)))
    check('A4.2 every cohort paper is assigned at least once',
          set(A) | set(F) <= set(every), 'unassigned=%s' % sorted((set(A) | set(F)) - set(every)))

    # --- A5 duplicates
    dups = [doc_id(d) for d in idx['duplicates']]
    seen = collections.Counter(every)
    check('A5.1 exactly %d duplicate papers' % (2 * N_DUPLICATES_PER_COHORT),
          len(dups) == 2 * N_DUPLICATES_PER_COHORT, 'n=%d' % len(dups))
    check('A5.2 %d duplicates from each cohort' % N_DUPLICATES_PER_COHORT,
          sum(1 for d in dups if d in set(A)) == N_DUPLICATES_PER_COHORT
          and sum(1 for d in dups if d in set(F)) == N_DUPLICATES_PER_COHORT)
    check('A5.3 every duplicate is read exactly twice',
          all(seen[d] == 2 for d in dups),
          str({d: seen[d] for d in dups if seen[d] != 2}))
    check('A5.4 every non-duplicate is read exactly once',
          all(seen[p] == 1 for p in set(A) | set(F) if p not in set(dups)))
    collide = [d for d in dups
               if any(holds[w].count(d) > 1 for w in holds)
               or len({w for w in holds if d in holds[w]}) != 2]
    check('A5.5 each duplicate sits in TWO DIFFERENT workspaces (F-R7 cannot recur)',
          not collide, 'collisions=%s' % collide)

    # --- A6 brief identity
    shas = {}
    for w in holds:
        f = P(out_dir, 'workspaces', w, 'BRIEF.md')
        if not os.path.exists(f):
            raise PrepError('workspace %s has no BRIEF.md' % w)
        shas[w] = sha256_file(f)
    check('A6.1 the brief is byte-identical in every workspace',
          len(set(shas.values())) == 1, str(sorted(set(shas.values()))))
    check('A6.2 the workspace brief equals the canonical brief',
          set(shas.values()) == {brief_sha}, brief_sha[:16])

    # --- A7 blinding of the workspace tree
    leak_terms = ('COHORT_INDEX', 'affected', 'fault_class', 'C01_', 'C03_', 'ANSWER_KEY',
                  'DO_NOT_SHIP', 'duplicate', 'AUDIT_', 'EVALUATION_CRITERIA', 'persists',
                  # a source path is a cohort label (see build(): packets are staged into in/)
                  'v9_3_packets_repaired', 'tasks_fresh', 'v9_3_run', 'v9_repr',
                  'PACKET_STAGING', 'REFERENCE_BASELINE', 'COVERAGE_MATRIX')
    SKIP_LEAK_SCAN = {'BRIEF.md'}
    leaks = []
    for f in sorted(glob.glob(P(out_dir, 'workspaces', '**', '*'), recursive=True)):
        if not os.path.isfile(f):
            continue
        if os.path.basename(f) in SKIP_LEAK_SCAN:
            continue          # the brief names the forbidden files on purpose, to forbid them
        if os.sep + 'in' + os.sep in f:
            continue          # staged packets are the v9.3 packets verbatim and carry their own
                              # task_id/source_pdf; they are the SAME object for both cohorts
        txt = open(f, 'rb').read().decode('utf8', 'replace')
        for t in leak_terms:
            if t in txt:
                leaks.append('%s: %s' % (os.path.relpath(f, P(out_dir)), t))
    check('A7.1 no workspace file carries cohort, fault class or answer-side terms',
          not leaks, '; '.join(leaks[:8]))
    check('A7.2 the answer-side index is NOT inside any workspace',
          not glob.glob(P(out_dir, 'workspaces', '**', '*DO_NOT_SHIP*'), recursive=True))

    # --- A8 answer-key / reference coverage
    missing_ref = [p for p in A + F if p not in ref['papers']]
    check('A8.1 every cohort paper has a reference record', not missing_ref, str(missing_ref))
    no_fault = [p for p in A if not ref['papers'][p].get('fault_classes')]
    check('A8.2 every AFFECTED paper carries >=1 demonstrated fault class',
          not no_fault, str(no_fault))
    prior = set(ref['prior_paper_ids'])
    check('A8.3 every AFFECTED paper was read in the v9.3 run',
          all(p in prior for p in A), str([p for p in A if p not in prior]))
    check('A8.4 no FRESH paper was read in ANY prior round',
          not [p for p in F if p in prior], str([p for p in F if p in prior]))
    check('A8.5 every FRESH paper has zero prior exported pairs',
          all(ref['papers'][p]['n_pairs'] == 0 for p in F),
          str({p: ref['papers'][p]['n_pairs'] for p in F if ref['papers'][p]['n_pairs']}))

    # --- A9 fault-class coverage
    cov = json.load(open(need('COVERAGE_MATRIX.json', 'coverage matrix')))
    zero = [c for c, spec in FAULT_CLASSES.items()
            if spec['required'] and cov['coverage'].get(c, 0) == 0]
    check('A9.1 every REQUIRED fault class is covered at least once', not zero, str(zero))
    once = sorted(c for c in FAULT_CLASSES if cov['coverage'].get(c, 0) == 1)
    check('A9.2 classes tested only once are declared, not hidden',
          set(once) == set(cov['tested_once']), 'once=%s' % once)

    # --- A10 non-empty, re-parsing outputs
    empties, broken = [], []
    for f in sorted(glob.glob(P(out_dir, '**', '*'), recursive=True)):
        if not os.path.isfile(f):
            continue
        if os.path.getsize(f) == 0:
            empties.append(os.path.relpath(f, P(out_dir)))
        if f.endswith('.json'):
            try:
                json.load(open(f))
            except Exception as e:
                broken.append('%s: %s' % (os.path.relpath(f, P(out_dir)), e))
    check('A10.1 no output file is empty', not empties, str(empties))
    check('A10.2 every output JSON re-parses', not broken, str(broken))

    # --- A11 DISPATCH GATE: packets must be physically present
    missing = []
    for w, ids in holds.items():
        tasks = json.load(open(P(out_dir, 'workspaces', w, 'ASSIGNMENT.json')))
        for t in tasks:
            if t['packet'] != 'in/%s.json' % t['paper_id']:
                missing.append('%s/%s: ASSIGNMENT points outside in/ (%s) -- a source path is a '
                               'cohort label' % (w, t['paper_id'], t['packet']))
                continue
            if not os.path.exists(P(out_dir, 'workspaces', w, t['packet'])):
                missing.append('%s/%s -> workspaces/%s/%s' % (w, t['paper_id'], w, t['packet']))
    ok_pack = check('A11.1 every assigned packet exists on disk', not missing,
                    '%d missing, e.g. %s' % (len(missing), missing[:3]))
    if require_packets and not ok_pack:
        res.append(dict(assertion='A11.2 DISPATCH GATE', passed=False,
                        detail='NOT MET: %d of %d staged packets do not exist. All 50 papers of '
                               'both cohorts must be packeted by ONE run of the FINAL v9.3.1 '
                               'builder (see PACKET_STAGING_DO_NOT_SHIP.json -> build_plan), '
                               'because the patch changes the packet layer and because packets '
                               'built at different times are distinguishable. This stage ERRORS '
                               'rather than dispatching a partial cohort.'
                               % (len(missing), N_PER_COHORT * 2 + 2 * N_DUPLICATES_PER_COHORT)))

    # --- A12 PACKET EVIDENCE: the two arguments that fail silently, and the step order.
    #     These check the STAGED packets, so they are part of the dispatch gate: while packets
    #     are absent they FAIL rather than reporting nothing, because "no packet to check" must
    #     never read as "the check passed" (F-R8, A-24).
    staged = sorted(glob.glob(P(out_dir, 'workspaces', '*', 'in', '*.json')))
    want_staged = N_PER_COHORT * 2 + 2 * N_DUPLICATES_PER_COHORT
    no_repair, no_evidence, no_render, escaped, absent_png, low_dpi = [], [], [], [], [], []
    n_lost = n_directives = 0
    dpis = set()
    pkg_prefix = os.path.relpath(P(out_dir), ROOT) + os.sep
    for f in staged:
        rel = os.path.relpath(f, P(out_dir))
        try:
            pk = json.load(open(f))
        except Exception as e:
            no_evidence.append('%s: unreadable (%s)' % (rel, e))
            continue
        if 'repair' not in pk:
            no_repair.append(rel)
        pe = pk.get('page_evidence')
        if not isinstance(pe, dict) or pe.get('version') != PAGE_EVIDENCE_VERSION:
            no_evidence.append(rel)
            continue
        n_lost += len(pe.get('lost_tables') or [])
        for d in (pe.get('render_directives') or []):
            n_directives += 1
            r = d.get('render')
            if not isinstance(r, dict) or not r.get('path'):
                no_render.append('%s table %s' % (rel, d.get('table')))
                continue
            if not str(r['path']).startswith(pkg_prefix):
                escaped.append('%s table %s -> %s' % (rel, d.get('table'), r['path']))
            elif not os.path.exists(P(r['path'])):
                absent_png.append('%s -> %s' % (rel, r['path']))
            if r.get('dpi') is not None:
                dpis.add(r['dpi'])
                if r['dpi'] < MIN_RENDER_DPI:
                    low_dpi.append('%s table %s at %s dpi' % (rel, d.get('table'), r['dpi']))

    check('A12.1 every staged packet carries a `repair` block (build step 2 ran)',
          len(staged) == want_staged and not no_repair,
          'staged %d/%d; missing repair: %s' % (len(staged), want_staged, no_repair[:5]))
    check('A12.2 every staged packet carries a `page_evidence` block of version %s (build step 3 '
          'ran, and ran AFTER step 2 -- an earlier run would have been overwritten by the repair)'
          % PAGE_EVIDENCE_VERSION,
          len(staged) == want_staged and not no_evidence,
          'staged %d/%d; missing page_evidence: %s' % (len(staged), want_staged, no_evidence[:5]))
    check('A12.3 every render directive carries a rendered PNG path (--render-lost was passed)',
          len(staged) == want_staged and not no_render,
          '%d directives with no render path, e.g. %s' % (len(no_render), no_render[:5]))
    check('A12.4 no render path escapes the package (--cache-dir was passed; the module default '
          'writes to the SHARED repo cache and fails quietly)',
          len(staged) == want_staged and not escaped,
          '%d paths outside %s, e.g. %s' % (len(escaped), pkg_prefix, escaped[:3]))
    check('A12.5 every referenced PNG exists on disk',
          len(staged) == want_staged and not absent_png,
          '%d missing, e.g. %s' % (len(absent_png), absent_png[:3]))
    check('A12.6 every render is at >= %d dpi (the band six auditors read values in)'
          % MIN_RENDER_DPI,
          len(staged) == want_staged and not low_dpi,
          'below band: %s' % low_dpi[:5])
    # and the scan must actually have found something -- zero detections across 50 papers would
    # mean the detector did not run, not that no table was lost. 13 of the 15 adjudicated
    # direction faults sit on a paper whose source table workstream C's detector flags.
    check('A12.7 the detector found at least one lost table across the cohort (zero would mean '
          'it did not run, not that nothing was lost)',
          len(staged) == want_staged and n_lost > 0,
          'lost tables %d over %d staged packets, %d directives' % (n_lost, len(staged),
                                                                   n_directives))


    # --- A13 the EVALUATION LAYER: the criteria and the protocol are published, the named
    # regression controls are in the cohort and will actually be re-read, and the one
    # precondition that costs nothing has not been skipped. Nothing here passes by absence.
    crit_path = P(out_dir, 'EVALUATION_CRITERIA.md')
    prot_path = P(out_dir, 'CONFIRMATION_PROTOCOL.md')
    crit = io.open(crit_path, encoding='utf-8').read() if os.path.exists(crit_path) else ''
    prot = io.open(prot_path, encoding='utf-8').read() if os.path.exists(prot_path) else ''
    check('A13.1 CONFIRMATION_PROTOCOL.md is published and matches its generator byte for byte '
          '(the file is GENERATED; a hand edit is erased by the next build)',
          prot == PROTOCOL_DOC,
          'missing' if not prot else 'drifted from PROTOCOL_DOC by %d bytes'
          % abs(len(prot) - len(PROTOCOL_DOC)))
    check('A13.2 EVALUATION_CRITERIA.md carries the pre-registered amendments 10-15',
          crit.endswith(CRITERIA_AMENDMENTS),
          'absent or drifted -- re-run with --write-docs')
    # every threshold that a scorer could otherwise quietly drop
    TOKENS = ['not assessable` is not a correction', 'direction_fault_mode', 'not_a_fault',
              'present_but_lost_in_packet', 'bad_1000x', '53.35%', '40.88%', '27.97%', '5.95',
              '3.01', '6.93', '1.841', '88.9%', '0.05/12', 'doc_76255/e3/p7', 'doc_57816 e14',
              'doc_13917', 'single-instance, not generalisable', 'single-paper, not generalisable',
              '77.6%', 'PARTIAL', 'CONDITIONAL', 'NO-GO']
    absent_tok = [t for t in TOKENS if t not in crit]
    check('A13.3 every pre-registered threshold, control and verdict token is present in the '
          'criteria document', not absent_tok, 'absent: %s' % absent_tok)
    # the controls must be papers this run will actually re-read, or declared replay-only
    IN_COHORT_CONTROLS = ['doc_76255', 'doc_57816', 'doc_13917']
    REPLAY_ONLY_CONTROLS = ['doc_53924', 'doc_129713']
    check('A13.4 every in-cohort regression control is an AFFECTED paper',
          all(c in A for c in IN_COHORT_CONTROLS),
          'not in affected cohort: %s' % [c for c in IN_COHORT_CONTROLS if c not in A])
    check('A13.5 every in-cohort regression control is assigned to a workspace (a control that is '
          'not re-read is not a control)',
          all(c in set(every) for c in IN_COHORT_CONTROLS),
          'unassigned: %s' % [c for c in IN_COHORT_CONTROLS if c not in set(every)])
    check('A13.6 the replay-only controls are declared as such and NOT silently counted as tested',
          all(c in prot or c in crit for c in REPLAY_ONLY_CONTROLS),
          'undeclared: %s' % [c for c in REPLAY_ONLY_CONTROLS
                              if c not in prot and c not in crit])
    # the bounded intended falls must be attributable: their carrier papers must be in the cohort
    bounded = [p for p, cl in idx['fault_ledger'].items()
               if 'C12_null_edit' in cl or 'C06_wrong_parent_values' in cl]
    check('A13.7 every paper carrying a BOUNDED intended fall (null edit, wrong parent) is in the '
          'affected cohort, so the fall can be attributed rather than excused',
          all(p in A for p in bounded),
          'outside cohort: %s' % sorted(p for p in bounded if p not in A))
    # P1 -- the zero-cost precondition. Reported as NOT RUN rather than passed by absence.
    triage = P(out_dir, 'REPLAY_TRIAGE.json')
    check('A13.8 PRECONDITION P1 (replay triage): the frozen v9.3.1 checker has been run over the '
          'affected 25 and the named controls, and every hard error on a record adjudicated clean '
          'has been triaged',
          os.path.exists(triage),
          'NOT RUN. All three known false positives were found exactly this way and it needs no '
          'extraction, no GPU and no papers. CONFIRMATION_PROTOCOL.md section 2 makes it a '
          'precondition of dispatch, not an analysis step: a rule firing on a correct record '
          'changes what should be dispatched. Expected at %s' % triage)
    check('A13.9 the audit scope floors raised by criteria section 13.3 are stated in the criteria '
          '(>=60 audited fresh records, >=20 affected, 8 duplicate records)',
          all(t in crit for t in ('Audited fresh records rise from 20 to',
                                  'Audited affected records stay at',
                                  'Duplicate-read records rise from 4 to 8')),
          'audit scope floors not stated in criteria section 13.3')

    ok = all(r['passed'] for r in res)
    return res, ok


# =========================================================================================
# build
# =========================================================================================
def build(args):
    print('== stage 1: the affected 25 ==')
    audit_rows = load_audit_rows()
    verified, kinds = verify_ledger(audit_rows)
    print('   ledger: %d claims verified -- %s' % (len(verified), kinds))
    affected, cover, available, target, singly, rows_per_paper = select_affected()
    print('   selected %d affected papers' % len(affected))
    for c in sorted(FAULT_CLASSES):
        print('     %-32s covered %d  (available %d, target %d)'
              % (c, cover[c], available[c], target[c]))
    if singly:
        print('   TESTED ONCE (declared, not hidden): %s' % ', '.join(singly))

    print('== stage 2: the fresh 25 ==')
    prior, per_dir = prior_paper_ids()
    print('   prior papers excluded: %d across %d directories' % (len(prior), len(per_dir)))
    fresh, pool, design = build_fresh_pool(prior | set(affected))
    print('   pool %d eligible unread papers; drew %d (5 per compound-count quintile)'
          % (design['eligible_after_exclusions'], len(fresh)))
    print('   quintile medians %s  (v9.3 fresh-50 used %s)'
          % (design['quintile_medians'], V93_FRESH_QUINTILE_MEDIANS))

    print('== stage 3: the reference baseline ==')
    all_papers = sorted(set(affected) | {r['paper_id'] for r in fresh})
    ref, corpus = reference_baseline(all_papers)
    fa = first_attempt_baseline()
    print('   first-attempt pass rate %.1f%% (%d/%d); ceiling if the four checker defects clear: '
          '%.1f%%' % (fa['rate_pct'], fa['first_attempt_passed'], fa['readings'],
                      fa['ceiling_if_checker_false_failures_vanish_pct']))

    # ---- packet paths. EVERY paper's packet is to be built into ONE directory by ONE builder.
    packet_of, provenance = {}, {}
    for p in affected:
        src = None
        for d in (V93_PACKETS, V93_FRESH_PACKETS):
            if os.path.exists(P(d, p + '.json')):
                src = os.path.join(d, p + '.json')
                break
        if src is None:
            raise PrepError('affected paper %s has no v9.3 packet in %s or %s -- it was read in '
                            'the run, so a missing packet is a real inconsistency and not '
                            'something to skip past' % (p, V93_PACKETS, V93_FRESH_PACKETS))
        pdf = (json.load(open(P(src))) or {}).get('source_pdf')
        packet_of[p] = os.path.join(PACKET_DIR, p + '.json')
        provenance[p] = dict(rebuild_from_v93_packet=src, source_pdf=pdf)
    for r in fresh:
        packet_of[r['paper_id']] = os.path.join(PACKET_DIR, r['paper_id'] + '.json')
        provenance[r['paper_id']] = dict(rebuild_from_v93_packet=None, source_pdf=r['pdf'])

    print('== stage 4: workspaces ==')
    assignments, duplicates = build_workspaces(
        affected, [r['paper_id'] for r in fresh], packet_of)
    print('   %d workspaces x %d readings; %d duplicate papers, each in two different workspaces'
          % (N_WORKSPACES, READINGS_PER_WS, len(duplicates)))

    # ---------------------------------------------------------------- write
    fresh_ids = [r['paper_id'] for r in fresh]
    for p in affected:
        ref[p]['fault_classes'] = sorted(LEDGER[p])
    for p in fresh_ids:
        ref[p]['fault_classes'] = []

    dropped = {}
    for q in sorted(set(AFFECTED_POOL) - set(affected)):
        dropped[q] = dict(
            lead_named=q in LEAD_CANDIDATES,
            classes=sorted(LEDGER[q]),
            covered_instead_by={c: sorted(x for x in affected if c in LEDGER[x])
                                for c in sorted(LEDGER[q])},
            audited_pairs=rows_per_paper.get(q, 0))
    uncovered = {q: {c: v for c, v in d['covered_instead_by'].items() if not v}
                 for q, d in dropped.items()}
    uncovered = {q: v for q, v in uncovered.items() if v}
    if uncovered:
        raise PrepError('dropping these papers leaves a class with no cover: %s' % uncovered)

    write_json(os.path.join(OUT, 'COHORT_AFFECTED_25.json'), dict(
        cohort='affected', n=len(affected),
        selection=('Deterministic greedy set-cover over the demonstrated-fault ledger. Target '
                   'coverage is 2 papers per required fault class, capped by how many papers the '
                   'audited corpus actually demonstrates it on. Ties break on (coverage deficit, '
                   'number of classes, audited rows, doc_id) -- no randomness, so re-running '
                   'cannot change the cohort.'),
        pool=AFFECTED_POOL, pool_size=len(AFFECTED_POOL),
        disclosed_additions=DISCLOSED_ADDITIONS,
        dropped_from_pool=dropped,
        dropped_note=('%d of the %d candidates do not fit in 25 slots. Every class each dropped '
                      'paper carried is covered by at least one SELECTED paper -- asserted at '
                      'build time, and the build fails otherwise. The lead can swap any of these '
                      'back in: `covered_instead_by` names exactly what would then be '
                      'double-covered, and `classes` names what the swap would lose.'
                      % (len(dropped), len(AFFECTED_POOL))),
        papers=[dict(paper_id=p, packet=packet_of[p], fault_classes=sorted(LEDGER[p]),
                     audited_pairs=rows_per_paper.get(p, 0),
                     prior_pairs=ref[p]['n_pairs'],
                     prior_reasoning_bearing=ref[p]['n_reasoning_bearing'])
                for p in affected]))

    write_json(os.path.join(OUT, 'COHORT_FRESH_25.json'), dict(
        cohort='fresh', n=len(fresh), design=design,
        procedure=[
            '1. Universe: every PDF under ~/Documents/github/paper_extract/pdfs_* (8 pools). DOI '
            'parsed from the filename stem before "__", first "_" replaced by "/", lowercased.',
            '2. DOIs deduped across pools; pools visited in sorted order so the winner is '
            'deterministic.',
            '3. Joined to ChEMBL 36 docs on lower(doi); a paper that does not join is excluded.',
            '4. n_compounds = COUNT(DISTINCT compound_records.compound_key) for that ChEMBL '
            'doc_id. This reproduces all 50 recorded v9.3 fresh-cohort values and all 50 doc_ids '
            'exactly; the universe CSV\'s own n_compounds column disagrees on 20 of 50 and is NOT '
            'used.',
            '5. Eligibility 8 <= n_compounds <= 600, as recorded in V93_COHORTS.json["design"].',
            '6. Excluded: every paper read in any prior round (8 task directories) and the 25 '
            'affected papers.',
            '7. Stratified into 5 compound-count quintiles of the post-exclusion pool; 5 drawn '
            'per quintile with random.Random(%d).shuffle over the band sorted by paper_id.' % SEED_FRESH,
        ],
        disclosures=[
            'POOL RECONSTRUCTION IS NOT EXACT. This reconstruction gives %d papers joined to '
            'ChEMBL before exclusions against the %d recorded for the v9.3 fresh draw. The '
            'difference is ~%d papers; 100 of them are the pilot cohort the v9.3 draw excluded '
            'and this one excludes as part of a larger exclusion set. The residual is not '
            'accounted for, and no claim of exact replication is made.'
            % (design['pool_size_reconstructed_before_exclusions'],
               V93_FRESH_POOL_SIZE_RECORDED,
               design['pool_size_reconstructed_before_exclusions'] - V93_FRESH_POOL_SIZE_RECORDED),
            'THE INTENT-RANKING BIAS IS INHERITED, NOT REMOVED. The PDF pools were themselves '
            'populated from the top of a 41,622-paper intent ranking, so drawing uniformly from '
            'the pool does not undo that selection. The rank distribution of this draw is '
            'reported below so the bias is visible rather than assumed away.',
            'THE CORPUS SKEW IS REPRODUCED ON PURPOSE. The existing cohort is 80/100 J Med Chem '
            'with median year 2009 and the v9.3 fresh 50 is 36/50 J Med Chem with median year '
            '2012. A draw engineered to be less skewed would not be "the same way the fresh 50 '
            'were drawn", which is what the comparison requires. The skew of this draw is '
            'measured below and must be read as a limit on generalisation.',
            'NO PACKETS EXIST FOR THESE 25 PAPERS. They must be built with the FINAL v9.3.1 '
            'packet builder after workstreams B-F land, into %s. The gate refuses to declare the '
            'run dispatchable until they are present.' % PACKET_DIR,
        ],
        draw_profile=dict(
            journals=dict(collections.Counter(r['journal'] for r in fresh).most_common()),
            years=sorted(int(r['year']) for r in fresh if r['year']),
            median_year=sorted(int(r['year']) for r in fresh if r['year'])[len(fresh) // 2],
            n_compounds=sorted(r['n_compounds'] for r in fresh),
            rank_new_percentiles=sorted(round(100.0 * r['rank_new'] / 41622, 1)
                                        for r in fresh if r['rank_new']),
        ),
        pool_profile=dict(
            journals=dict(collections.Counter(r['journal'] for r in pool).most_common(8)),
            median_year=sorted(int(r['year']) for r in pool if r['year'])[len(
                [r for r in pool if r['year']]) // 2],
        ),
        papers=[dict(paper_id=r['paper_id'], doi=r['doi'], journal=r['journal'], year=r['year'],
                     n_compounds=r['n_compounds'], quintile=r['quintile'],
                     rank_new=r['rank_new'], pdf=r['pdf'], packet=packet_of[r['paper_id']],
                     title=r['title'][:160])
                for r in fresh]))

    write_json(os.path.join(OUT, 'COHORT_INDEX_DO_NOT_SHIP.json'), dict(
        warning='ANSWER SIDE. Cohort membership, duplicate pairing and demonstrated fault '
                'classes. Never ship into a workspace; the gate asserts it is absent from one.',
        affected=affected, fresh=fresh_ids, duplicates=duplicates,
        duplicate_workspaces={d: sorted(w for w, ids in assignments.items()
                                        if d in [t['paper_id'] for t in ids])
                              for d in duplicates},
        fault_ledger={p: LEDGER[p] for p in affected},
        ledger_claims_verified=verified, ledger_evidence_kinds=kinds))

    write_json(os.path.join(OUT, 'REFERENCE_BASELINE.json'), dict(
        note='Per-PAPER reference values, measured from the v9.3 run before the patch. The unit '
             'of comparison is the paper (Amendment 6): a pair-keyed join would measure only the '
             'pairs the patch does not change.',
        corpus=corpus, first_attempt=fa, papers=ref,
        prior_paper_ids=sorted(prior), prior_task_dirs=per_dir))

    # coverage matrix
    cov = {c: sum(1 for p in affected if c in LEDGER[p]) for c in FAULT_CLASSES}
    tested_once = sorted(c for c in FAULT_CLASSES if cov[c] == 1)
    write_json(os.path.join(OUT, 'COVERAGE_MATRIX.json'), dict(
        # sorted explicitly: `available` is built by iterating sets, whose insertion order
        # varies with Python's per-process string hash seed. The VALUES never varied, but the
        # key order did, so two identical builds produced two different file hashes -- which
        # would defeat any later claim that the cohort is reproducible.
        coverage={c: cov[c] for c in sorted(cov)},
        available_in_pool={c: available[c] for c in sorted(FAULT_CLASSES)},
        target={c: target[c] for c in sorted(target)},
        tested_once=tested_once,
        matrix={p: sorted(LEDGER[p]) for p in affected}))

    with open(P(OUT, 'COVERAGE_MATRIX.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        classes = sorted(FAULT_CLASSES)
        w.writerow(['paper_id'] + classes + ['n_classes', 'audited_pairs'])
        for p in affected:
            w.writerow([p] + ['1' if c in LEDGER[p] else '' for c in classes]
                       + [len(LEDGER[p]), rows_per_paper.get(p, 0)])
        w.writerow(['TOTAL'] + [cov[c] for c in classes] + ['', ''])

    # human-readable matrix
    lines = ['# v9.3.1 confirmation — fault-class coverage matrix (AFFECTED 25)', '',
             'Every cell is a fault DEMONSTRATED on that paper, with the finding that '
             'demonstrated it recorded in `COHORT_INDEX_DO_NOT_SHIP.json`. CSV-backed claims are '
             'verified against `AUDIT_CONSOLIDATED_200.csv` at build time; a mismatch is a build '
             'error, not a warning.', '',
             '| class | what it is | papers | fix under test |', '|---|---|---:|---|']
    for c in sorted(FAULT_CLASSES):
        spec = FAULT_CLASSES[c]
        lines.append('| `%s`%s | %s | **%d** | %s |'
                     % (c, '' if spec['required'] else ' *(secondary)*',
                        spec['label'], cov[c], spec['fix']))
    lines += ['', '## Paper x class', '',
              '| paper | classes | audited pairs |', '|---|---|---:|']
    for p in affected:
        lines.append('| `%s` | %s | %d |' % (p, ', '.join(sorted(LEDGER[p])),
                                             rows_per_paper.get(p, 0)))
    lines += ['', '## Tested once — a disclosed limitation, not a gap to be papered over', '']
    if tested_once:
        for c in tested_once:
            lines.append('- **`%s`** — the audited corpus demonstrates this on exactly %d paper. '
                         'Its criterion-2 verdict is `single-instance, not generalisable` '
                         'whatever the confirmation returns.'
                         % (c, available[c]))
    else:
        lines.append('- none: every class is tested on at least two papers.')
    lines += ['', '## Disclosed additions to the lead\'s candidate list', '']
    for p, why in sorted(DISCLOSED_ADDITIONS.items()):
        lines.append('- **`%s`**%s — %s' % (p, ' (SELECTED)' if p in affected else ' (not selected)', why))
    write_text(os.path.join(OUT, 'COVERAGE_MATRIX.md'), '\n'.join(lines) + '\n')

    # brief + workspaces
    brief_text = BRIEF.format(nws=N_WORKSPACES, out=OUT)
    canonical = write_text(os.path.join(OUT, 'BRIEF.md'), brief_text)
    for w, tasks in sorted(assignments.items()):
        wdir = os.path.join(OUT, 'workspaces', w)
        os.makedirs(P(wdir, 'in'), exist_ok=True)
        os.makedirs(P(wdir, 'out'), exist_ok=True)
        write_json(os.path.join(wdir, 'ASSIGNMENT.json'), tasks)
        write_text(os.path.join(wdir, 'BRIEF.md'), brief_text)
    if len({sha256_file(P(OUT, 'workspaces', w, 'BRIEF.md')) for w in assignments}) != 1:
        raise PrepError('the brief is not identical across workspaces')

    # ---- stage packets into each workspace's own in/, so no path reveals a cohort
    os.makedirs(P(PACKET_DIR), exist_ok=True)
    staged, unstaged = [], []
    for w, tasks in sorted(assignments.items()):
        for t in tasks:
            src = P(packet_of[t['paper_id']])
            dst = P(OUT, 'workspaces', w, 'in', t['paper_id'] + '.json')
            if os.path.exists(src):
                shutil.copy2(src, dst)
                staged.append(dict(workspace=w, paper_id=t['paper_id'],
                                   sha256=sha256_file(dst)[:16]))
            else:
                unstaged.append(dict(workspace=w, paper_id=t['paper_id']))
    write_json(os.path.join(OUT, 'PACKET_STAGING_DO_NOT_SHIP.json'), dict(
        note='Which source each staged packet came from. ANSWER SIDE: the source directory is '
             'the cohort label. Never ship into a workspace.',
        staged=staged, n_staged=len(staged),
        not_yet_built=unstaged, n_not_yet_built=len(unstaged),
        provenance=provenance,
        build_plan=[
            'ALL 50 packets, both cohorts, must be built by ONE run of the FINAL v9.3.1 builder '
            'into %s. Reusing the affected cohort\'s original v9.3 packets would leave the '
            'packet-layer fix (render directives for a lost table) untested on the 25 papers '
            'chosen to test it, and would make the two cohorts distinguishable by packet '
            'metadata.' % PACKET_DIR,
            '1. python3 experiments/covalentformer/v9/build_v9_tasks.py '
            '--pdfs <a directory holding the 50 source PDFs named in `provenance`> '
            '--out %s_raw --chembl-db %s' % (PACKET_DIR, CHEMBL_DB),
            '2. python3 experiments/covalentformer/v9_3_1/packet_repair.py '
            '--tasks %s_raw --out %s  (the FINAL v9.3.1 version, after workstreams B-F land)'
            % (PACKET_DIR, PACKET_DIR),
            '3. python3 experiments/covalentformer/v9_3_1/page_render.py '
            '--scan %s --annotate-out %s '
            '--out %s/table_loss_report.json '
            '--render-lost --dpi %d '
            '--cache-dir %s/render'
            % (PACKET_DIR, PACKET_DIR, OUT, RENDER_DPI, OUT),
            '3a. `--render-lost` is REQUIRED. Without it the render directives are written but '
            'NO PNG is produced, so the packets look correct and the evidence the confirmation '
            'exists to test is absent. Gate assertion A12.3 fails if a directive carries no '
            'render path.',
            '3b. `--cache-dir` is REQUIRED, and it is the argument that fails QUIETLY. The '
            'module default is the shared repo cache data/v9_3_1/render/, which would leave '
            'every packet\'s render.path pointing OUTSIDE this package -- a package that looks '
            'complete and is not self-contained. Gate assertion A12.4 fails if any render path '
            'escapes %s.' % OUT,
            '3c. ORDER IS LOAD-BEARING: step 3 must run AFTER step 2. Run it first and the '
            'directives sit on pre-repair text. The ordering is also self-enforcing in the form '
            'given above: step 2 writes %s from %s_raw, so a page_evidence block written before '
            'the repair is overwritten by it. Gate assertions A12.1 and A12.2 require BOTH the '
            'repair block and a page_evidence block in the FINAL packet, which only the correct '
            'order produces.' % (PACKET_DIR, PACKET_DIR),
            '3d. page_render resolves PDFs itself, from each packet\'s `source_pdf` basename '
            'over ~/Documents/github/paper_extract and data/v9_3_run/pdfs_fresh. Workstream C '
            'confirms ALL 50 `provenance` basenames resolve, so step 1\'s single-directory PDF '
            'staging is needed only for the ChEMBL-side task build, not for rendering. If the '
            'PDFs are moved for provenance reasons, note that the roots are a MODULE CONSTANT '
            '(page_render.PDF_ROOTS), not a flag, so a move needs a code change -- which is '
            'workstream C\'s file, not this one.',
            '3e. page_render does not read this staging file and does not need to: it keys off '
            '`task_id` / `source_pdf` and is blind to cohort labels, so it cannot reintroduce '
            'G-1, where a path was itself a cohort label. It adds one `page_evidence` block plus '
            'three keys on already-shipped stub table objects and touches nothing else.',
            '4. re-run this script: it stages the packets into every workspace in/ and re-runs '
            'the gate. The gate must reach 0 failures before anything is dispatched, and '
            'dispatch still requires the lead\'s explicit approval.',
        ]))
    print('   staged %d packets into workspace in/ dirs; %d still to be built'
          % (len(staged), len(unstaged)))

    # criteria
    class_rows = []
    for c in sorted(FAULT_CLASSES):
        spec = FAULT_CLASSES[c]
        class_rows.append('| `%s` | %s | %d | %s |' % (c, spec['label'], cov[c], spec['fix']))
    class_table = ('| class | fault | papers | fix under test |\n|---|---|---:|---|\n'
                   + '\n'.join(class_rows))
    adverse = collections.Counter()
    for r in audit_rows:
        for col, val in (('numeric_direction', 'bad'), ('numeric_units', 'bad'),
                         ('numeric_values', 'bad'), ('identity_product', 'contradicted'),
                         ('identity_parent', 'contradicted'),
                         ('structural_consistency', 'no_change'),
                         ('structural_consistency', 'wrong_change'),
                         ('structural_consistency', 'extra_change'),
                         ('attribution', 'incorrect'), ('faithfulness', 'unsupported'),
                         ('faithfulness', 'overstated'),
                         ('applicability', 'different_modification')):
            if r[col] == val:
                adverse['%s = %s' % (col, val)] += 1
    audit_rates = '\n'.join('| `%s` | %d |' % (k, v) for k, v in sorted(adverse.items()))
    write_text(os.path.join(OUT, 'EVALUATION_CRITERIA.md'), criteria_doc(dict(
        date='2026-12-20', corpus=corpus, fa=fa, class_table=class_table,
        audit_rates=audit_rates)))

    write_text(os.path.join(OUT, 'CONFIRMATION_PROTOCOL.md'), PROTOCOL_DOC)

    write_text(os.path.join(OUT, 'PREPARATION_FINDINGS.md'), FINDINGS.format(
        pool_recon=design['pool_size_reconstructed_before_exclusions'],
        pool_elig=design['eligible_after_exclusions'],
        pool_recorded=V93_FRESH_POOL_SIZE_RECORDED,
        fa_rate=fa['rate_pct'], fa_ceil=fa['ceiling_if_checker_false_failures_vanish_pct'],
        n_dropped=len(dropped)))

    write_json(os.path.join(OUT, 'MANIFEST.json'), dict(
        built='2026-12-20', seeds=dict(fresh=SEED_FRESH, assignment=SEED_ASSIGN),
        workspaces=N_WORKSPACES, readings_per_workspace=READINGS_PER_WS,
        brief_sha256=sha256_file(canonical),
        inputs={k: sha256_file(P(k))[:16] for k in (AUDIT_CSV, RUN_EXPORT, UNIVERSE_CSV)},
        state='PREPARED, NOT DISPATCHED. No extraction has been run and none is authorised.'))
    return assignments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--write-docs', action='store_true',
                    help='regenerate EVALUATION_CRITERIA.md and CONFIRMATION_PROTOCOL.md from '
                         'their generators and re-run the gate. Touches NOTHING else: no cohort, '
                         'no workspace, no packet, and it cannot dispatch.')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    try:
        if a.write_docs:
            # regenerate ONLY the two evaluation documents. The criteria template needs the
            # build context for sections 1-9, so those are preserved from the published file and
            # only the generated amendment block is re-applied.
            crit_path = os.path.join(a.out, 'EVALUATION_CRITERIA.md')
            cur = io.open(crit_path, encoding='utf-8').read()
            head = cur.split(CRITERIA_AMENDMENTS)[0] if CRITERIA_AMENDMENTS in cur else cur
            write_text(crit_path, apply_supersessions(head) + CRITERIA_AMENDMENTS)
            write_text(os.path.join(a.out, 'CONFIRMATION_PROTOCOL.md'), PROTOCOL_DOC)
            print('   rewrote EVALUATION_CRITERIA.md and CONFIRMATION_PROTOCOL.md '
                  '(cohort, workspaces and packets untouched)')
        elif not a.gate_only:
            build(a)
        print('\n== gate ==')
        res, ok = gate(a.out)
    except PrepError as e:
        print('\nPREPARATION ERROR (refusing to continue with a partial result):\n  %s' % e,
              file=sys.stderr)
        return 2
    for r in res:
        print('  [%s] %s%s' % ('PASS' if r['passed'] else 'FAIL', r['assertion'],
                               ('  -- ' + r['detail']) if r['detail'] and not r['passed'] else ''))
    write_json(os.path.join(a.out, 'ASSERTIONS.json'), dict(
        all_passed=ok, n=len(res), results=res,
        note='A11.2 DISPATCH GATE failing means the cohort is correctly built but the fresh-25 '
             'packets do not exist yet. Nothing may be dispatched while any assertion fails, and '
             'dispatch requires the lead\'s explicit approval regardless.'))
    print('\n%d/%d assertions passed' % (sum(1 for r in res if r['passed']), len(res)))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
