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
import json
import os
import random
import re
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
NEW_PACKET_DIR = os.path.join(OUT, 'tasks_fresh25')   # where the fresh-25 packets MUST be built

SEED_FRESH = 25122026
SEED_ASSIGN = 20261220
N_PER_COHORT = 25
N_WORKSPACES = 12
N_DUPLICATES_PER_COHORT = 5
READINGS_PER_WS = 5     # 12 x 5 = 60 = 50 primaries + 10 duplicates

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
        csv_col=None, required=True,
        fix='workstream C: rendered-page access + loss-class detector (page_render.py)'),
    'C02_table_loss_vector': dict(
        label='Pure-vector table lost from the packet (no embedded image, glyphs are drawings)',
        csv_col=None, required=True,
        fix='workstream C: vector branch of the loss-class detector'),
    'C03_unit_1000x': dict(
        label='1,000x unit fault (micro sign lost; uM printed/stored as mM)',
        csv_col='numeric_units', csv_val='bad', required=True,
        fix='workstreams B+E: unit enforcement + unit_suspect propagation to the export'),
    'C04_direction_reversed': dict(
        label='Outcome direction REVERSED against the printed table',
        csv_col='numeric_direction', csv_val='bad', required=True,
        fix='workstream B: direction semantics (direction anchored to the number)'),
    'C05_direction_flattened': dict(
        label='Real change flattened to `unchanged`, usually with no value recorded',
        csv_col='numeric_direction', csv_val='bad', required=True,
        fix='workstream B: additive direction enum (`unverifiable`/`not_stated`)'),
    'C06_wrong_parent_values': dict(
        label="values_before taken from a different compound's table row",
        csv_col='numeric_values', csv_val='bad', required=True,
        fix='workstream E: assert values_before comes from parent_label\'s own row (A-28)'),
    'C07_product_contradicted': dict(
        label='Mapped product structure contradicted by the paper',
        csv_col='identity_product', csv_val='contradicted', required=True,
        fix='workstream F: identity review-first policy'),
    'C08_stereo_fault': dict(
        label='Stereochemistry asserted, erased, half-specified or given the wrong hand',
        csv_col=None, required=True,
        fix='workstream F: identity review-first policy + CIP-vs-printed-column check'),
    'C09_constructed_quote': dict(
        label='`change_quote` constructed rather than verbatim (rule 5 uncheckable)',
        csv_col=None, required=True,
        fix='workstream D: contract + checker (forbid constructed quotes / require raw cell text)'),
    'C10_attribution_episode_wide': dict(
        label='Episode-wide `source_remove` attribution error (rule 9e)',
        csv_col='attribution', csv_val='incorrect', required=True,
        fix='workstream D: contract worked example for rule 9e'),
    'C11_ordered_mapping': dict(
        label='Ordered ("respectively") mapping where printed order is wrong or counts mislead',
        csv_col=None, required=True,
        fix='workstreams D+E: rule 8c widening + order_counts/order_corroboration propagation'),
    'C12_null_edit': dict(
        label='parent_smiles == product_smiles byte-for-byte with a non-zero delta',
        csv_col='structural_consistency', csv_val='no_change', required=True,
        fix='workstream E: cardinality / null-edit assertion'),
    'C13_salt_stoichiometry': dict(
        label='Salt / counterion state inconsistent between the pair\'s two legs',
        csv_col=None, required=False,
        fix='workstream F: identity review-first policy'),
    'C14_formula_line_unreliable': dict(
        label='Printed elemental formula contradicts the named compound (mass is right)',
        csv_col=None, required=False,
        fix='workstream F: validate formula-vs-mass, not formula-vs-SMILES (A-27)'),
    'C15_quote_swallows_furniture': dict(
        label='Verbatim quote swallows page furniture or a whole table and still passes',
        csv_col=None, required=False,
        fix='workstream D: quote-length / table-boundary guard'),
    'C16_undeclared_threshold': dict(
        label='Undeclared significance threshold or paraphrase error inside one record',
        csv_col=None, required=False,
        fix='workstream D: contract'),
}

# paper -> {class: cite}
LEDGER = {
    'doc_98319': {'C03_unit_1000x': 'A-20 (a01 /e0/p5 /e3/p16; a06 /e0/p5 /e4/p18, both rendered the header at 400 dpi); 5 numeric_units=bad rows; 125 unit_suspect outcome rows',
                  'C01_table_loss_raster': 'F-R59 / A-20: the IC50 header reached the packet as "mM"'},
    'doc_73823': {'C03_unit_1000x': 'lead-confirmed uM printed as mM; 1 numeric_units=bad row; 30 unit_suspect outcome rows'},
    'doc_52902': {'C03_unit_1000x': 'A-20: before=0.083 (uM), after=12 (nM), `units` field EMPTY -- a latent 145x; a01 recovered 0.083->0.012 uM from the image-only Table 2',
                  'C01_table_loss_raster': 'A-20: Table 2 is image-only'},
    'doc_13344': {'C03_unit_1000x': '262 unit_suspect outcome rows, the largest carrier in the run',
                  'C05_direction_flattened': '2 numeric_direction=bad rows',
                  'C08_stereo_fault': 'A-10 (a04 e3/p5: Table 4 prints conf=R, product SMILES encodes S, CIP checked in both frames); a05 e2/p8; a06+a01 e1/p23; spiroglumide centre undefined in the product across all 77 pairs',
                  'C11_ordered_mapping': 'A-5: "respectively" clause with inverted adjectives, caught by rule 8c',
                  'C12_null_edit': '1 structural_consistency=no_change row',
                  'C15_quote_swallows_furniture': 'A-7: e2/p9 swallows Scheme 1 caption, masthead and copyright line',
                  'C16_undeclared_threshold': 'lead-confirmed undeclared significance threshold inside one record, plus a paraphrase error',
                  'C01_table_loss_raster': 'A-8 (a04): renders from the PDF at 3x zoom'},
    'doc_60171': {'C04_direction_reversed': 'A-21 (a05 e4/p6): recorded `increase`; recovered Table 2 gives the enzyme-to-cell shift FALLING 180 -> 136',
                  'C05_direction_flattened': '1 numeric_direction=bad row',
                  'C01_table_loss_raster': 'A-21: found only because the auditor recovered an image-only table',
                  'C15_quote_swallows_furniture': 'F-R15: 4 of 9 unit-bearing rows lost in repair'},
    'doc_124288': {'C04_direction_reversed': 'A-14/A-21 (a02 e3/p1): CLi recorded `increase`; Table 6 gives 2.5 -> 1.8, a decrease. Absolute threshold misread as a pairwise comparison',
                   'C01_table_loss_raster': 'A-14: Table 2 + Table 6 raster, recovered at 190-200 dpi',
                   'C07_product_contradicted': 'A-13 (a02 e0/p12): undeclared 2-phenyl deletion and 6,7-dimethoxy addition'},
    'doc_129493': {'C05_direction_flattened': 'A-9 (a04 e3/p5: Table 1 prints p-ERK 45 -> 73 nM, recorded `unchanged`); A-14 (a02 e3/p4: 45 -> 92 nM and SOS1 3.8 -> 10 nM); 2 numeric_direction=bad rows',
                   'C01_table_loss_raster': 'A-8/A-14: Tables 1-2 raster; the rendered table also resolved a paper-internal contradiction'},
    'doc_97455': {'C05_direction_flattened': 'A-14 (a02 e3/p0): `unchanged` from "no significant increase in binding"; Table 3 (an image) gives 6.1 -> 8.6 uM',
                  'C01_table_loss_raster': 'A-14: Table 3 is an image'},
    'doc_13917': {'C05_direction_flattened': 'A-33 (a09 e5/p1): rendered Table 2 gives EC25 4.3 -> 1.4 uM, a 3x decrease, recorded `unchanged` with no values; 2 numeric_direction=bad rows',
                  'C02_table_loss_vector': 'A-29 (a09, instrumented): p.6 has 0 embedded images, 1,073 vector drawing objects, 1,102 text characters; a text search for "4Cl-Ph" or "1.4" returns nothing',
                  'C01_table_loss_raster': 'A-8 (a04): the paper_note says 21 of 29 pairs lost value_after; a04 reports all 21 recoverable'},
    'doc_121876': {'C02_table_loss_vector': 'A-23 (a06): apcin Table 1 is a pure VECTOR table with zero embedded images, yet the packet dropped it',
                   'C05_direction_flattened': 'A-33 (a09 e2/p0): `unchanged` on both endpoints where the rendered Table 1 shows 52%@300 / 40%@300 and NA -- no IC50 exists for either compound; 1 numeric_direction=bad row',
                   'C03_unit_1000x': '1 numeric_units=bad row',
                   'C07_product_contradicted': 'F-R27: `6`, `6a`, `6b` are three different compounds and `6` is NOT the parent of 6a/6b; ambiguous_labels and repair.flags both EMPTY'},
    'doc_72701': {'C05_direction_flattened': 'A-35 (a07 e2/p9): `unchanged` where the rendered Table 1 gives 38.90 -> 16.64 nM, a 2.3x improvement; 1 numeric_direction=bad row',
                  'C01_table_loss_raster': 'F-R29: the whole 39-compound four-kinase matrix lost; 25 of 35 pairs carry a direction read off a prose adjective',
                  'C11_ordered_mapping': 'F-R19: the "respectively" list maps three ENDPOINTS to three values, not compounds to substituents -- rule 8c as written does not cover it',
                  'C15_quote_swallows_furniture': 'F-R16: four quotes ran through a page break into footnotes'},
    'doc_57816': {'C05_direction_flattened': 'A-35 (a07 e15/p0): anchored to "potency" rather than to the number; 1 numeric_direction=bad row',
                  'C01_table_loss_raster': 'A-1 (a00): 18 absent tables'},
    'doc_45103': {'C05_direction_flattened': '1 numeric_direction=bad row',
                  'C01_table_loss_raster': 'F-R8: caption-only table loss with NO flag at all -- the silent case'},
    'doc_122084': {'C05_direction_flattened': '1 numeric_direction=bad row'},
    'doc_16342': {'C05_direction_flattened': '1 numeric_direction=bad row',
                  'C01_table_loss_raster': 'A-1/A-8/A-14: Tables 1-4 are images, confirmed by a00, a04 and a02 independently',
                  'C07_product_contradicted': '2 identity_product=contradicted rows',
                  'C08_stereo_fault': 'A-4 (a00): oximes 62/64 are an E/Z mixture (NMR doubled ~70:30) and the mapping asserts one geometry',
                  'C16_undeclared_threshold': 'A-18: 28 is thieno[2,3-d] in Results and [2,3-b] in Scheme and Experimental'},
    'doc_17246': {'C06_wrong_parent_values': 'A-2/A-22 (a00 AND a05, independently, e0/p14): values_before are compound 1\'s Table 6 values while the recorded parent is 14 -- breast wrong by 5x. The outcome_note was carried over from the 13 sibling pairs whose parent IS 1. 1 numeric_values=bad row',
                  'C07_product_contradicted': 'A-35 (a07 e2/p2; a01 e2/p4; a05 e1/p2 -- THREE different pairs of this one paper): acetoxy encoded as acetyl, two oxygens short. 3 identity_product=contradicted rows',
                  'C08_stereo_fault': 'A-4 (a00): the hydrazone geometry is asserted and the paper does not assign it',
                  'C14_formula_line_unreliable': 'A-27 (a05): the trivial name says diacetyl, everything else says diacetoxy',
                  'C01_table_loss_raster': 'F-R35 (x06): the repaired objects for Tables 1 and 2 dropped EVERY IC50 column; 23 pairs survive only in tables_original'},
    'doc_16893': {'C10_attribution_episode_wide': 'A-22: SIX auditors (a00, a01, a02, a05, a06, a07) on pairs p8, p9, p11, p17, p19, p23 -- e4 `source_remove: reported` where the authors made the Zn complexes themselves. 10 attribution=incorrect rows. Reproduces across an independent second reading, so it is contract comprehension, not a slip',
                  'C07_product_contradicted': 'A-2/A-22 (a00 AND a05, both by exact formula arithmetic, e3/p37): the mapped product drops both -OCH2CH2- spacers; the record\'s "5R2" is structurally 5Q2. 4 identity_product=contradicted rows',
                  'C12_null_edit': '1 structural_consistency=no_change row; also a bare [Zn] product',
                  'C15_quote_swallows_furniture': 'A-7/A-17: the objective_quote dumps the IOP and ocular-distribution tables mid-sentence'},
    'doc_8136': {'C12_null_edit': 'A-32 (a09 e5/p3, byte-identical SMILES carrying a 4.3x dopamine-binding loss); a01 e5/p0; a07 e7/p0. 3 structural_consistency=no_change rows',
                 'C08_stereo_fault': 'A-15 (a02 e6/p4): only one of two ring-fusion centres defined, so VI-13/VI-14, VII-15/VII-16 ((+)/(-)-PHNO) and trans/cis VI-17 collapse onto two strings -- four separately assayed compounds',
                 'C07_product_contradicted': '2 identity_product=contradicted rows',
                 'C16_undeclared_threshold': 'A-32: episode_id doc_8136__ep4 against pair_uid doc_8136/e5/* -- a join on episode number silently mismatches'},
    'doc_47097': {'C12_null_edit': 'A-32 (a01 e1/p1): byte-identical parent/product. 1 structural_consistency=no_change row',
                  'C07_product_contradicted': '1 identity_product=contradicted row',
                  'C08_stereo_fault': 'A-5: pair_basis applied inconsistently within one submission on the same table and same stated parent',
                  'C16_undeclared_threshold': 'A-18: "3,5-" printed twice where Table 1 says 3,4-'},
    'doc_83963': {'C12_null_edit': 'A-4 (a00 e3/p5): a chiral-resolution pair with parent_smiles == product_smiles byte-for-byte and a non-zero delta. 1 structural_consistency=no_change row',
                  'C08_stereo_fault': 'A-4: resolution pairs need stereo-aware mapping or exclusion',
                  'C05_direction_flattened': 'F-R23 (x03): 5 pairs with no outcome because the tables holding every value were lost while the prose states directions'},
    'doc_110994': {'C08_stereo_fault': 'A-15 (a02 e2/p0): parent 12 recorded as (S); the paper says "racemic compound 12", Table 2 draws no stereobond (checked at 900 dpi) and the BOUND enantiomer is (R)',
                   'C01_table_loss_raster': 'F-R43 (x17): both SAR tables lost (image tables) while Tables 3-5 (ADME/PK) survived -- the reverse of what extraction needs; 4 of 10 compounds have no number anywhere',
                   'C16_undeclared_threshold': 'F-R40: POC assay conditions change mid-paper (3 h / 5 uM -> 15 min / 3 uM) so compound 8 carries two non-comparable values'},
    'doc_76467': {'C09_constructed_quote': 'A-26 (a06): a CONSTRUCTED change_quote -- "Table 1, compd/R columns: 43, R = H; 64, R = 4-NHSO2Me" -- on which rule 5 cannot be checked at all. The single most important external-readiness finding in the audit',
                  'C08_stereo_fault': 'A-4 (a00): the 5-arylidenes, where the authors say "observe E- and Z- isomers separately", are mapped with one geometry asserted',
                  'C16_undeclared_threshold': 'A-13 (a04 e2/p37): the recorded reasoning is about an ester->amide isostere; the pair is a lactam RING EXPANSION, admitted in pair_note yet all three levels still attached'},
    'doc_17443': {'C09_constructed_quote': 'A-26 (a06): constructed change_quote of the same shape as doc_76467\'s',
                  'C11_ordered_mapping': 'F-R37 (x06): one sentence maps "both compounds 7 and 28" onto ELEVEN numbers; reading by order gets 5 of 11 parents wrong. Table 1\'s sequence column settles every case and the 2-vs-11 count mismatch is what flagged it',
                  'C15_quote_swallows_furniture': 'F-R36 (x06): paper_text splices all 48 rows of Table 1 into the middle of a reasoning sentence; verbatim, checker-clean, unusable',
                  'C03_unit_1000x': '6 unit_suspect outcome rows',
                  'C16_undeclared_threshold': 'A-18: 51\'s regiochemistry -- Tables/Results say piperidine-2-carbonyl, Experimental and NMR say isonipecotyl, MS cannot discriminate'},
    'doc_129713': {'C11_ordered_mapping': 'A-5 (a00): the "respectively" list is printed in an order THE STRUCTURES REFUTE; the extractor rejected the printed order and mapped by fluorine count, and Table 1\'s drawn R groups plus the Experimental names prove the extractor right and the paper wrong',
                   'C01_table_loss_raster': 'A-1 (a00): Table 1 is an image'},
    'doc_76255': {'C10_attribution_episode_wide': 'A-13 (a04 e3/p7): `reported` where the work is the authors\' own. 1 attribution=incorrect row -- the ONLY confirmed instance outside doc_16893, which is why it is here',
                  'C11_ordered_mapping': 'A-12 (a04 e3/p7): deliberately reverses the paper\'s printed "52 vs 53" order to follow the named change and declares the reversal in episode_note -- the CORRECT handling, and the control case for this class',
                  'C01_table_loss_raster': 'A-8 (a04): renders from the PDF'},
    'doc_10058': {'C13_salt_stoichiometry': 'lead-confirmed salt-form stoichiometry fault',
                  'C05_direction_flattened': 'F-R13 (x18): compound 39\'s 5-HT1A cell destroyed; every available value is a fabrication and `unchanged` would read downstream as a measurement, so the outcome was dropped',
                  'C01_table_loss_raster': 'F-R14: Table II/III R1 column is ditto marks with numeric columns de-interleaved and the running head spliced in (cost 2 pairs)',
                  'C03_unit_1000x': '1 unit_suspect outcome row'},
    'doc_129458': {'C14_formula_line_unreliable': 'A-35 (a07) + A-7 (a00): the SAME formula (C29H27N5O6) printed for five different compounds 10j-10n with five different masses; the printed MASSES match the recorded structures to +-0.01',
                   'C15_quote_swallows_furniture': 'A-16: outcome language in change_quote (rule 9 vs rule 2 conflict)'},
    'doc_52754': {'C14_formula_line_unreliable': 'A-27 (a05): 5d\'s Anal. formula is not the named compound, though the found percentages are'},
    'doc_113700': {'C01_table_loss_raster': 'F-R24 (x03) + A-14 (a02): all three SAR tables gone -- the objects at those indices hold running prose from the facing column plus the publisher\'s download watermark AS DATA CELLS. 62 of 75 labels unattached; the whole paper yields three numbers attachable to a compound',
                   'C11_ordered_mapping': 'A-19/F-R20 (a02, verified at codepoint level): compound ranges printed with U+2212 MINUS, "(5m-5p)"; 2 pairs lost to it',
                   'C05_direction_flattened': 'F-R23 (x03): 28 null-valued outcomes decided by an unwritten rule the extractor invented'},
    'doc_126343': {'C01_table_loss_raster': 'F-R3 (x05): three of four SAR tables have NO data rows in BOTH tables and tables_original, and the object labelled "table 3" duplicates Table 4\'s rows. 9 conversions lost outright, ~34 pairs recorded with no substituent and no value',
                   'C16_undeclared_threshold': 'F-R6: the paper mislabels the 7-CH3 compound "25c" (Table 4 says 25b) and gives 25g as 248.2 nM against the table\'s 348.2'},
    'doc_98458': {'C01_table_loss_raster': 'F-R29 (x07): all four data tables reduced to footnotes',
                  'C07_product_contradicted': '1 structural_consistency=extra_change row'},
    'doc_104130': {'C01_table_loss_raster': 'F-R29 (x07): both tables rebuilt with R-group columns but NO value column at all; 4 pairs lost to compound 9\'s absence from compound_labels',
                   'C16_undeclared_threshold': '1 faithfulness=overstated row'},
    'doc_66602': {'C11_ordered_mapping': 'F-R1/F-R20 (x05): compound ranges printed with U+2212; FOUR spurious rule-2 errors fired on pairs that were read correctly, and the checker\'s own suggested remedy is blocked by the same bug',
                  'C15_quote_swallows_furniture': 'F-R1: the first-attempt failure was resolved exactly as the contract prescribes, with a second quote span'},
    'doc_14086': {'C08_stereo_fault': 'F-R56 (x15) + A-8 (a04): the labels carry real R/S descriptors and alpha prints as capital R, so "9R" means 9-alpha. In doc_14086 a genuine CIP R and an alpha-printed-as-R occur IN THE SAME STRING',
                  'C01_table_loss_raster': 'A-8 (a04): a hand-rebuilt truncated table; F-R55 names doc_14086 as the intact-table control against doc_116311\'s 20x yield loss'},
    'doc_128818': {'C03_unit_1000x': 'A-3 (a00): Fig. 3 gives AV-2 hBACE-1 IC50 = 254 uM while section 2.3.4 of the SAME PAPER says "(IC50: 0.254 uM)". A text-only extractor takes the prose and is 1000x off. The record escaped only because it recorded no outcome -- so unit_suspect is catching a real defect in the published literature',
                   'C07_product_contradicted': 'A-13 (a02 e0/p12): undeclared 2-phenyl deletion and 6,7-dimethoxy addition; 1 identity_parent=contradicted row',
                   'C01_table_loss_raster': 'A-13/A-29: AV-2\'s structure AND its three IC50 values exist only in Fig. 3, which the packet dropped',
                   'C09_constructed_quote': 'F-R25 (x04): all 28 change_quotes carry an IC50 inline, so this paper is where the contract/checker rule-9 disagreement is measurable WITHIN one extractor against doc_13917'},
    'doc_83263': {'C13_salt_stoichiometry': 'A-7 (a00): compound 15 is a free base in the body and a hydrochloride in the Experimental title of the same paper, and the mapping carries .Cl on the product but not the parent of the same pair -- the second confirmed instance of this class',
                  'C11_ordered_mapping': 'F-R20 (x03): 3 pairs lost to U+2212 ranges ("compounds 14-16 vs 19-21")',
                  'C16_undeclared_threshold': 'A-7: the record calls a 6-position reading "an inference, not something the table states" when the Experimental names settle it (15 = 6-methoxy, 16 = 5-methoxy)'},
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
    """Prove every CSV-backed ledger claim against the adjudications. Mismatch => error.

    The ledger is prose written by a human from findings logs. The adjudication table is data.
    Where the two can be compared they MUST agree, or the ledger is wrong and the cohort built
    from it is wrong.
    """
    by_paper = collections.defaultdict(list)
    for r in audit_rows:
        by_paper[doc_id(r['paper_id'])].append(r)

    problems, verified = [], {}
    for paper, classes in LEDGER.items():
        paper = doc_id(paper)
        for cls in classes:
            spec = FAULT_CLASSES[cls]
            col, val = spec.get('csv_col'), spec.get('csv_val')
            if not col:
                continue
            n = sum(1 for r in by_paper.get(paper, []) if r[col] == val)
            verified['%s/%s' % (paper, cls)] = n
            # C04 and C05 share numeric_direction=bad: the audit table cannot tell a reversal
            # from a flattening, which is itself a reporting gap. Both are accepted on >0.
            if n == 0:
                problems.append('%s claims %s but has 0 rows with %s=%s in the audit table'
                                % (paper, cls, col, val))
    if problems:
        raise PrepError('LEDGER DOES NOT MATCH THE ADJUDICATIONS:\n  ' + '\n  '.join(problems))
    return verified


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
      * a paper appears AT MOST ONCE in a workspace (F-R7's collision cannot be represented)
      * a duplicate's two readings are in two DIFFERENT workspaces
      * every workspace holds papers from both cohorts, so cohort is never confounded with
        extractor
      * no workspace file names a cohort, a fault class or a duplicate relationship
    """
    rnd = random.Random(SEED_ASSIGN)
    dup_pool_a = sorted(affected)[:]
    dup_pool_f = sorted(fresh)[:]
    rnd.shuffle(dup_pool_a)
    rnd.shuffle(dup_pool_f)
    duplicates = sorted(dup_pool_a[:N_DUPLICATES_PER_COHORT] + dup_pool_f[:N_DUPLICATES_PER_COHORT])

    ws = ['w%02d' % i for i in range(N_WORKSPACES)]
    holds = {w: [] for w in ws}

    # primaries: interleave the two cohorts so every workspace gets both
    primaries = []
    a, f = sorted(affected), sorted(fresh)
    rnd.shuffle(a)
    rnd.shuffle(f)
    for i in range(max(len(a), len(f))):
        if i < len(a):
            primaries.append(a[i])
        if i < len(f):
            primaries.append(f[i])
    for i, p in enumerate(primaries):
        holds[ws[i % N_WORKSPACES]].append(p)

    # duplicates: first workspace, in a rotated order, that lacks the paper and has capacity
    order = ws[:]
    rnd.shuffle(order)
    for k, p in enumerate(duplicates):
        placed = False
        for j in range(N_WORKSPACES):
            w = order[(k + j) % N_WORKSPACES]
            if p not in holds[w] and len(holds[w]) < READINGS_PER_WS:
                holds[w].append(p)
                placed = True
                break
        if not placed:
            raise PrepError('cannot place the duplicate reading of %s without colliding with its '
                            'primary -- this is F-R7 and the build refuses it' % p)

    assignments = {}
    for w in ws:
        if len(holds[w]) != READINGS_PER_WS:
            raise PrepError('%s holds %d readings, expected %d' % (w, len(holds[w]), READINGS_PER_WS))
        if len(set(holds[w])) != len(holds[w]):
            raise PrepError('%s holds the same paper twice: %s' % (w, holds[w]))
        assignments[w] = [dict(paper_id=p, packet=packet_of[p]) for p in sorted(holds[w])]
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


# =========================================================================================
# the pre-registered evaluation criteria
# =========================================================================================
def criteria_doc(ctx):
    c = ctx
    return """# v9.3.1 confirmation run — EVALUATION CRITERIA, PRE-REGISTERED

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

With 1–15 instances per class these are **counts, reported exactly, with a Wilson interval and
never as a percentage alone**. No class is declared fixed on a single instance: the classes that
the corpus demonstrates only once are named in `COVERAGE_MATRIX.md` under "tested once", and for
those the verdict is explicitly `single-instance, not generalisable`.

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
        class_table=c['class_table'], audit_rates=c['audit_rates'])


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
                  'DO_NOT_SHIP', 'duplicate', 'AUDIT_', 'EVALUATION_CRITERIA', 'persists')
    leaks = []
    for f in sorted(glob.glob(P(out_dir, 'workspaces', '**', '*'), recursive=True)):
        if not os.path.isfile(f):
            continue
        if os.path.basename(f) == 'BRIEF.md':
            continue          # the brief names the forbidden files on purpose, to forbid them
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
            if not os.path.exists(P(t['packet'])):
                missing.append('%s/%s -> %s' % (w, t['paper_id'], t['packet']))
    ok_pack = check('A11.1 every assigned packet exists on disk', not missing,
                    '%d missing, e.g. %s' % (len(missing), missing[:3]))
    if require_packets and not ok_pack:
        res.append(dict(assertion='A11.2 DISPATCH GATE', passed=False,
                        detail='NOT MET: %d packets do not exist. The fresh-25 packets must be '
                               'built with the FINAL v9.3.1 packet builder after workstreams B-F '
                               'land. This stage ERRORS rather than dispatching a partial cohort.'
                               % len(missing)))

    ok = all(r['passed'] for r in res)
    return res, ok


# =========================================================================================
# build
# =========================================================================================
def build(args):
    print('== stage 1: the affected 25 ==')
    audit_rows = load_audit_rows()
    verified = verify_ledger(audit_rows)
    print('   ledger: %d CSV-backed claims, all matched against the adjudications' % len(verified))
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

    # ---- packet paths
    packet_of = {}
    for p in affected:
        cand = P(V93_PACKETS, p + '.json')
        if not os.path.exists(cand):
            cand2 = P(V93_FRESH_PACKETS, p + '.json')
            if not os.path.exists(cand2):
                raise PrepError('affected paper %s has no v9.3 packet in %s or %s'
                                % (p, V93_PACKETS, V93_FRESH_PACKETS))
            cand = cand2
        packet_of[p] = os.path.relpath(cand, ROOT)
    for r in fresh:
        packet_of[r['paper_id']] = os.path.join(NEW_PACKET_DIR, r['paper_id'] + '.json')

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

    write_json(os.path.join(OUT, 'COHORT_AFFECTED_25.json'), dict(
        cohort='affected', n=len(affected),
        selection=('Deterministic greedy set-cover over the demonstrated-fault ledger. Target '
                   'coverage is 2 papers per required fault class, capped by how many papers the '
                   'audited corpus actually demonstrates it on. Ties break on (coverage deficit, '
                   'number of classes, audited rows, doc_id) -- no randomness, so re-running '
                   'cannot change the cohort.'),
        pool=AFFECTED_POOL, pool_size=len(AFFECTED_POOL),
        disclosed_additions=DISCLOSED_ADDITIONS,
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
            'run dispatchable until they are present.' % NEW_PACKET_DIR,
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
        ledger_claims_verified_against_adjudications=verified))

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
        coverage=cov, available_in_pool=dict(available), target=target,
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
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    try:
        if not a.gate_only:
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
