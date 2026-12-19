#!/usr/bin/env python
"""
Independent packet-recovery benchmark for the v9.3 cycle.

Built WITHOUT reference to any repair implementation. The ground truth below was
established by reading the source PDFs directly (PyMuPDF text layer + page images
rendered at 170 dpi and inspected by eye). Every row count carries a `verified`
flag; anything that could not be established by eye is recorded as null/"unknown"
rather than guessed.

Deliverables
------------
  build_ground_truth()               -> writes data/v9_3_applicability/packet_ground_truth.json
  score_against_ground_truth(dir)    -> recall/precision per category for any packet dir
  main()                             -> builds GT, scores the FROZEN v9.2 packets (the floor)

Usage
-----
  python experiments/covalentformer/v9_3/packet_benchmark.py            # build GT + score v9.2 floor
  python experiments/covalentformer/v9_3/packet_benchmark.py <dir>      # score a repaired packet dir
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
FROZEN_PACKETS = os.path.join(REPO, "data", "v9_repr100", "tasks")
OUT_DIR = os.path.join(REPO, "data", "v9_3_applicability")
GT_PATH = os.path.join(OUT_DIR, "packet_ground_truth.json")

# ---------------------------------------------------------------------------
# GROUND TRUTH
# ---------------------------------------------------------------------------
# Per table:
#   exists_in_pdf   - caption located in the PDF text layer AND the table body seen
#                     on the rendered page (verified=True) or caption only (verified=False)
#   true_data_rows  - data rows counted BY EYE on the rendered page; null = unknown
#   row_labels      - the compound labels of those rows (ground truth for row matching)
#   image_only      - "full": the entire table is a raster/vector picture with no text layer
#                     "rgroup": substituent column(s) are drawn structures, IDs+values are text
#                     "no": all cells are extractable text
#   value_columns   - the assay/value column headers that MUST survive for the table to be usable
#
# Row counts marked verified=False were not counted by eye and must not be used
# as truth; only `exists_in_pdf` and the packet-side measurement are scored for them.

GROUND_TRUTH_TABLES = {
 "doc_8136": {   # 10.1021/jm00378a014  (1984, OCR text layer)
   "I":   {"page": 3, "exists": True, "verified": True,  "true_data_rows": 24,
           "row_labels": ["VI-1","VI-2","VI-3","VI-4","VI-5","VI-6","VII-7","VII-8","VII-9",
                          "VII-10","VI-11","VII-12","VI-13","VI-14","VII-15","VII-16","VI-17",
                          "VII-18","VI-19","VII-20","VI-21","VII-22","VI-23","VII-24"],
           "image_only": "no", "value_columns": ["alpha-receptor IC50 nM","dopamine IC50 nM","ED50 mg/kg"]},
   "II":  {"page": 3, "exists": True, "verified": True,  "true_data_rows": 6,
           "row_labels": ["(+)VII-15","A","B","C","bromocriptine","D"],
           "image_only": "rgroup", "value_columns": ["alpha-receptor IC50 nM","dopamine IC50 nM","ED50 mg/kg"]},
   "III": {"page": 4, "exists": True, "verified": True,  "true_data_rows": None,
           "row_labels": [], "image_only": "no", "value_columns": ["mp","yield","formula"],
           "note": "continues onto p5 as 'Table III (Continued)'; rows not counted"},
 },
 "doc_11945": {  # 10.1021/jm00070a001
   "I":   {"page": 4, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["HPLC tR","FAB/MS"], "note": "spans p4-p5"},
   "II":  {"page": 5, "exists": True, "verified": True,  "true_data_rows": 7,
           "row_labels": ["6","7","8","9","10","11","12"],
           "image_only": "no", "value_columns": ["binding IC50/uM","IP IC50/uM"]},
   "III": {"page": 6, "exists": True, "verified": True,  "true_data_rows": 21,
           "row_labels": [str(i) for i in range(12, 33)],
           "image_only": "no", "value_columns": ["RHV","ETA","ETB","AAR"]},
   "IV":  {"page": 6, "exists": True, "verified": True,  "true_data_rows": 7,
           "row_labels": ["13","33","34","35","36","37","38"],
           "image_only": "no", "value_columns": ["RHV","ETA","ETB","AAR"]},
   "V":   {"page": 6, "exists": True, "verified": True,  "true_data_rows": 7,
           "row_labels": ["13","39","40","5","41","42"],
           "image_only": "no", "value_columns": ["ETA","ETB","AAR","IP"],
           "note": "7 printed rows; compound 5 appears twice (as '5^40' and as '5')"},
   "VI":  {"page": 7, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["ETA EC50","ETB","AAR"]},
 },
 "doc_9720": {   # 10.1021/jm00400a006 - 12 tables, none in packet
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None,
           "row_labels": [], "image_only": "rgroup", "value_columns": ["Ca2+ IC50"]}
      for rn, pg in [("I",3),("II",3),("III",4),("IV",4),("V",5),("VII",6),
                     ("VIII",8),("IX",9),("X",10),("XI",10),("XII",10)]},
   "VI":  {"page": 6, "exists": True, "verified": True,  "true_data_rows": 13,
           "row_labels": ["3-5","3-10","3-11","3-3","3-12","3-13","3-14","3-15","3-16","3-17",
                          "3-18","3-19","3-4"],
           "image_only": "rgroup", "value_columns": ["Ca2+ IC50","mp","formula"]},
 },
 "doc_10058": {  # 10.1021/jm00125a016
   "I":   {"page": 2, "exists": True, "verified": True,  "true_data_rows": None,
           "row_labels": ["15","16","17","20"],
           "image_only": "rgroup", "value_columns": ["mp","% yield","formula"],
           "note": "rows 15,16,17,20 confirmed by eye on p2; full count not established"},
   "II":  {"page": 5, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "rgroup", "value_columns": ["binding"]},
   "III": {"page": 7, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "rgroup", "value_columns": ["binding"]},
   "IV":  {"page": 8, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["ED50"]},
   "V":   {"page": 8, "exists": True, "verified": True,  "true_data_rows": 8,
           "row_labels": ["33","37","38","39","40","45","ipsapirone","clozapine"],
           "image_only": "no", "value_columns": ["ED50 stereotyped","ED50 climbing","ratio"]},
   "VI":  {"page": 9, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["binding affinity"]},
   "VII": {"page": 9, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["activity"]},
 },
 "doc_12263": {  # 10.1021/jm00061a005
   "III": {"page": 7, "exists": True, "verified": True,  "true_data_rows": None,
           "row_labels": [str(i) for i in range(22, 34)],
           "image_only": "no", "value_columns": ["A-549","HCT-8","RPMI-7951","KB","P-388","L-1210"],
           "note": "rows 22-33 confirmed by eye, table continues past crop"},
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None,
           "row_labels": [], "image_only": "no", "value_columns": ["EC50"]}
      for rn, pg in [("I",3),("II",6),("IV",7),("V",7),("VI",9)]},
 },
 "doc_9709":  {rn: {"page": 3, "exists": True, "verified": False, "true_data_rows": None,
                    "row_labels": [], "image_only": "rgroup", "value_columns": ["binding","antihypertensive"]}
               for rn in ["I","II","III"]},
 "doc_10342": {rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None,
                    "row_labels": [], "image_only": "rgroup", "value_columns": ["cytotoxic activity"]}
               for rn, pg in [("I",2),("II",3)]},
 "doc_11346": {rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None,
                    "row_labels": [], "image_only": "rgroup", "value_columns": ["receptor binding"]}
               for rn, pg in [("I",2),("II",3)]},
 "doc_112668": {  # 10.1021/acs.jmedchem.9b00212
   "1": {"page": 5, "exists": True, "verified": True, "true_data_rows": 2,
         "row_labels": ["5a","5b"], "image_only": "rgroup", "value_columns": ["IC50 (uM)"]},
   "2": {"page": 5, "exists": True, "verified": True, "true_data_rows": 10,
         "row_labels": ["9a","9b","9c","9d","9e","9f","9g","9h","9i","9j"],
         "image_only": "rgroup", "value_columns": ["IC50 (uM)"]},
   "3": {"page": 5, "exists": True, "verified": True, "true_data_rows": 7,
         "row_labels": ["12a","12b","12c","12d","12e","12f","12g"],
         "image_only": "rgroup", "value_columns": ["IC50 (uM)"]},
   "4": {"page": 6, "exists": True, "verified": True, "true_data_rows": 5,
         "row_labels": ["13","14","15","16","17"],
         "image_only": "rgroup", "value_columns": ["IC50 (uM)"],
         "note": "caption says 'Analogues 13-18' but only 13-17 are printed"},
 },
 "doc_74344": {  # 10.1021/jm400235r
   "1": {"page": 1, "exists": True, "verified": True, "true_data_rows": 2,
         "row_labels": ["proteasome","NF-kB-luc"],
         "image_only": "full", "value_columns": ["IC50 (uM) for compounds 1-5"],
         "note": "TRANSPOSED: compounds 1-5 are COLUMNS. Entire table is a picture - zero text layer."},
   "2": {"page": 2, "exists": True, "verified": True, "true_data_rows": 6,
         "row_labels": ["1","6","7","8","9","10"],
         "image_only": "no", "value_columns": ["proteasome IC50 (uM)","NF-kB-Luc EC50 (uM)"]},
   "3": {"page": 2, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["proteasome IC50"], "note": "compounds 11-33"},
   "4": {"page": 3, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["proteasome IC50"]},
   "5": {"page": 4, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "no", "value_columns": ["viability"]},
 },
 "doc_77137": {  # 10.1021/jm401753e
   "1": {"page": 3, "exists": True, "verified": True, "true_data_rows": None,
         "row_labels": ["6","7","8","9"], "image_only": "rgroup",
         "value_columns": ["HTRF IC50","EdU","EdU+HS","MDM2"],
         "note": "rows 6-9 confirmed by eye at the foot of p3; full count not established"},
   "2": {"page": 4, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["HTRF IC50"]},
   "3": {"page": 5, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["HTRF IC50"]},
   "4": {"page": 6, "exists": True, "verified": True, "true_data_rows": 19,
         "row_labels": ["1","25","31","32","33","34","35","36","24","37","2","38","39","40",
                        "20","41","42","43","44"],
         "image_only": "no", "value_columns": ["HTRF IC50 (nM)","EdU"],
         "note": "the ONE table in the 20-paper set that survived into the packet with its values"},
 },
 "doc_119373": {  # 10.1021/acsmedchemlett.0c00287
   "1": {"page": 2, "exists": True, "verified": True, "true_data_rows": 16,
         "row_labels": [str(i) for i in range(1, 17)],
         "image_only": "rgroup", "value_columns": ["KOR EC50 (pM)"],
         "note": "two side-by-side half-tables (1-8 left, 9-16 right) on one grid"},
   **{rn: {"page": 3, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["PK/ADME"]} for rn in ["2","3","4","5"]},
 },
 "doc_116634": {  # 10.1021/acs.jmedchem.0c00899
   "1": {"page": 3, "exists": True, "verified": True, "true_data_rows": None,
         "row_labels": ["1","9","10","11","12","13","14","15","16","17","18","19",
                        "20","21","22","23","24"],
         "image_only": "rgroup", "value_columns": ["IC50 H2122 (uM)","IC50 H2009 (uM)","CLogP"],
         "note": "rows 1,9-24 confirmed by eye on p3; table continues past the crop"},
   "2": {"page": 3, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "no", "value_columns": ["plasma PK"]},
   "3": {"page": 3, "exists": True, "verified": True, "true_data_rows": None,
         "row_labels": ["31","32","33","34","35"],
         "image_only": "rgroup", "value_columns": ["IC50 H2122 (uM)","IC50 H2009 (uM)"],
         "note": "rows 31-35 confirmed by eye; table continues past the crop"},
   "4": {"page": 5, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "no", "value_columns": ["activity"]},
 },
 "doc_117577": {  # 10.1021/acs.jmedchem.0c01329
   "2": {"page": 6, "exists": True, "verified": True, "true_data_rows": 17,
         "row_labels": [str(i) for i in range(53, 70)],
         "image_only": "rgroup", "value_columns": ["IC50 (uM)"],
         "note": "two side-by-side half-tables; caption states compounds 53-69"},
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "rgroup", "value_columns": ["IC50 (uM)"]}
      for rn, pg in [("1",5),("3",7),("4",7),("5",8),("6",9),("7",12)]},
 },
 "doc_45103": {  # 10.1021/jm801171j
   "1": {"page": 2, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["PARP-1 Ki","Cellular EC50"]},
   "2": {"page": 2, "exists": True, "verified": True, "true_data_rows": None,
         "row_labels": ["11","12","2a","13","14","3a","4a","5a","15","16","6a","17","7a","18","19"],
         "image_only": "rgroup", "value_columns": ["PARP-1 (Ki, uM)","Cellular (EC50, uM)"],
         "note": "rows 11..19 confirmed by eye on p2; table continues past the crop"},
   "3": {"page": 3, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "no", "value_columns": ["%F","T1/2","AUC","Cmax"]},
   "4": {"page": 3, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "no", "value_columns": ["%F","T1/2","AUC"]},
 },
 "doc_122807": {  # 10.1021/acs.jmedchem.2c00986
   "1": {"page": 5, "exists": True, "verified": True, "true_data_rows": 16,
         "row_labels": ["13a","13b","13c","13d","13e","13f","13g","13h",
                        "13i","13j","13k","13l","13m","13n","13o","13p"],
         "image_only": "rgroup", "value_columns": ["DLD-1 p-ERK inhibition IC50 [nM]"],
         "note": "two side-by-side half-tables (13a-13h left, 13i-13p right)"},
   "3": {"page": 6, "exists": True, "verified": True, "true_data_rows": 5,
         "row_labels": ["BI-3406","13c","13f","13k","13o"],
         "image_only": "no", "value_columns": ["PPB % rat/mouse/dog/monkey"]},
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "no", "value_columns": ["PK/ADME"]}
      for rn, pg in [("2",5),("4",6),("5",6),("6",7),("7",7),("8",8),("9",8)]},
 },
 "doc_60171": {  # 10.1021/jm200386s
   "1": {"page": 4, "exists": True, "verified": True, "true_data_rows": 11,
         "row_labels": ["1","2","3","7a","7b","7c","7d","7e","7f","7g","7h"],
         "image_only": "rgroup", "value_columns": ["PI3Kalpha Ki (nM)","U-87 MG IC50 (nM)"]},
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "rgroup", "value_columns": ["PI3Kalpha Ki (nM)","U-87 MG IC50 (nM)"]}
      for rn, pg in [("2",6),("3",8),("4",9),("5",10),("6",10)]},
 },
 "doc_105774": {  # 10.1021/acs.jmedchem.7b01691
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "rgroup", "value_columns": ["E. coli PPAT biochemical"]}
      for rn, pg in [("1",5),("2",8),("3",9),("4",10),("5",10)]},
 },
 "doc_118816": {  # 10.1021/acsmedchemlett.0c00547
   "1": {"page": 3, "exists": True, "verified": True, "true_data_rows": 13,
         "row_labels": [str(i) for i in range(9, 22)],
         "image_only": "no", "value_columns": ["TAK1 IC50"],
         "note": "fully text; the packet keeps all 13 ID rows but DROPS the TAK1 IC50 column"},
   "2": {"page": 4, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["TAK1 IC50"], "note": "compounds 28-41"},
   "3": {"page": 4, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
         "image_only": "rgroup", "value_columns": ["TAK1 IC50"], "note": "compounds 42-52"},
 },
 "doc_104622": {  # 10.1021/acs.jmedchem.7b00514
   **{rn: {"page": pg, "exists": True, "verified": False, "true_data_rows": None, "row_labels": [],
           "image_only": "rgroup", "value_columns": ["IC50","Ki"]}
      for rn, pg in [("1",3),("2",6),("3",7)]},
 },
}

# --- unicode / OCR corruptions, each verified against the rendered page ------
GROUND_TRUTH_CORRUPTIONS = [
 {"doc": "doc_60171", "page": None, "kind": "alpha_to_R",   "corrupted": "PI3KR",
  "true": "PI3Kα", "n_occurrences": 10, "verified": True,
  "evidence": "'Ki values of 1, 2, 5, and 1 nM for PI3KR, β, δ, γ' - only α completes the series"},
 {"doc": "doc_60171", "page": None, "kind": "plus_to_thorn", "corrupted": "þ",
  "true": "+", "n_occurrences": 99, "verified": True,
  "evidence": "'calc'd for C18H11ClFN3O2S2 (M þ H)' -> '(M + H)'"},
 {"doc": "doc_60171", "page": None, "kind": "le_to_e", "corrupted": "e20 nM",
  "true": "≤20 nM", "n_occurrences": 1, "verified": True,
  "evidence": "'values of e20 nM in the U-87 MG cellular assay'; packet has zero ≤/≥ characters"},
 {"doc": "doc_60171", "page": None, "kind": "ge_to_g", "corrupted": "g50%",
  "true": "≥50%", "n_occurrences": 1, "verified": True,
  "evidence": "'estimated to give g50% target coverage for up to 24 h'"},
 {"doc": "doc_60171", "page": 4, "kind": "pm_dropped", "corrupted": None,
  "true": "±", "n_occurrences": None, "verified": True,
  "evidence": "Table 1 on p4 prints '1.2 ± 0.9' etc; the packet paper_text contains ZERO ± characters"},
 {"doc": "doc_9720", "page": None, "kind": "Cl_to_C1", "corrupted": "5-C1",
  "true": "5-Cl", "n_occurrences": 7, "verified": True,
  "evidence": "'5-C1 73 142-144 decd Me C13HxoC1NOS' - chlorine in both substituent and formula"},
 {"doc": "doc_11945", "page": None, "kind": "Cl_to_C1", "corrupted": "2-C1-Z",
  "true": "2-Cl-Z", "n_occurrences": 1, "verified": True,
  "evidence": "'side chain protection used was OBzl (Asp, Glu), 2-C1-Z (Lys)' - 2-Cl-Z is the standard Lys protecting group"},
 {"doc": "doc_117577", "page": None, "kind": "separator_dropped", "corrupted": "113.2106.1",
  "true": "113.2, 106.1", "n_occurrences": 1, "verified": True,
  "evidence": "13C NMR peak list: '125.3, 113.2106.1, 93.5' - two shifts fused"},
 {"doc": "doc_77137", "page": 6, "kind": "digit_to_letter", "corrupted": "0.30 ± 0.o8",
  "true": "0.30 ± 0.08", "n_occurrences": 1, "verified": True,
  "evidence": "inside the one recovered table (Table 4, compound 20): letter 'o' for digit '0'"},
]

# --- compound labels printed in the paper but absent from compound_labels ----
GROUND_TRUTH_MISSING_LABELS = {
 "doc_10058": {"missing": ["1","2","3","4","5","6","7","10","15","16","17","20"],
   "verified": True,
   "evidence": ("compound_labels starts at 22. Compounds 2, 4 (ipsapirone) and 5 are named in "
                "prose on p2 as the design parents; 6, 7 and 10 are named in the Chemistry "
                "section; 15, 16, 17, 20 are printed rows of Table I on p2. None are in the packet.")},
 "doc_8136": {"missing": ["VI-1"], "verified": True,
   "evidence": "Table I row 1 is 'VI-1'; the packet records the OCR variant 'VI-I' (letter I for digit 1)."},
}

# a conservative, hand-checked sample of papers whose labels ARE complete for the
# tables that were verified - recorded so the benchmark cannot be read as claiming
# the label category is broken everywhere.
LABELS_VERIFIED_COMPLETE = ["doc_11945", "doc_112668", "doc_118816", "doc_119373",
                            "doc_74344", "doc_122807", "doc_60171", "doc_117577",
                            "doc_9720"]

BENCHMARK_DOCS = sorted(GROUND_TRUTH_TABLES)

# ---------------------------------------------------------------------------
# packet-side measurement
# ---------------------------------------------------------------------------
_LABEL_RE = re.compile(r"^[0-9]{1,3}[a-z]{0,2}$|^[IVX]+-[0-9]+$|^[0-9]+-[0-9]+$", re.I)
# a standalone numeric measurement: 12, 0.30 +- 0.08, >100, 1.2 x 10-6, 99.5, NA/ND
_VALUE_RE = re.compile(r"^[<>~=]?\s*\d[\d.,]*(\s*[\u00b1+]/?-?\s*\d[\d.]*)?(\s*[x\u00d7\u00b7]\s*10[-\u2212]?\d+)?\s*(nM|uM|\u00b5M|\u03bcM|%|mM|pM)?$|^(N\.?D\.?|NA|inactive)$", re.I)
_WATERMARK = ("downloaded", "pubs.acs.org", "bar-ilan", "dx.doi.org", "j. med. chem",
              "received:", "published:", "acs publications", "user on")


def _norm_label(s):
    return re.sub(r"[^0-9a-zA-Z()+-]", "", str(s)).lower()


def _cells(row):
    return [c.strip() for c in row if isinstance(c, str) and c.strip()]


def classify_packet_table(tbl):
    """Return ('data'|'prose'|'watermark', data_row_cells) for one packet table object."""
    rows = tbl.get("rows", [])
    wm = 0
    data_rows = []
    prose = 0
    for row in rows:
        cs = _cells(row)
        if not cs:
            continue
        joined = " ".join(cs).lower()
        if any(w in joined for w in _WATERMARK):
            wm += 1
            continue
        # a prose row is one long sentence-like cell
        if len(cs) == 1 and len(cs[0]) > 45:
            prose += 1
            continue
        if _LABEL_RE.match(cs[0]) and len(cs) >= 2:
            data_rows.append(cs)
            continue
        if len(cs) >= 2 and sum(len(c) for c in cs) > 120:
            prose += 1
    if len(data_rows) >= 2:
        return "data", data_rows
    if wm >= max(1, prose):
        return "watermark", data_rows
    return "prose", data_rows


def measure_packet(path):
    """Measure one packet file -> per-table-object classification + label set."""
    t = json.load(open(path))
    objs = []
    for tbl in t.get("tables", []):
        kind, drows = classify_packet_table(tbl)
        objs.append({"kind": kind, "data_rows": drows,
                     "labels": [_norm_label(r[0]) for r in drows],
                     "n_value_cells": sum(1 for r in drows if any(_VALUE_RE.match(c) for c in r[1:]))})
    labels = set()
    for p in t.get("compound_labels", []):
        labels.add(_norm_label(p))
        for part in re.split(r"[;,]", str(p)):
            if part.strip():
                labels.add(_norm_label(part))
    return {"objs": objs, "labels": labels, "text": t.get("paper_text", "")}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def score_against_ground_truth(repaired_packet_dir, gt=None, verbose=True):
    """Score any directory of v9-schema packets against the hand-built ground truth.

    Returns a dict with recall/precision per category:
      tables     : table_recall (verified tables with >=1 correct row recovered),
                   row_recall (over verified row counts), value_column_recall,
                   object_precision (packet table objects that carry real table data)
      labels     : recall over the hand-verified missing-label lists
      corruptions: recall over the hand-verified corruption list
    """
    gt = gt or {"tables": GROUND_TRUTH_TABLES,
                "corruptions": GROUND_TRUTH_CORRUPTIONS,
                "missing_labels": GROUND_TRUTH_MISSING_LABELS}

    tab_tot = tab_hit = 0            # tables with verified row_labels
    row_tot = row_hit = 0            # rows, over tables with verified counts
    val_tot = val_hit = 0            # value columns present on recovered tables
    obj_tot = obj_real = 0           # precision over packet table objects
    obj_kinds = Counter()
    exist_tot = 0                    # every table known to exist in the PDF
    exist_hit = 0                    # ...that has ANY packet object carrying its rows
    per_doc = {}

    for doc, tables in gt["tables"].items():
        path = os.path.join(repaired_packet_dir, doc + ".json")
        if not os.path.exists(path):
            per_doc[doc] = {"error": "packet missing"}
            continue
        m = measure_packet(path)
        obj_tot += len(m["objs"])
        for o in m["objs"]:
            obj_kinds[o["kind"]] += 1
            if o["kind"] == "data":
                obj_real += 1

        d = {"tables": {}}
        for tnum, g in tables.items():
            exist_tot += 1
            gl = {_norm_label(x) for x in g.get("row_labels", [])}
            best, best_n = None, 0
            for o in m["objs"]:
                n = len(gl & set(o["labels"]))
                if n > best_n:
                    best, best_n = o, n
            if best_n >= 1:
                exist_hit += 1
            if gl:
                tab_tot += 1
                if best_n >= 1:
                    tab_hit += 1
                if g.get("verified") and g.get("true_data_rows"):
                    row_tot += g["true_data_rows"]
                    row_hit += min(best_n, g["true_data_rows"])
                if best_n >= 1:
                    val_tot += 1
                    if best["n_value_cells"] >= max(1, best_n // 2):
                        val_hit += 1
            d["tables"][tnum] = {"gt_rows": g.get("true_data_rows"),
                                 "gt_verified": g.get("verified"),
                                 "matched_rows": best_n,
                                 "value_cells": best["n_value_cells"] if best else 0}
        per_doc[doc] = d

    # labels
    lab_tot = lab_hit = 0
    lab_detail = {}
    for doc, g in gt["missing_labels"].items():
        path = os.path.join(repaired_packet_dir, doc + ".json")
        if not os.path.exists(path):
            continue
        m = measure_packet(path)
        found = [x for x in g["missing"] if _norm_label(x) in m["labels"]]
        lab_tot += len(g["missing"])
        lab_hit += len(found)
        lab_detail[doc] = {"n_missing_in_gt": len(g["missing"]), "now_present": found}

    # corruptions
    cor_tot = cor_hit = 0
    cor_detail = []
    for c in gt["corruptions"]:
        path = os.path.join(repaired_packet_dir, c["doc"] + ".json")
        if not os.path.exists(path):
            continue
        txt = measure_packet(path)["text"]
        cor_tot += 1
        if c["corrupted"] is None:                       # dropped character
            fixed = c["true"] in txt
        else:
            fixed = (c["corrupted"] not in txt) and (c["true"] in txt)
        if fixed:
            cor_hit += 1
        cor_detail.append({"doc": c["doc"], "kind": c["kind"],
                           "corrupted": c["corrupted"], "true": c["true"], "fixed": fixed})

    res = {
      "packet_dir": repaired_packet_dir,
      "tables": {
        "n_tables_known_to_exist": exist_tot,
        "existence_recall": round(exist_hit / exist_tot, 4) if exist_tot else None,
        "n_tables_with_gt_row_labels": tab_tot,
        "table_recall": round(tab_hit / tab_tot, 4) if tab_tot else None,
        "n_rows_verified": row_tot,
        "row_recall": round(row_hit / row_tot, 4) if row_tot else None,
        "value_column_recall": round(val_hit / val_tot, 4) if val_tot else None,
        "n_packet_table_objects": obj_tot,
        "object_precision": round(obj_real / obj_tot, 4) if obj_tot else None,
        "object_kinds": dict(obj_kinds),
      },
      "labels": {"n_gt_missing": lab_tot,
                 "recall": round(lab_hit / lab_tot, 4) if lab_tot else None,
                 "detail": lab_detail},
      "corruptions": {"n_gt": cor_tot,
                      "recall": round(cor_hit / cor_tot, 4) if cor_tot else None,
                      "detail": cor_detail},
      "per_doc": per_doc,
    }
    if verbose:
        t = res["tables"]
        print(f"\n--- {repaired_packet_dir}")
        print(f"  tables known to exist in PDF : {t['n_tables_known_to_exist']}")
        print(f"  existence recall (>=1 row)   : {t['existence_recall']}")
        print(f"  table recall  (gt-labelled)  : {t['table_recall']}  ({tab_hit}/{tab_tot})")
        print(f"  row recall    (verified rows): {t['row_recall']}  ({row_hit}/{row_tot})")
        print(f"  value-column recall          : {t['value_column_recall']}  ({val_hit}/{val_tot})")
        print(f"  object precision             : {t['object_precision']}  ({obj_real}/{obj_tot})  {dict(obj_kinds)}")
        print(f"  missing-label recall         : {res['labels']['recall']}  ({lab_hit}/{lab_tot})")
        print(f"  corruption recall            : {res['corruptions']['recall']}  ({cor_hit}/{cor_tot})")
    return res


# ---------------------------------------------------------------------------
def build_ground_truth():
    n_tab = sum(len(v) for v in GROUND_TRUTH_TABLES.values())
    n_ver = sum(1 for v in GROUND_TRUTH_TABLES.values() for g in v.values() if g.get("verified"))
    n_rows = sum(1 for v in GROUND_TRUTH_TABLES.values() for g in v.values()
                 if g.get("verified") and g.get("true_data_rows"))
    gt = {
      "built": "2026-12-19",
      "method": ("Source PDFs read directly with PyMuPDF; captions located in the text layer; "
                 "table bodies inspected as 170-dpi page renders. Row counts were counted by eye. "
                 "Anything not established by eye is null with verified=false and is NOT scored "
                 "as a row count."),
      "sources": {"packets": "data/v9_repr100/tasks (FROZEN, read-only)",
                  "pdfs": "/Users/shaharharel/Documents/github/paper_extract/pdfs*/"},
      "n_papers": len(GROUND_TRUTH_TABLES),
      "n_table_objects_in_gt": n_tab,
      "n_tables_row_verified": n_ver,
      "n_tables_with_exact_row_count": n_rows,
      "coverage_notes": {
        "well_covered": ["table existence (caption + rendered body) for all 20 papers",
                         "whether the packet recovered ANY real data row of each table",
                         "spurious packet table objects (prose / publisher watermark)"],
        "thinly_covered": ["exact row counts (only %d of %d tables counted by eye)" % (n_rows, n_tab),
                           "unicode corruptions (9 hand-verified instances, 4 papers of 20)",
                           "missing compound labels (2 papers verified; 9 further papers "
                           "checked and found COMPLETE for their verified tables)"],
        "not_covered": ["SI tables", "figure-embedded data", "stereochemistry fidelity",
                        "whether recovered numeric values are correct beyond the 1 spot-checked case"],
      },
      "tables": GROUND_TRUTH_TABLES,
      "corruptions": GROUND_TRUTH_CORRUPTIONS,
      "missing_labels": GROUND_TRUTH_MISSING_LABELS,
      "labels_verified_complete": LABELS_VERIFIED_COMPLETE,
      "docs": BENCHMARK_DOCS,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(gt, open(GT_PATH, "w"), indent=1)
    print("wrote %s  (%d papers, %d table objects, %d row-verified, %d exact row counts)"
          % (GT_PATH, len(GROUND_TRUTH_TABLES), n_tab, n_ver, n_rows))
    return gt


def main():
    gt = build_ground_truth()
    target = sys.argv[1] if len(sys.argv) > 1 else FROZEN_PACKETS
    res = score_against_ground_truth(target, gt)
    out = os.path.join(OUT_DIR, "packet_benchmark_%s.json"
                       % ("v92_floor" if target == FROZEN_PACKETS else "candidate"))
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
