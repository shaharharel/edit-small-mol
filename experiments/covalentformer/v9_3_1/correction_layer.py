#!/usr/bin/env python3
"""v9.3 MOLECULAR IDENTITY CORRECTION LAYER.

What this is for
----------------
Two independent validators found that the identity faults in the v9 cohort are not scattered
per-compound slips but *per-paper deposition faults*: in doc_21491 all three amide replacements
lost their amide carbonyls in ChEMBL; in doc_13145 five cyclic pentapeptides are registered as the
complete enantiomers of the published compounds. A per-compound audit samples such a paper once and
reports one defect; the other four stay in the training set. So this layer sweeps BY PAPER.

It does not replace the two checks that already work:
  * experiments/covalentformer/v9/verify_molecular_identity.py  -- 92.3% / 84.5% on 200 endpoints
  * experiments/covalentformer/v9/check_structure_standardisation.py
and it deliberately does NOT use verify_series_consistency.py as a filter: that script ranks, it
does not classify, and the decision to keep it as a warning mechanism only is already made.

Four paper-level fault detectors (brief's (a)-(d))
--------------------------------------------------
  FORMULA  (a) a formula the record's own quoted analysis states for a label disagrees with the
               formula of the mapped structure. Label-proximate: a formula is attributed to the
               NEAREST PRECEDING mention of that label, not merely found somewhere in the paper
               (the "somewhere" test is what bounds identity error from above in the v9 script;
               it cannot localise a fault to a label, so it cannot sweep a paper).
  MW       (a) a table column whose header names a molecular weight gives, in the label's own row,
               no number within tolerance of the mapped structure's MW.
  STEREO   (b) a printed D/L peptide sequence for a label implies a multiset of CIP codes that is
               the exact MIRROR of the mapped structure's. Counts only -- no atom mapping -- so it
               fires on systematic enantiomer registration and is silent on self-mirror multisets.
  SHAPE    (b) two or more labels in one paper disagree by the SAME element-count delta.
  DUP      (c) two distinct labels in one paper map to the same canonical structure.
  MULTI    (d) one label maps to >1 molregno with different structures.
  TABLEFO  (a) the published empirical FORMULA in a compound's own table row disagrees with the
               mapped structure. Same channel as FORMULA, better attributed (by the row, not by
               prose proximity), and wired to CONFIRM or to raise a REVIEW -- never to quarantine.

WHICH PACKETS -- the F3 defect
------------------------------
--tasks defaulted to data/v9_repr100/tasks, the FROZEN v9.2 packets, while packet repair writes to
data/v9_3_packets_repaired/tasks. Every report this layer produced before 2026-12-19 was therefore
built from the unrepaired evidence, and said nothing about it. The default is now the repaired
corpus and every run prints and records the directory it read with a content hash.

Repaired evidence actually consumed, measured over all 100 papers (frozen -> repaired):
  * table rows 8,195 -> 13,227; labels confirmed by their own table formula 93 -> 122
  * table-formula mismatches 2 -> 4, all REVIEW tier, none auto-quarantined
  * mined compound labels below ChEMBL's registration floor 0 -> 96 over 15 packets. These have no
    structure to check against, so they are consumed as formula-ATTRIBUTION BLOCKERS and reported
    as unverifiable; corpus-wide they withheld 5 formulas from a registered neighbour -- all 5
    correctly (doc_10058's "Anal. (C3H3NS3)" is intermediate 10's, not compound 22's), but
    MEASURED WITH THE BLOCKERS DISABLED the tier and flag sets are identical: the existing
    one-verdict-per-label rule and the 1,600-char window already neutralised all five. The
    mechanism is a documented safeguard with zero effect on this corpus, not a win.
  * MW column: widening the header search from row 0 to any row found 8 tables with an MW header
    instead of 1, but 7 of the 8 are PROSE that mentions a molecular weight. Net new MW findings
    over the whole corpus: ZERO. The MW channel remains a one-paper channel (doc_21189).
  * Net effect on decisions: ONE paper moves, doc_21693 clean -> review. No paper changed tier in
    the other direction and no quarantine scope changed.

Null-edit detection DECLARES ITS NORMALISATION
----------------------------------------------
There is no such thing as "the null edit rate". A pair is identical at three different levels and
the three numbers are not interchangeable: 6 as supplied, 19 after largest-fragment (salt)
stripping, 96 after salt AND stereo stripping. The 96 is NOT a defect count -- correctly
represented enantiomer and diastereomer edits are real design edits that collapse under stereo
stripping. Every report this module emits names the normalisation next to the count.

Quarantine rules implemented (decisions already made upstream; not relitigated here)
------------------------------------------------------------------------------------
  * PAIR-level quarantine when either identity is contradicted or materially ambiguous.
    Unaffected pairs from the same paper are preserved.
  * Both-incorrect pairs are excluded from primary training even when the local edit survives.
  * Null edits are quarantined from molecular-GENERATION training only, not from everything.
  * Spurious tautomer edits are normalised WHILE PRESERVING the original structures. The original
    SMILES is never overwritten; the normalised form is written to a separate field.
  * No blanket label blacklists. An earlier label filter removed 0 of 7 known contradictions while
    discarding good data, so nothing here filters on a label's spelling.
  * Corrections are VERSIONED and ADDITIVE: this writes a correction record. It never mutates
    ANSWER_KEY_DO_NOT_SHIP.json or the frozen cohort.

Label lookup is CASE-SENSITIVE
------------------------------
doc_16893 prints both `7l` and `7L` as different compounds with different structures. Exact match
first; case-folded fallback only where nothing collides; on an ambiguous collision return NO
structure rather than a guess.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import integrity as IG            # noqa: E402  (Fix 3: deterministic integrity assertions)
import identity_policy as IP      # noqa: E402  (v9.3.1 F1: review-first identity policy)

RDLogger.DisableLog("rdApp.*")

LAYER_VERSION = "v9.3-correction-layer-2"

# v9.3.1 workstream F. The blinded 200-pair audit scored the automated identity quarantine at
# 16.9% precision and 17.0% recall POPULATION-WEIGHTED (raw recall 72.2% is an artefact of a
# design that oversampled predicted-faulty 8.2x and must never be quoted). Over the 3,021-pair
# population that is ~144 true faults, ~23 caught, ~122 missed and ~111 sound pairs removed, for
# a 0.6-point identity-accuracy gain. So the ACTION taken on a flag changes -- flags prioritise
# verification, and automatic exclusion is reserved for faults the record itself demonstrates.
# The detector's channels, tiers and flag sets are NOT touched; see identity_policy.py.
IDENTITY_POLICIES = ("legacy", "review_first")

# --------------------------------------------------------------------------------------------
# WHICH EVIDENCE DID THIS RUN ACTUALLY READ?
# --------------------------------------------------------------------------------------------
# F3 (preflight): --tasks defaulted to data/v9_repr100/tasks, the FROZEN v9.2 packets, while
# packet repair writes to data/v9_3_packets_repaired/tasks. Every report this layer had ever
# produced was therefore built from the UNREPAIRED evidence, and nothing in the report said so.
# The default now points at the repaired packets and the run states, and records, which directory
# it consumed together with a content hash, so a reader can tell the two corpora apart.

def packet_provenance(tasks_dir: str) -> dict:
    """Identify the packet corpus by content, not by path: paths get repointed, hashes do not."""
    files = sorted(glob.glob(os.path.join(tasks_dir, "*.json")))
    h = hashlib.sha256()
    per, repaired = {}, 0
    for f in files:
        with open(f, "rb") as fh:
            b = fh.read()
        d = hashlib.sha256(b).hexdigest()
        per[os.path.basename(f)[:-5]] = d[:16]
        h.update(os.path.basename(f).encode())
        h.update(d.encode())
        if b'"repair"' in b:
            repaired += 1
    return {
        "tasks_dir": tasks_dir,
        "tasks_dir_abs": os.path.abspath(tasks_dir),
        "n_packets": len(files),
        "n_packets_carrying_a_repair_block": repaired,
        "corpus": ("repaired" if repaired == len(files) and files else
                   "frozen_or_mixed" if files else "empty"),
        "content_sha256": h.hexdigest(),
        "per_packet_sha256_16": per,
    }


# --------------------------------------------------------------------------------------------
# structure helpers
# --------------------------------------------------------------------------------------------

_TAUT = rdMolStandardize.TautomerEnumerator()
_UNCHARGE = rdMolStandardize.Uncharger()


def mol_of(smiles: Optional[str]):
    if not smiles or not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles)


def largest_fragment(mol):
    """Salt / counterion stripping. Named so the caller cannot forget it happened."""
    if mol is None:
        return None
    try:
        return rdMolStandardize.FragmentParent(mol)
    except Exception:
        return mol


def canon(mol) -> Optional[str]:
    return Chem.MolToSmiles(mol) if mol is not None else None


def canon_nostereo(mol) -> Optional[str]:
    if mol is None:
        return None
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def taut_canon(mol) -> Optional[str]:
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(_TAUT.Canonicalize(_UNCHARGE.uncharge(mol)))
    except Exception:
        return Chem.MolToSmiles(mol)


def formula_counts(mol) -> Optional[collections.Counter]:
    if mol is None:
        return None
    return parse_formula(re.sub(r"[+-]\d*$", "", CalcMolFormula(mol)))


def parse_formula(text: Optional[str]) -> collections.Counter:
    out = collections.Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", text or ""):
        if el:
            out[el] += int(n) if n else 1
    return out


# --------------------------------------------------------------------------------------------
# CASE-SENSITIVE label resolution
# --------------------------------------------------------------------------------------------

class LabelIndex:
    """Exact first; fold only where nothing collides; ambiguous collision -> no structure.

    `doc_16893` prints both `7l` and `7L`. A case-folded lookup collapsed them in an earlier
    export, silently handing one compound's structure to the other.
    """

    def __init__(self, labels: Dict[str, list]):
        self.exact = dict(labels)
        folded = collections.defaultdict(list)
        for lab in labels:
            folded[str(lab).strip().lower()].append(lab)
        self.folded = folded
        self.colliding = {k for k, v in folded.items() if len(v) > 1}

    def get(self, label) -> Tuple[Optional[list], str]:
        """-> (entries, how). how in {exact, case_folded, ambiguous_case_collision, absent}."""
        if label is None:
            return None, "absent"
        lab = str(label).strip()
        if lab in self.exact:
            return self.exact[lab], "exact"
        key = lab.lower()
        if key in self.colliding:
            return None, "ambiguous_case_collision"
        hits = self.folded.get(key)
        if hits and len(hits) == 1:
            return self.exact[hits[0]], "case_folded"
        return None, "absent"


def smiles_of_entries(entries) -> List[str]:
    out = []
    for e in entries or []:
        if isinstance(e, dict) and e.get("smiles"):
            out.append(e["smiles"])
    return out


# --------------------------------------------------------------------------------------------
# (a) FORMULA: label-proximate formula attribution
# --------------------------------------------------------------------------------------------

# the analysis cue, then up to 60 non-capital chars, then the formula itself
FORMULA_CUE = re.compile(
    r"(?:anal\w*\.?\s*(?:calcd?)?|calcd?\.?(?:\s*for)?|HRMS|HREIMS|HRFABMS|HR[- ]?FAB|FABMS|"
    r"ESI[-\s]?MS|EIMS|found)[^A-Z\n]{0,60}\(?\s*(C\d{1,3}H\d{1,3}(?:[A-Z][a-z]?\d{0,3})*)",
    re.I,
)

# solvate / counterion units a published "Anal." line legitimately adds to the free base
ADDENDA = {
    "H2O": parse_formula("H2O"),
    "HCl": parse_formula("HCl"),
    "HBr": parse_formula("HBr"),
    "MeOH": parse_formula("CH4O"),
    "EtOH": parse_formula("C2H6O"),
    "AcOH": parse_formula("C2H4O2"),
    "TFA": parse_formula("C2HF3O2"),
    "fumarate": parse_formula("C4H4O4"),
    "maleate": parse_formula("C4H4O4"),
    "oxalate": parse_formula("C2H2O4"),
    "Et2O": parse_formula("C4H10O"),
    "NaCl": parse_formula("NaCl"),
    "tosylate": parse_formula("C7H8O3S"),
    "mesylate": parse_formula("CH4O3S"),
    "sulfate": parse_formula("H2SO4"),
    "phosphate": parse_formula("H3PO4"),
    "succinate": parse_formula("C4H6O4"),
    "tartrate": parse_formula("C4H6O6"),
    "citrate": parse_formula("C6H8O7"),
    "benzoate": parse_formula("C7H6O2"),
    "DMSO": parse_formula("C2H6OS"),
    "DMF": parse_formula("C3H7NO"),
    "iPrOH": parse_formula("C3H8O"),
    "EtOAc": parse_formula("C4H8O2"),
}

# The PDF text layer confuses glyphs inside formulas in exactly two ways, and both produce
# "mismatches" that are nothing but bad reads: "C18H19N5O2" comes out as "C18H19N502" (which parses
# as 502 nitrogens) and "C21H16ClNO3S" as "C21H16CINO3S". Any stated formula is therefore tried in
# every plausible re-reading before a disagreement is claimed.
_OCR_SWAPS = ((r"(?<=[A-Za-z])0", "O"), (r"CI", "Cl"), (r"C1", "Cl"),
              (r"(?<=[A-Za-z])1(?=[A-Z0-9]|$)", "l"), (r"S0", "SO"), (r"N0", "NO"), (r"P0", "PO"))


def formula_readings(token: str) -> List[str]:
    """Every plausible reading of a formula token under PDF glyph confusion."""
    out = {token}
    for pat, rep in _OCR_SWAPS:
        for t in list(out):
            alt = re.sub(pat, rep, t)
            if alt != t:
                out.add(alt)
    # one more pass so two independent confusions in one token both resolve
    for pat, rep in _OCR_SWAPS:
        for t in list(out):
            alt = re.sub(pat, rep, t)
            if alt != t:
                out.add(alt)
    return sorted(out)


# Elements a medicinal-chemistry paper's empirical formula can actually contain. Anything else in
# a parsed formula came out of the text layer, not out of the compound: the recovered table columns
# produce "C27H36N2OgS" (O3 read as Og -- oganesson) and "C34H42ClNg05S" (N3 as Ng), and both were
# reported as element-count disagreements until this set was applied.
PLAUSIBLE_ELEMENTS = {
    "C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "As", "Te",
    "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Al", "Zn", "Fe", "Cu", "Mn", "Co",
    "Ni", "Cr", "Mo", "Ru", "Rh", "Pd", "Ag", "Cd", "Sn", "Sb", "Pt", "Au", "Hg", "Pb", "Bi",
    "Gd", "Eu", "Tc", "Re", "Ir", "Ti", "V", "W", "Y", "Zr", "La", "Lu", "Yb", "D",
}


def implausible(counts: collections.Counter) -> bool:
    """A parsed count of 502 nitrogens is a misread, not a molecule. So is an oganesson."""
    if any(v > 200 for v in counts.values()) or counts.get("C", 0) == 0:
        return True
    return any(e not in PLAUSIBLE_ELEMENTS for e in counts)


def one_digit_from_match(token: str, mapped: collections.Counter) -> bool:
    """Would changing a SINGLE digit character of the printed token make it agree?

    Informational only -- it changes no verdict. The scanned formula columns confuse single digits
    constantly ("C28H10F4N2O2S" for C18..., "O10" for O11), so a reviewer needs to know which
    disagreements rest on one character before spending time on them.
    """
    for i, ch in enumerate(token or ""):
        if not ch.isdigit():
            continue
        for d in "0123456789":
            if d == ch:
                continue
            alt = token[:i] + d + token[i + 1:]
            c = parse_formula(alt)
            if c and not implausible(c) and c == mapped:
                return True
    return False


REFS_HEAD = re.compile(r"\n\s*(?:References?(?:\s+and\s+Notes?)?|Bibliography|Literature\s+Cited)"
                       r"\s*:?\s*\n", re.I)


def strip_references(text: str) -> str:
    """A bibliography numbers its entries "(20)", "(21)", ... -- indistinguishable from a compound
    mention, and sitting next to the formulas of whatever is cited. doc_17246's compound 20 was
    attributed a formula from the reference list this way. Anything after the last plausible
    references heading in the final third of the document is dropped."""
    cut = None
    for m in REFS_HEAD.finditer(text):
        if m.start() > 0.55 * len(text):
            cut = m.start()
            break
    return text[:cut] if cut else text


# A table or figure CAPTION names compounds in exactly the parenthesised form a characterisation
# heading uses -- "...of mazindol (1) or homomazindol (2)." -- and packet repair splices recovered
# captions and table blocks INTO paper_text. In doc_16614 a spliced Figure 2 caption landed 119
# characters before compound 8's "Anal. (C20H20N2O)", so the formula was attributed to compound 2
# and reported as a disagreement. A caption is not a heading: its mentions, and any formula inside
# it, are excluded from attribution.
CAPTION_BLOCK = re.compile(
    r"(?m)^[ \t]*(?:Table|Figure|Scheme|Chart)\s+[0-9IVX]+[A-Za-z]?\.?[\s\S]{0,1500}?(?:\n[ \t]*\n|\Z)")


def caption_spans(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in CAPTION_BLOCK.finditer(text or "")]


def in_spans(pos: int, spans: List[Tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in spans)


def mention_forms(label) -> List[str]:
    """Spellings the PAPER may use for a key label. The key stores provenance in the label itself
    ("38 (table 3)"), which never appears in the prose; stripping it is required to find compound 38
    at all. Case is PRESERVED throughout -- `7l` and `7L` must stay distinct."""
    lab = str(label).strip()
    forms = [lab]
    bare = re.sub(r"\s*\((?:table|tables|chart|scheme|fig\w*)[^)]*\)\s*$", "", lab, flags=re.I).strip()
    if bare and bare != lab:
        forms.append(bare)
    return forms


def label_mention_offsets(text: str, label: str) -> List[int]:
    """Where the paper refers to this compound. Case-SENSITIVE."""
    offs = []
    for form in mention_forms(label):
        if not form:
            continue
        lab = re.escape(form)
        # ONLY the parenthesised heading form. In an experimental section a compound's own
        # characterisation follows "...-4-(dimethylamino)-2-butenamide (38)."; a bare "38." or a
        # table reference sits next to formulas belonging to intermediates, and attributing those
        # produced most of this layer's early false positives.
        for m in re.finditer(r"\(\s*%s\s*\)" % lab, text):
            offs.append(m.start())
    return sorted(set(offs))


def classify_formula_delta(stated: collections.Counter, mapped: collections.Counter) -> Tuple[str, dict]:
    """-> (verdict, delta). verdict in {match, adduct, salt_or_solvate, mismatch}.

    A published formula legitimately differs from the free-base structure ChEMBL stores in three
    ways at once: the ion that was weighed (M+H, M+Na, M+Na+CH3OH -- doc_46752 prints exactly that),
    the counterion of the salt that was analysed (doc_126152's elemental analyses are of tosylate
    salts), and the solvate of crystallisation. Enumerating these one at a time missed combinations
    and produced false "shared shapes" across a whole paper, so the remainder is instead decomposed
    against a small basis, allowing up to two units plus a two-proton ionisation slop. Only a
    remainder that will NOT decompose is reported as a disagreement.
    """
    if stated == mapped:
        return "match", {}
    rem = collections.Counter({k: stated.get(k, 0) - mapped.get(k, 0)
                               for k in set(stated) | set(mapped)})
    rem = collections.Counter({k: v for k, v in rem.items() if v})

    basis = dict(ADDENDA)
    basis.update({"Na": parse_formula("Na"), "K": parse_formula("K"),
                  "NH3": parse_formula("NH3"), "MeCN": parse_formula("C2H3N"),
                  "acetone": parse_formula("C3H6O")})

    def residual_is_protons(r, limit=2):
        return set(r) <= {"H"} and abs(r.get("H", 0)) <= limit

    def sub(r, add, k):
        return collections.Counter({e: r.get(e, 0) - add.get(e, 0) * k
                                    for e in set(r) | set(add)})

    # bare ionisation / protonation
    if residual_is_protons(rem, 2):
        return "adduct", {"ionisation_H": rem.get("H", 0)}
    names = sorted(basis)
    for i, n1 in enumerate(names):
        for k1 in (1, 2, 3):
            r1 = sub(rem, basis[n1], k1)
            r1 = collections.Counter({k: v for k, v in r1.items() if v})
            if residual_is_protons(r1, 2):
                kind = "adduct" if n1 in ("Na", "K", "NH3") else "salt_or_solvate"
                return kind, {"unit": n1, "n": k1, "ionisation_H": r1.get("H", 0)}
            for n2 in names[i:]:
                for k2 in (1, 2):
                    r2 = sub(r1, basis[n2], k2)
                    r2 = collections.Counter({k: v for k, v in r2.items() if v})
                    if residual_is_protons(r2, 2):
                        kind = ("adduct" if {n1, n2} & {"Na", "K", "NH3"}
                                else "salt_or_solvate")
                        return kind, {"units": [[n1, k1], [n2, k2]],
                                      "ionisation_H": r2.get("H", 0)}
    return "mismatch", dict(rem)


def sweep_formula(text: str, mapped_by_label: Dict[str, collections.Counter],
                  window: int = 1600, blockers: Optional[List[str]] = None,
                  stats: Optional[dict] = None) -> List[dict]:
    """Attribute each stated formula to the nearest PRECEDING mention of a label we mapped.

    PRECISION RULES, learned the hard way on doc_21491 and doc_13760, where the first version
    attributed three mutually contradictory formulas to one label:
      * ONE VERDICT PER LABEL. If ANY formula attributed to a label matches the mapped structure
        (exactly, as an adduct, or as a salt/solvate), the label is CONFIRMED and no mismatch is
        reported for it. A paper states several formulas per paragraph (parent, M+H, intermediates)
        and the layer must not report the ones that happen not to be this compound's.
      * TRUNCATION GUARD. The PDF text layer yields fragments like "C29H27" with the heteroatoms
        shorn off. A stated formula carrying no heteroatom is discarded when the mapped structure
        has one -- it is a reading artefact, not a disagreement.
      * A 900-character window, i.e. roughly one experimental paragraph.
      * BLOCKERS (added with the repaired packets). `blockers` are compounds the paper names but
        ChEMBL never registered -- packet repair mines them out of the text as
        compound_labels_mined with below_chembl_floor=True, 96 of them across 15 packets, mostly
        prose-named design parents. They have no mapped structure, so they cannot be checked; but
        their characterisation paragraphs state formulas, and before the repair those formulas were
        attributed to whichever KEY label happened to precede them. That is exactly the shape of
        this layer's largest false-positive class (doc_9709: "Anal. (C6H7C1-N20)" belongs to a
        chloropyrimidine intermediate in the same paragraph, not to compound 17). A formula whose
        nearest preceding parenthesised mention is a blocker is therefore attributed to NOBODY
        rather than to the key label behind it."""
    block = {str(b).strip() for b in (blockers or [])} - set(mapped_by_label)
    caps = caption_spans(text)
    mentions: List[Tuple[int, str, bool]] = []
    for lab in mapped_by_label:
        for off in label_mention_offsets(text, lab):
            if not in_spans(off, caps):
                mentions.append((off, lab, False))
    for lab in block:
        for off in label_mention_offsets(text, lab):
            if not in_spans(off, caps):
                mentions.append((off, lab, True))
    mentions.sort()
    if stats is not None:
        stats.setdefault("blocker_labels", sorted(block))
        stats.setdefault("blocker_mentions", sum(1 for m in mentions if m[2]))
        stats.setdefault("formulas_withheld_from_a_key_label_by_a_blocker", 0)
        stats.setdefault("withheld_detail", [])
    if not mentions:
        return []
    offs = [m[0] for m in mentions]

    import bisect
    findings = []
    for m in FORMULA_CUE.finditer(text):
        pos = m.start()
        if in_spans(pos, caps):
            continue
        i = bisect.bisect_right(offs, pos) - 1
        if i < 0:
            continue
        off, lab, is_blocker = mentions[i]
        if pos - off > window:
            continue
        if is_blocker:
            # the nearest compound heading before this formula is a compound ChEMBL does not hold
            if stats is not None:
                stats["formulas_withheld_from_a_key_label_by_a_blocker"] += 1
                if len(stats["withheld_detail"]) < 20:
                    j = i - 1
                    while j >= 0 and mentions[j][2]:
                        j -= 1
                    stats["withheld_detail"].append({
                        "unregistered_label": lab,
                        "stated_formula": m.group(1),
                        "would_have_been_attributed_to": mentions[j][1] if j >= 0 else None,
                        "quote": re.sub(r"\s+", " ", text[max(0, pos - 90):pos + 60]),
                    })
            continue
        mapped = mapped_by_label[lab]
        # try every PDF re-reading of the token; the most favourable verdict wins, because a
        # disagreement is only evidence if NO legitimate reading of the printed string agrees
        best = None
        for token in formula_readings(m.group(1)):
            stated = parse_formula(token)
            if implausible(stated):
                continue
            # truncation guard: a C/H-only token against a heteroatom-bearing structure is a bad read
            if set(stated) <= {"C", "H"} and (set(mapped) - {"C", "H"}):
                continue
            v, d = classify_formula_delta(stated, mapped)
            rank = {"match": 0, "adduct": 1, "salt_or_solvate": 2, "mismatch": 3}[v]
            if best is None or rank < best[0]:
                best = (rank, v, d, token)
        if best is None:
            continue
        _, verdict, delta, token = best
        stated = parse_formula(token)
        findings.append({
            "label": lab,
            "stated": token,
            "stated_raw": m.group(1),
            "one_digit_from_match": (verdict == "mismatch" and one_digit_from_match(token, mapped)),
            "mapped_formula": "".join("%s%s" % (e, mapped[e] if mapped[e] > 1 else "")
                                      for e in sorted(mapped)),
            "verdict": verdict,
            "delta": delta,
            "distance_chars": pos - off,
            "quote": re.sub(r"\s+", " ", text[max(0, pos - 90):pos + 60]),
        })

    # one verdict per label: any supporting formula clears the label outright
    supported = {f["label"] for f in findings
                 if f["verdict"] in ("match", "adduct", "salt_or_solvate")}
    kept, seen = [], set()
    for f in sorted(findings, key=lambda x: x["distance_chars"]):
        if f["verdict"] == "mismatch":
            if f["label"] in supported or f["label"] in seen:
                continue
            seen.add(f["label"])
        kept.append(f)
    return kept


# --------------------------------------------------------------------------------------------
# (a) MW: molecular-weight column cross-check
# --------------------------------------------------------------------------------------------

MW_HEADER = re.compile(r"\b(?:MW|M\.?W\.?|mol\.?\s*wt|molecular\s+weight)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])(\d{2,4}(?:\.\d+)?)(?![\w.]*[×x]\s*10)")


def sweep_mw(tables, mapped_mw: Dict[str, float], tol: float = 1.6) -> List[dict]:
    """The MW header is looked for in EVERY row, not only row 0.

    Measured on the repaired corpus: 8 tables carry an MW header somewhere, 1 of them in row 0 --
    which is why this sweep fired on a single paper. Widening it is cheap, but 7 of those 8 headers
    are PROSE that happens to say "molecular weight (459 g/mol)" or "MW = 452.52", swept into a
    table block by the reconstruction, so a header found below row 0 is only honoured when its own
    cell can be resolved to a COLUMN (exactly one cell of a multi-cell row names the MW). Row 0
    keeps the original whole-row behaviour so the one paper this sweep already catches, doc_21189,
    cannot regress."""
    findings = []
    for tb in tables or []:
        rows = tb.get("rows") or []
        if not rows:
            continue
        hdr = None
        for i, r in enumerate(rows):
            if MW_HEADER.search(" ".join(str(c) for c in r if c)):
                hdr = i
                break
        if hdr is None:
            continue
        header = rows[hdr]
        named = [i for i, c in enumerate(header) if MW_HEADER.search(str(c or ""))]
        nonempty = [c for c in header if str(c or "").strip()]
        col = named[0] if (len(named) == 1 and len(nonempty) > 1) else None
        if hdr > 0 and col is None:
            continue                      # prose that mentions a molecular weight, not a column
        mode = "column_resolved" if col is not None else "row_scan"
        for row in rows[hdr + 1:]:
            cell = " ".join(str(c) for c in row if c).strip()
            if not cell:
                continue
            first = cell.split()[0].strip(",;")
            if first not in mapped_mw:
                continue
            scan = str(row[col] or "") if (col is not None and col < len(row)) else cell
            nums = [float(n) for n in NUMBER.findall(scan)]
            plausible = [n for n in nums if 150.0 <= n <= 2500.0]
            if not plausible:
                continue
            mw = mapped_mw[first]
            if any(abs(n - mw) <= tol for n in plausible):
                continue
            best = min(plausible, key=lambda n: abs(n - mw))
            findings.append({
                "label": first,
                "table": tb.get("table"),
                "header_row_index": hdr,
                "attribution": mode,
                "tabulated_candidates": plausible,
                "mapped_mw": round(mw, 2),
                "closest_delta_da": round(best - mw, 2),
                "verdict": "mismatch",
                "quote": re.sub(r"\s+", " ", cell)[:160],
            })
    return findings


# --------------------------------------------------------------------------------------------
# (a) TABLE FORMULA COLUMN -- the same formula channel, reading the evidence the repair recovered
# --------------------------------------------------------------------------------------------
# Packet repair took usable tables from 134 to 297 and label-bearing rows from 1,466 to 3,588, and
# the single most common identity-bearing column in this corpus is the published empirical formula:
# 148 tables now carry a formula header against 82 before. A formula read out of a compound's OWN
# TABLE ROW is attributed by the row, not by prose proximity, which removes the dominant failure
# mode of sweep_formula. It is still the FORMULA CHANNEL (3 true / 5 false / 1 unresolved by hand),
# so it is wired to CONFIRM and to RAISE A REVIEW, never to quarantine: see sweep_paper.

FORMULA_HEADER = re.compile(r"\b(?:empirical\s+formula|formula|anal\w*)\b", re.I)
FORMULA_TOKEN = re.compile(r"\bC\d{1,3}H\d{1,3}(?:[A-Za-z][a-z]?\d{0,3})*\b")


MONOISOTOPIC = {
    "C": 12.0, "H": 1.0078250319, "N": 14.0030740052, "O": 15.9949146221, "S": 31.97207069,
    "P": 30.97376151, "F": 18.9984032, "Cl": 34.96885271, "Br": 78.9183376, "I": 126.904468,
    "Si": 27.9769265327, "Se": 79.9165196, "B": 11.0093055, "Na": 22.98976967, "K": 38.9637069,
}
HRMS_NUMBER = re.compile(r"(?<![\w.])(\d{2,4}\.\d{2,6})(?![\w.])")


def exact_mass_of_counts(counts: collections.Counter) -> Optional[float]:
    m = 0.0
    for e, n in counts.items():
        if e not in MONOISOTOPIC:
            return None
        m += MONOISOTOPIC[e] * n
    return m


def hrms_confirms(scan: str, mapped: collections.Counter, tol: float = 0.02) -> Optional[dict]:
    """Does a high-precision mass in this row agree with the MAPPED structure?

    The formula column and the calcd/found columns are the same table's own two statements about
    one compound, and when they disagree the MASS is the one that was measured. doc_16418 is the
    case that forced this: the formula cell for 13b prints C10H13N5O7PS against a mapped
    2-chloroadenosine monophosphate, but the table's own calcd 382.0319 is [M+H]+ of the MAPPED
    chloro structure to four decimal places, so ChEMBL is right and the formula cell is a bad read.
    A mass is only read at >=2 decimal places, which is HRMS precision; melting points and yields
    cannot reach it.
    """
    m = exact_mass_of_counts(mapped)
    if m is None:
        return None
    ions = {"M": m, "M+H": m + 1.00728, "M-H": m - 1.00728, "M+Na": m + 22.98922,
            "M+NH4": m + 18.03383, "M+K": m + 38.96316}
    for tok in HRMS_NUMBER.findall(scan or ""):
        v = float(tok)
        for name, want in ions.items():
            if abs(v - want) <= tol:
                return {"ion": name, "tabulated": v, "expected": round(want, 4)}
    return None


def sweep_table_formulas(tables, mapped_by_label: Dict[str, collections.Counter]) -> List[dict]:
    """Per-row formula cross-check. One verdict per label; a match anywhere clears the label."""
    findings = []
    for tb in tables or []:
        rows = tb.get("rows") or []
        if not rows:
            continue
        hdr = None
        for i, r in enumerate(rows):
            if FORMULA_HEADER.search(" ".join(str(c) for c in r if c)):
                hdr = i
                break
        if hdr is None:
            continue
        header = rows[hdr]
        named = [i for i, c in enumerate(header) if FORMULA_HEADER.search(str(c or ""))]
        nonempty = [c for c in header if str(c or "").strip()]
        col = named[0] if (len(named) == 1 and len(nonempty) > 1) else None
        for row in rows[hdr + 1:]:
            cells = [str(c or "") for c in row]
            joined = " ".join(c for c in cells if c.strip()).strip()
            if not joined:
                continue
            # the row's own label: the leading token of the row, or of any cell that is exactly a
            # mapped label (a reconstructed row does not always put the number first)
            lab = None
            first = joined.split()[0].strip(",;")
            if first in mapped_by_label:
                lab = first
            else:
                for c in cells:
                    t = c.strip().strip(",;")
                    if t in mapped_by_label:
                        lab = t
                        break
            if lab is None:
                continue
            scan = cells[col] if (col is not None and col < len(cells) and cells[col].strip()) else joined
            tokens = FORMULA_TOKEN.findall(scan)
            if not tokens:
                continue
            mapped = mapped_by_label[lab]
            best = None
            for raw in tokens:
                for token in formula_readings(raw):
                    stated = parse_formula(token)
                    if implausible(stated):
                        continue
                    if set(stated) <= {"C", "H"} and (set(mapped) - {"C", "H"}):
                        continue            # truncation guard, as in the prose sweep
                    v, d = classify_formula_delta(stated, mapped)
                    rank = {"match": 0, "adduct": 1, "salt_or_solvate": 2, "mismatch": 3}[v]
                    if best is None or rank < best[0]:
                        best = (rank, v, d, token, raw)
            if best is None:
                continue
            _, verdict, delta, token, raw = best
            hr = hrms_confirms(joined, mapped) if verdict == "mismatch" else None
            if hr:
                verdict, delta = "match_by_tabulated_exact_mass", hr
            findings.append({
                "label": lab,
                "table": tb.get("table"),
                "header_row_index": hdr,
                "attribution": "column_resolved" if col is not None else "row_scan",
                "stated": token,
                "stated_raw": raw,
                "one_digit_from_match": (verdict == "mismatch"
                                         and one_digit_from_match(token, mapped)),
                "mapped_formula": "".join("%s%s" % (e, mapped[e] if mapped[e] > 1 else "")
                                          for e in sorted(mapped)),
                "verdict": verdict,
                "delta": delta,
                "quote": re.sub(r"\s+", " ", joined)[:160],
            })
    # one verdict per label: an agreeing row clears the label outright
    ok = {f["label"] for f in findings if f["verdict"] != "mismatch"}
    out, seen = [], set()
    for f in findings:
        if f["verdict"] == "mismatch":
            if f["label"] in ok or f["label"] in seen:
                continue
            seen.add(f["label"])
        out.append(f)
    return out


# --------------------------------------------------------------------------------------------
# (b) STEREO: printed D/L peptide sequence vs the mapped structure's CIP multiset
# --------------------------------------------------------------------------------------------

# alpha-carbon CIP for the L form; D is the opposite. Residues with >1 centre are listed with
# n_centres so a sequence containing them can be skipped rather than mis-counted.
AA_L_CIP = {
    "Ala": "S", "Arg": "S", "Asn": "S", "Asp": "S", "Cys": "R", "Gln": "S", "Glu": "S",
    "His": "S", "Leu": "S", "Lys": "S", "Met": "S", "Phe": "S", "Pro": "S", "Ser": "S",
    "Trp": "S", "Tyr": "S", "Val": "S", "Phg": "S", "Cha": "S", "Pip": "S", "Thg": "S",
    "Dpg": "S", "Nva": "S", "Nle": "S", "Abu": "S", "Hyp": "S", "Thi": "S", "Tic": "S",
}
AA_MULTI = {"Thr", "Ile", "alloIle", "alloThr", "Oic", "Hyp"}  # >1 centre or ring-fusion
AA_ACHIRAL = {"Gly", "Sar", "Aib", "MeAla"}
AA_FIXED = {"Thz": "R"}  # footnote-defined building blocks

SEQ = re.compile(
    r"cyclo\s*\(\s*-?((?:(?:[DLdl]-)?[A-Za-z]{3,8}\d?-?\s*){3,10})\)\s*(?:\(\s*([\w'\-]+)\s*\))?"
)


def expected_cip_multiset(seq_text: str) -> Optional[collections.Counter]:
    """L is implicit when no D/L prefix is printed (house style of the peptide papers)."""
    # Splitting on "-" alone detaches the configuration prefix: "D-Trp1" becomes ["D", "Trp1"],
    # and "D" then fails to parse as a residue. Re-attach a lone D/L token to the next residue.
    raw = [t for t in re.split(r"-", re.sub(r"\s+", "", seq_text)) if t]
    toks, pending = [], ""
    for t in raw:
        if t in ("D", "L", "d", "l"):
            pending = t.upper()
            continue
        toks.append((pending or "", t))
        pending = ""
    out = collections.Counter()
    for conf, tok in toks:
        m = re.match(r"^((?:allo)?[A-Za-z]{2,7}?)\d*$", tok)
        if not m:
            return None
        res = m.group(1)
        res = res[0].upper() + res[1:]
        if res in AA_ACHIRAL:
            continue
        if res in AA_MULTI:
            return None  # cannot count centres reliably; stay silent rather than guess
        if res in AA_FIXED:
            out[AA_FIXED[res]] += 1
            continue
        if res not in AA_L_CIP:
            return None
        l_cip = AA_L_CIP[res]
        is_d = (conf or "L").upper() == "D"
        out["R" if (l_cip == "S") == is_d else "S"] += 1
    return out or None


def cip_multiset(mol) -> Optional[collections.Counter]:
    if mol is None:
        return None
    try:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        centres = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                            useLegacyImplementation=False)
    except Exception:
        return None
    c = collections.Counter(code for _, code in centres)
    if any(code not in ("R", "S") for code in c):
        return None
    return c


def sweep_stereo(text: str, mols_by_label: Dict[str, object]) -> List[dict]:
    findings = []
    for m in SEQ.finditer(text):
        seq, lab = m.group(1), m.group(2)
        if not lab:
            continue
        if lab not in mols_by_label:
            cands = [k for k in mols_by_label if lab in mention_forms(k)]
            if len(cands) != 1:      # ambiguous -> no structure rather than a guess
                continue
            lab = cands[0]
        exp = expected_cip_multiset(seq)
        if not exp:
            continue
        got = cip_multiset(mols_by_label[lab])
        if not got or sum(got.values()) != sum(exp.values()):
            continue
        mirror = collections.Counter({"R": exp.get("S", 0), "S": exp.get("R", 0)})
        if got == exp:
            continue
        if got == mirror:
            findings.append({
                "label": lab,
                "printed_sequence": re.sub(r"\s+", "", seq),
                "expected_cip": dict(exp),
                "mapped_cip": dict(got),
                "verdict": "enantiomer_of_published",
                "quote": re.sub(r"\s+", " ", text[m.start():m.end()])[:180],
            })
        else:
            findings.append({
                "label": lab,
                "printed_sequence": re.sub(r"\s+", "", seq),
                "expected_cip": dict(exp),
                "mapped_cip": dict(got),
                "verdict": "stereo_count_mismatch",
                "quote": re.sub(r"\s+", " ", text[m.start():m.end()])[:180],
            })
    return findings


# --------------------------------------------------------------------------------------------
# PRECISION, CHECKED BY HAND against data/v9_repr100/tasks/<paper>.json
# --------------------------------------------------------------------------------------------
# Recorded here rather than recomputed, because each line required reading the packet. Verdicts are
# about THIS layer's finding, not about the paper.
PRECISION_HAND_CHECK = [
    # --- duplicate-structure channel (criterion c) -------------------------------------------
    {"paper": "doc_8136", "channel": "duplicate_structure", "finding": "VI-11/VI-13/VI-14/VI-17",
     "verdict": "true_positive",
     "evidence": "all four compound_keys carry molregno 62432; the paper reports them as four "
                 "distinct Table VI entries"},
    {"paper": "doc_13102", "channel": "duplicate_structure", "finding": "10 / 7a",
     "verdict": "true_positive", "evidence": "one record (molregno 115545) under two keys"},
    {"paper": "doc_11945", "channel": "duplicate_structure", "finding": "20 / 21",
     "verdict": "true_positive", "evidence": "one record (molregno 140760) under two keys"},
    {"paper": "doc_17443", "channel": "duplicate_structure", "finding": "42 (isomer A) / 43 (isomer B)",
     "verdict": "true_positive",
     "evidence": "the labels themselves say isomer A and isomer B; both carry molregno 22379, so "
                 "the isomerism is not represented"},
    {"paper": "doc_47097", "channel": "duplicate_structure", "finding": "(+)-13 / (-)-13 / 13",
     "verdict": "true_positive",
     "evidence": "both enantiomers and the racemate collapse onto one record"},
    {"paper": "doc_13375", "channel": "duplicate_structure", "finding": "17f / 17f'",
     "verdict": "true_positive",
     "evidence": "diastereomeric sulfoxides, both molregno 8445"},
    {"paper": "doc_16893", "channel": "duplicate_structure", "finding": "4C2 / Zn-4C2 and 12 more",
     "verdict": "false_positive_of_this_layer__fixed",
     "evidence": "ChEMBL stores '...cc1' and '...cc1.[Zn]' -- it is RIGHT. An earlier version "
                 "compared salt-stripped parents, and FragmentParent removed the zinc, "
                 "manufacturing 15 collisions and 30 flagged labels. The duplicate test now "
                 "compares structures AS DEPOSITED and these 13 are reported separately as "
                 "counterion/metal-only collisions, which never trigger a quarantine."},
    {"paper": "doc_126152", "channel": "duplicate_structure", "finding": "3 / 13",
     "verdict": "true_but_not_an_identity_fault",
     "evidence": "bromide and tosylate salts of one cation; a real null edit if a pair is drawn "
                 "across them, but not a mis-mapped compound_key"},
    # --- formula channel (criterion a) --------------------------------------------------------
    {"paper": "doc_21491", "channel": "shared_shape", "finding": "36, 37, 38 share delta {O:+1,H:-2}",
     "verdict": "true_positive",
     "evidence": "compound 38 is the phenylurea, Anal. C30H28ClN7O3; the mapped structure is an "
                 "aminal. The shared delta is exactly a lost amide carbonyl, and the sweep "
                 "reproduces the validators' 'all three amide replacements' independently"},
    {"paper": "doc_97607", "channel": "formula", "finding": "14, delta {C:+2,H:+5}",
     "verdict": "true_positive",
     "evidence": "published 14 is the diethyl bis-valinate (calcd C28H37N2O6Se2); mapped is the "
                 "dimethyl ester"},
    {"paper": "doc_13760", "channel": "formula+multi", "finding": "20b",
     "verdict": "true_positive",
     "evidence": "published Anal. C24H20O9 against a mapped C27H24O9, and the label carries two "
                 "molregnos with different structures"},
    {"paper": "doc_46752", "channel": "shared_shape", "finding": "{Br:1,F:1,Na:1} over 12, 15, 18",
     "verdict": "false_positive",
     "evidence": "the stated formulas are sodiated mass-spec ions of OTHER halogenated analogues "
                 "in the same paragraph; the shape is an artefact of attribution, not a fault"},
    {"paper": "doc_52754", "channel": "formula", "finding": "5b, delta {O:+21}",
     "verdict": "false_positive",
     "evidence": "'C22H23N3O2 1.25H2O' -- the middot is extracted as a digit, so O2 reads as O23"},
    {"paper": "doc_14594", "channel": "formula", "finding": "52, delta {O:-1,S:-1}",
     "verdict": "false_positive",
     "evidence": "'Anal. (C21H24N4- OS)' is hyphenated across a line break; the captured token "
                 "stops at the hyphen. The full formula MATCHES the mapped structure"},
    {"paper": "doc_9709", "channel": "formula", "finding": "17, delta {C:-13,...}",
     "verdict": "false_positive",
     "evidence": "'Anal. (C6H7C1-N20)' belongs to a chloropyrimidine intermediate described in the "
                 "same paragraph, not to compound 17"},
    {"paper": "doc_15286", "channel": "formula", "finding": "11, delta {N:+1}",
     "verdict": "false_positive",
     "evidence": "ESI MS 313 [M+H]+ gives M=312, which matches the mapped C13H16N2O5S; the "
                 "printed Anal. N3 is the paper's own slip, so ChEMBL is right"},
    # --- table formula column (criterion a, added with the repaired packets) ------------------
    {"paper": "doc_16418", "channel": "table_formula", "finding": "13b, delta {S:+1,Cl:-1}",
     "verdict": "false_positive__now_suppressed_by_the_row_s_own_mass",
     "evidence": "the formula cell prints C10H13N5O7PS against a mapped 2-chloroadenosine "
                 "5'-monophosphate, but the same row's calcd 382.0319 is [M+H]+ of the MAPPED "
                 "chloro structure to 4 dp (381.0241 + 1.00728). ChEMBL is right and the formula "
                 "cell is a bad read, so hrms_confirms() now clears the label"},
    {"paper": "doc_21693", "channel": "table_formula", "finding": "38 {N:+1} and 44 {C:+10}",
     "verdict": "one_false_positive_one_unresolved",
     "evidence": "44's printed C28H10F4N2O2S against a mapped C18H10F4N2O2S is the leading digit "
                 "misread (the row's substituents match 38's pattern); 38's N3-against-N2 is a "
                 "single digit and could be either the paper's own slip (cf. doc_15286) or a real "
                 "fault. Both are one_digit_from_match and both sit in REVIEW, not quarantine"},
    {"paper": "doc_14348", "channel": "table_formula", "finding": "1l, delta {O:-1}",
     "verdict": "unresolved",
     "evidence": "'1l 4-NO2 nde C42H51N9O10,1.5H2O,AcOH' against a mapped C42H51N9O11, with the "
                 "other 12 members of the same table confirming. One digit from agreement and no "
                 "mass in the row to settle it; correctly routed to review"},
    {"paper": "doc_9720", "channel": "table_formula",
     "finding": "3-13 {Og:+1,O:-3} and 3-16 {Ng:+5,...}",
     "verdict": "false_positive_of_this_layer__fixed",
     "evidence": "'C27H36N2OgS' and 'C34H42ClNg05S' -- O3 read as Og (oganesson) and N3 as Ng. "
                 "implausible() now rejects any formula carrying an element outside "
                 "PLAUSIBLE_ELEMENTS, which removes both"},
    {"paper": "doc_16614", "channel": "formula",
     "finding": "2, delta {C:+3,H:+5,Cl:-1} -- repaired packets only",
     "verdict": "false_positive_of_this_layer__fixed",
     "evidence": "the repair splices recovered captions into paper_text, and a Figure 2 caption "
                 "('...mazindol (1) or homomazindol (2)') landed 119 chars before compound 8's "
                 "Anal. (C20H20N2O), which is compound 8's own and matches it. A caption is not a "
                 "characterisation heading: CAPTION_BLOCK spans are now excluded from attribution"},
    {"paper": "doc_17246", "channel": "shared_shape", "finding": "{O:+2} over 9, 20, 27",
     "verdict": "unresolved",
     "evidence": "could not be settled from the packet: compound 20's own Anal. sits in the "
                 "preceding paragraph and the bibliography numbers entries '(20)' identically to "
                 "a compound mention. The references section is now stripped, but this finding "
                 "stays unconfirmed either way"},
]

PRECISION_SUMMARY = {
    "note": "Hand-checked against the packet text; see PRECISION_HAND_CHECK for each call.",
    "duplicate_structure_channel": {
        "checked": 8, "true_positive": 6, "true_but_not_identity_fault": 1,
        "false_positive_now_fixed": 1,
        "reading": "the highest-precision channel, and the one a per-compound audit cannot see",
    },
    "formula_and_shared_shape_channel": {
        "checked": 9, "true_positive": 3, "false_positive": 5, "unresolved": 1,
        "reading": "NOT usable as standalone evidence. The failures are overwhelmingly PDF "
                   "text-layer artefacts (middot read as a digit, formulas hyphenated across a "
                   "line break, Cl read as CI) and formulas belonging to intermediates in the "
                   "same paragraph. It earns its place only when it produces a SHARED SHAPE, and "
                   "even then 1 of 3 shared shapes was an artefact. This is why a formula-only "
                   "paper is tiered 'review' and never auto-quarantined.",
    },
    "table_formula_channel": {
        "checked": 5, "true_positive": 0, "false_positive_now_fixed": 3, "unresolved": 2,
        "labels_confirmed_corpus_wide": 122,
        "reading": "Its value in this corpus is CONFIRMATION, not detection: 122 labels agree with "
                   "the formula printed in their own table row, while every one of the 5 "
                   "disagreements it raised was either a text-layer artefact (3, now suppressed by "
                   "an element whitelist and by the row's own HRMS mass) or a single-digit "
                   "difference that cannot be settled from the packet (2). It is tiered REVIEW "
                   "and is deliberately excluded from the two-signal test, so formula evidence "
                   "alone still cannot quarantine a paper.",
    },
}


# --------------------------------------------------------------------------------------------
# the compounds ChEMBL never registered
# --------------------------------------------------------------------------------------------

def mined_below_chembl_floor(task: dict, labels: Dict[str, list]) -> List[str]:
    """Labels packet repair mined out of the paper that sit BELOW ChEMBL's label floor.

    96 of them across 15 packets. They are mostly prose-named design PARENTS, so there is nothing
    to identity-check them against: no molregno, no structure, no formula from the key. This layer
    therefore cannot verify them, and says so -- what it CAN do is stop their characterisation
    paragraphs from being read as evidence against a registered neighbour (see sweep_formula's
    blockers). A mined label that IS in the key is not a blocker; it is the key label itself.
    """
    out = []
    for d in task.get("compound_labels_mined_detail") or []:
        if not isinstance(d, dict) or not d.get("below_chembl_floor"):
            continue
        lab = d.get("label")
        if lab is None:
            continue
        lab = str(lab).strip()
        if lab and lab not in labels:
            out.append(lab)
    return sorted(set(out))


# --------------------------------------------------------------------------------------------
# paper sweep
# --------------------------------------------------------------------------------------------

def sweep_paper(doc_num: str, task: dict, labels: Dict[str, list], max_labels: int) -> dict:
    """One paper -> its fault candidates. doc_num is the BARE number ("6690"), which is how
    ANSWER_KEY_DO_NOT_SHIP.json is keyed; an earlier script looked up "doc_6690" and silently
    blanked every structure."""
    text = strip_references(task.get("paper_text") or "")
    idx = LabelIndex(labels)

    mols, mapped_formula, mapped_mw, canon_by_label = {}, {}, {}, {}
    parent_canon: Dict[str, str] = {}
    multi, unparsable = [], 0
    for lab in list(labels)[:max_labels]:
        sms = smiles_of_entries(labels[lab])
        parents = []
        for sm in sms:
            p = largest_fragment(mol_of(sm))
            if p is not None:
                parents.append(p)
        if not parents:
            unparsable += len(sms)
            continue
        distinct = sorted({canon(p) for p in parents})
        if len(distinct) > 1:
            multi.append({
                "label": lab,
                "n_structures": len(distinct),
                "molregnos": [e.get("molregno") for e in labels[lab] if isinstance(e, dict)],
                "canonical_smiles": distinct,
                "formulas": sorted({"".join(sorted(CalcMolFormula(p))) and CalcMolFormula(p)
                                    for p in parents}),
                "verdict": "label_maps_to_multiple_structures",
            })
        p = parents[0]
        mols[lab] = p
        mapped_formula[lab] = formula_counts(p)
        mapped_mw[lab] = Descriptors.MolWt(p)
        # The duplicate test compares the structures AS DEPOSITED, never the salt-stripped parents.
        # Comparing parents made this layer report 15 "duplicates" in doc_16893, where ChEMBL
        # correctly stores the free sulfonamide and its zinc complex as "...cc1" and "...cc1.[Zn]":
        # FragmentParent removed the metal and manufactured the collision. A counterion- or
        # metal-only difference is reported separately and never triggers an identity quarantine.
        canon_by_label[lab] = canon(mol_of(sms[0]))
        parent_canon[lab] = canon(p)

    # (c) two distinct labels, one structure
    by_struct = collections.defaultdict(list)
    for lab, c in canon_by_label.items():
        by_struct[c].append(lab)
    def molregnos_of(lab):
        return sorted({e.get("molregno") for e in (labels.get(lab) or [])
                       if isinstance(e, dict) and e.get("molregno") is not None})

    # counterion/metal-only collisions: parents agree, deposited structures do not
    by_parent = collections.defaultdict(list)
    for lab, c in parent_canon.items():
        by_parent[c].append(lab)
    salt_only = [{"labels": sorted(v), "parent_smiles": k,
                  "deposited_smiles": sorted({canon_by_label[l] for l in v}),
                  "verdict": "differ_only_by_counterion_or_metal__not_an_identity_fault"}
                 for k, v in by_parent.items()
                 if len(v) > 1 and len({canon_by_label[l] for l in v}) > 1]

    dup = []
    for k, v in by_struct.items():
        if len(v) <= 1:
            continue
        regs = {lab: molregnos_of(lab) for lab in sorted(v)}
        flat = {r for rs in regs.values() for r in rs}
        dup.append({
            "labels": sorted(v),
            "canonical_smiles": k,
            "molregnos": regs,
            # one ChEMBL record reused under several compound_keys is a mapping collision; several
            # records that canonicalise alike is a registration/representation fault
            "subtype": ("one_record_under_several_labels" if len(flat) == 1
                        else "several_records_one_structure"),
            "verdict": "distinct_labels_same_structure",
        })

    blockers = mined_below_chembl_floor(task, labels)
    fstats: dict = {}
    fo = sweep_formula(text, mapped_formula, blockers=blockers, stats=fstats) if text else []
    mw = sweep_mw(task.get("tables"), mapped_mw)
    st = sweep_stereo(text, mols) if text else []

    # the recovered tables, read by the SAME formula channel, attributed by the compound's own row
    tf = sweep_table_formulas(task.get("tables"), mapped_formula)
    tf_ok = sorted({f["label"] for f in tf if f["verdict"] != "mismatch"})
    tf_bad = [f for f in tf if f["verdict"] == "mismatch"]

    # A published formula in the compound's own table row AGREES with the mapped structure: the
    # prose-proximity mismatch for that same label is then a bad read or a neighbour's formula,
    # which is what 5 of this channel's 9 hand-checked findings turned out to be.
    cleared = sorted({f["label"] for f in fo
                      if f["verdict"] == "mismatch" and f["label"] in tf_ok})
    fo_bad = [f for f in fo if f["verdict"] == "mismatch" and f["label"] not in tf_ok]
    # (b) shared disagreement shape: >=2 labels off by the same element delta
    shapes = collections.defaultdict(set)
    for f in fo_bad:
        shapes[json.dumps(f["delta"], sort_keys=True)].add(f["label"])
    shared = [{"delta": json.loads(k), "labels": sorted(v), "verdict": "shared_disagreement_shape"}
              for k, v in shapes.items() if len(v) > 1]

    # the same shape computed over the table column. NOT promoted to "strong": no shared shape from
    # a table formula has been hand-checked, and 1 of the 3 hand-checked PROSE shared shapes was an
    # attribution artefact. Reported so the promotion can be decided on evidence later.
    tshapes = collections.defaultdict(set)
    for f in tf_bad:
        tshapes[json.dumps(f["delta"], sort_keys=True)].add(f["label"])
    tshared = [{"delta": json.loads(k), "labels": sorted(v),
                "verdict": "shared_disagreement_shape__table_formula_column__review_only"}
               for k, v in tshapes.items() if len(v) > 1]

    flagged = set()
    for f in fo_bad + mw + st + multi + tf_bad:
        flagged.add(f["label"])
    for d in dup:
        flagged.update(d["labels"])

    # criterion (b) also covers the MW column: several rows of one table disagreeing is a
    # deposition fault in that paper, not several independent slips. doc_21189's own note --
    # "every 6432xx ChEMBL record for this paper is 86-255 Da lighter than the tabulated MW" --
    # is exactly this shape.
    # TIERING. "strong" is reserved for PAPER-SHAPED evidence -- the thing the per-compound audit
    # cannot see: several labels failing the same way, two labels on one structure, one label on
    # two structures, or a systematic stereo inversion. A count of isolated formula mismatches is
    # NOT paper-shaped: measured by hand (see the report's precision_hand_check), the formula
    # channel's single findings are mostly bad reads and intermediates, so they go to a review
    # queue and never to an automatic quarantine.
    # tf_bad is deliberately NOT a signal of its own: it is the same FORMULA channel as fo_bad, and
    # letting the two of them meet the "two independent signals" test would auto-quarantine a paper
    # on formula evidence alone, which the hand-check forbids (3 true / 5 false / 1 unresolved).
    n_signals = sum(bool(x) for x in (fo_bad, mw, st, multi, dup))
    if shared or multi or dup or st or len(mw) >= 2:
        tier = "strong"
    elif n_signals >= 2:
        tier = "strong"
    elif fo_bad or mw or tf_bad:
        tier = "review"
    else:
        tier = "clean"

    n_mapped = max(1, len(mols))
    share_flagged = len(flagged) / n_mapped

    return {
        "doc": "doc_%s" % doc_num,
        "doc_num": doc_num,
        "n_labels_in_key": len(labels),
        "n_labels_mapped": len(mols),
        "n_unparsable_smiles": unparsable,
        "case_colliding_label_groups": sorted(idx.colliding),
        "n_tables_in_packet": len(task.get("tables") or []),
        "n_table_rows_in_packet": sum(len(t.get("rows") or [])
                                      for t in (task.get("tables") or [])),
        "mined_labels_below_chembl_floor": blockers,
        "formula_attribution_blocking": fstats,
        "formula_attributions": len(fo),
        "formula_verdicts": dict(collections.Counter(f["verdict"] for f in fo)),
        "formula_mismatches": fo_bad[:20],
        "prose_formula_mismatches_cleared_by_own_table_row": cleared,
        "table_formula_labels_confirmed": tf_ok,
        "table_formula_mismatches": tf_bad[:20],
        "table_formula_shared_shapes": tshared,
        "mw_mismatches": mw[:20],
        "stereo_findings": st[:20],
        "shared_shapes": shared,
        "duplicate_structures": dup[:20],
        "counterion_or_metal_only_collisions": salt_only[:20],
        "multi_structure_labels": multi,
        "flagged_labels": sorted(flagged),
        "share_of_mapped_labels_flagged": round(share_flagged, 3),
        "tier": tier,
    }


# --------------------------------------------------------------------------------------------
# null edits -- three counts, each with its normalisation named
# --------------------------------------------------------------------------------------------

def null_edit_scan(df: pd.DataFrame) -> dict:
    levels = {
        "as_supplied": [],
        "after_largest_fragment": [],
        "after_largest_fragment_and_stereo": [],
    }
    both = 0
    for _, r in df.iterrows():
        a, b = mol_of(r.get("parent_smiles")), mol_of(r.get("product_smiles"))
        if a is None or b is None:
            continue
        both += 1
        uid = r.get("pair_uid")
        if canon(a) == canon(b):
            levels["as_supplied"].append(uid)
        pa, pb = largest_fragment(a), largest_fragment(b)
        if canon(pa) == canon(pb):
            levels["after_largest_fragment"].append(uid)
        if canon_nostereo(pa) == canon_nostereo(pb):
            levels["after_largest_fragment_and_stereo"].append(uid)
    return {
        "n_pairs_with_both_structures_parsed": both,
        "counts": {k: len(v) for k, v in levels.items()},
        "normalisation_declared": {
            "as_supplied": "canonical SMILES of the deposited structures, nothing stripped",
            "after_largest_fragment": "salts/counterions removed (FragmentParent), stereo kept",
            "after_largest_fragment_and_stereo": "salts removed AND all stereochemistry removed",
        },
        "interpretation": (
            "These are three different questions, not three estimates of one rate. Only "
            "'as_supplied' and 'after_largest_fragment' are candidate defects. The stereo-stripped "
            "count is NOT a defect count: a correctly represented enantiomer or diastereomer edit "
            "is a real design edit and collapses under stereo stripping. Never quote a bare "
            "'null edit rate' from these numbers."
        ),
        "pair_uids": levels,
    }


def tautomer_scan(df: pd.DataFrame) -> dict:
    """Spurious tautomer edits: different as written, same after tautomer canonicalisation.
    NORMALISE WHILE PRESERVING -- the normalised form goes in its own field, originals untouched."""
    recs = []
    for _, r in df.iterrows():
        a, b = largest_fragment(mol_of(r.get("parent_smiles"))), largest_fragment(mol_of(r.get("product_smiles")))
        if a is None or b is None:
            continue
        ca, cb = canon(a), canon(b)
        if ca == cb:
            continue
        ta, tb = taut_canon(a), taut_canon(b)
        if ta == tb:
            recs.append({
                "pair_uid": r.get("pair_uid"),
                "paper": r.get("paper_id"),
                "original_parent_smiles": r.get("parent_smiles"),
                "original_product_smiles": r.get("product_smiles"),
                "normalised_parent_smiles": ta,
                "normalised_product_smiles": tb,
                "action": "normalise_for_comparison_only__originals_preserved",
            })
    return {"n_spurious_tautomer_edits": len(recs), "records": recs}


# --------------------------------------------------------------------------------------------
# quarantine
# --------------------------------------------------------------------------------------------

def build_quarantine(df: pd.DataFrame, papers: Dict[str, dict], verdicts: dict,
                     nulls: dict, tauts: dict, policy: str = "review_first",
                     values_scan: Optional[dict] = None,
                     conjugate_scan: Optional[dict] = None) -> dict:
    """Pair-level. Preserves unaffected pairs from the same paper. No label blacklists.

    `policy`:
      * "legacy"       -- the v9.3 behaviour, bit for bit. Kept so the frozen reports can be
                          reproduced and the intended diff can be shown rather than asserted.
      * "review_first" -- v9.3.1 workstream F. Automatic exclusion survives only for a fault the
                          record itself demonstrates; every other identity flag becomes a
                          `review_queue` entry. See identity_policy.py for what counts as
                          demonstrated and for the audit numbers that forced the change.
    """
    if policy not in IDENTITY_POLICIES:
        IG._fail("unknown identity policy %r (expected one of %s)" % (policy, IDENTITY_POLICIES))
    # confirmed, adjudicated identity verdicts (the 13 contradictions + ambiguity)
    contradicted, ambiguous = set(), set()
    for uid, v in (verdicts.get("verdicts") or {}).items():
        paper = v.get("paper")
        for ep in ("before", "after"):
            e = v.get(ep) or {}
            if not isinstance(e, dict):
                continue
            if e.get("verdict") == "contradicted":
                contradicted.add((paper, str(e.get("label"))))
            elif e.get("verdict") == "source_conflict":
                ambiguous.add((paper, str(e.get("label"))))

    # case-collision ambiguity: a label we cannot resolve without guessing
    collide = {}
    for p in papers.values():
        for grp in p.get("case_colliding_label_groups") or []:
            collide.setdefault(p["doc"], set()).add(grp)

    # sweep-flagged labels, by tier
    swept = {}
    for p in papers.values():
        if p["tier"] in ("strong", "review"):
            swept[p["doc"]] = (p["tier"], set(p["flagged_labels"]))

    # NULL EDITS, SPLIT BY WHAT IS ACTUALLY DEMONSTRATED.
    # v9.3 lumped "the two structures are the same" together with "the two structures differ only
    # by a counterion" under ONE reason and removed both. The audit sampled 8 of the second kind
    # and adjudication called all 8 structurally CONSISTENT, with 7 of 8 having both endpoints
    # verified -- and all 8 are one episode, doc_16893/e4. A salt difference is a real edit at the
    # salt level. Only the first kind is a demonstrated null edit; the four confirmed cases
    # (doc_8136/e5/p0, doc_8136/e5/p3, doc_8136/e7/p0, doc_47097/e1/p1) are all of the first kind
    # and all byte-identical SMILES.
    null_identical = set(nulls["pair_uids"]["as_supplied"])
    null_salt_only = set(nulls["pair_uids"]["after_largest_fragment"]) - null_identical
    null_gen = null_identical | null_salt_only
    taut_uids = {r["pair_uid"] for r in tauts["records"]}

    # a04's A-28, both REVIEW signals and never automatic exclusions
    values_uids = set((values_scan or {}).get("pair_uids") or [])
    # The answer key is keyed `16893` (v9.2) or `doc_16893` (v9.3 run) while paper_id is always
    # `doc_16893`. Joining the two spellings raw matches NOTHING and the check vanishes in
    # silence -- exactly defect 1 of FIX 3. Normalise both sides, in one place.
    conj_labels = {(IG.norm_doc(f["doc"]), str(f["label"]))
                   for f in ((conjugate_scan or {}).get("findings") or [])}

    rules = collections.Counter()
    decisions = []
    for _, r in df.iterrows():
        uid, paper = r.get("pair_uid"), r.get("paper_id")
        pl, cl = str(r.get("parent_label")), str(r.get("product_label"))
        reasons, scope = [], None

        n_bad = sum((paper, lab) in contradicted for lab in (pl, cl))
        if n_bad == 2:
            reasons.append("both_identities_contradicted")
            scope = "exclude_from_primary_training"
        elif n_bad == 1:
            reasons.append("one_identity_contradicted")
            scope = "quarantine_pair"
        if any((paper, lab) in ambiguous for lab in (pl, cl)):
            reasons.append("identity_materially_ambiguous__source_conflict")
            scope = scope or "quarantine_pair"
        # F4 (preflight 3): this used to lowercase the pair's labels and test membership of the
        # case-colliding GROUP, so BOTH `7l` and `7L` matched and both pairs were quarantined --
        # under a reason whose own name asserts no structure was returned. But the label index
        # resolves each of them EXACTLY to its own distinct structure, and the export carries both.
        # The quarantine must fire only when the lookup actually FAILED to resolve, which is the
        # condition the reason names. Resolved-despite-collision pairs are flagged, not discarded.
        grp = collide.get(paper) or set()
        _collides = pl.lower() in grp or cl.lower() in grp
        if _collides:
            # "did the lookup resolve" is answered by the exported row itself: the export's
            # smiles_for() returns None on an ambiguous collision and refuses to guess, so an
            # empty SMILES cell IS the unresolved case.
            _unresolved = [c for c in ("parent_smiles", "product_smiles")
                           if not str(r.get(c) or "").strip()]
            if _unresolved:
                reasons.append("label_case_collision__no_structure_returned")
                scope = scope or "quarantine_pair"
            else:
                reasons.append("label_case_collision__resolved_exactly__no_action")
        tier_lab = swept.get(paper)
        if tier_lab and (pl in tier_lab[1] or cl in tier_lab[1]):
            reasons.append("sweep_flagged_identity__tier_%s" % tier_lab[0])
            if tier_lab[0] == "strong":
                scope = scope or "quarantine_pair"
            else:
                scope = scope or "review_queue"   # single-channel formula evidence only

        gen_block = uid in null_gen
        if policy == "legacy":
            if gen_block:
                reasons.append(IP.LEGACY_NULL_EDIT_REASON)
        else:
            if uid in null_identical:
                reasons.append("null_edit__structures_identical_as_supplied")
            elif uid in null_salt_only:
                reasons.append("null_edit__counterion_or_salt_difference_only")
            if str(uid) in values_uids:
                reasons.append("outcome_values_not_from_parent_label_row")
            npaper = IG.norm_doc(paper)
            if (npaper, pl) in conj_labels or (npaper, cl) in conj_labels:
                reasons.append("conjugate_formula_breaks_series_arithmetic")
        if uid in taut_uids:
            reasons.append("spurious_tautomer_edit__normalised_originals_preserved")

        if reasons:
            for x in reasons:
                rules[x] += 1
            if policy == "legacy":
                final_scope = scope or ("quarantine_from_generation_training_only" if gen_block
                                        else "normalise_only")
            else:
                final_scope = IP.review_first_scope(
                    reasons, scope, gen_block_demonstrated=(uid in null_identical))
            decisions.append({
                "pair_uid": uid, "paper": paper,
                "parent_label": pl, "product_label": cl,
                "reasons": reasons,
                "scope": final_scope,
            })
    return {
        "n_pairs_considered": int(len(df)),
        "n_pairs_with_any_record": len(decisions),
        "rule_hits": dict(rules),
        "scope_counts": dict(collections.Counter(d["scope"] for d in decisions)),
        "decisions": decisions,
        "policy": {
            "pair_level": "quarantine at the PAIR level; unaffected pairs of the same paper are kept",
            "both_incorrect": "excluded from primary training even when the local edit is preserved",
            "null_edits": "quarantined from molecular-generation training only, not from everything",
            "tautomers": "normalised for comparison; original structures never overwritten",
            "label_blacklists": "none -- an earlier label filter removed 0 of 7 known "
                                "contradictions while discarding good data",
            "mutation": "additive correction record only; ANSWER_KEY and the frozen cohort are "
                        "never modified",
            "identity_policy": policy,
            "identity_policy_version": IP.POLICY_VERSION,
            "review_first": (
                "Automatic exclusion is reserved for faults the record itself demonstrates "
                "(%s). Every other identity flag becomes a review_queue entry: the blinded "
                "200-pair audit put the automated quarantine at 16.9%% precision and 17.0%% "
                "recall POPULATION-WEIGHTED, removing ~111 sound pairs to gain 0.6 points of "
                "identity accuracy." % ", ".join(sorted(IP.DEMONSTRATED_REASONS))
            ) if policy == "review_first" else "v9.3 behaviour, reproduced bit for bit",
        },
    }


# --------------------------------------------------------------------------------------------
# recall against the 13 adjudicated contradictions
# --------------------------------------------------------------------------------------------

def score_recall(papers: Dict[str, dict], verdicts: dict) -> dict:
    known = []
    for uid, v in (verdicts.get("verdicts") or {}).items():
        for ep in ("before", "after"):
            e = v.get(ep) or {}
            if isinstance(e, dict) and e.get("verdict") == "contradicted":
                known.append({"pair_uid": uid, "endpoint": ep, "paper": v.get("paper"),
                              "label": str(e.get("label"))})
    rows = []
    for k in known:
        p = papers.get(k["paper"])
        lab_hit = bool(p) and k["label"] in set(p["flagged_labels"])
        rows.append({**k,
                     "paper_flagged": bool(p) and p["tier"] in ("strong", "review"),
                     "paper_tier": p["tier"] if p else "paper_not_swept",
                     "label_flagged": lab_hit})
    return {
        "n_known_contradicted_endpoints": len(rows),
        "n_papers_holding_them": len({r["paper"] for r in rows}),
        "endpoint_level_recall": {
            "label_directly_flagged": sum(r["label_flagged"] for r in rows),
            "paper_flagged": sum(r["paper_flagged"] for r in rows),
        },
        "paper_level_recall": {
            "papers_flagged": len({r["paper"] for r in rows if r["paper_flagged"]}),
            "papers_total": len({r["paper"] for r in rows}),
        },
        "detail": rows,
    }


# --------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="data/v9_3_packets_repaired/tasks")
    ap.add_argument("--key", default="data/v9_repr100/ANSWER_KEY_DO_NOT_SHIP.json")
    ap.add_argument("--pairs", default=os.path.expanduser("~/Downloads/res_pair/v9_2_all_pairs.csv"))
    ap.add_argument("--verdicts", default="data/v9_final_validation/identity_verdicts.json")
    ap.add_argument("--out", default="data/v9_3_applicability/correction_layer_report.json")
    ap.add_argument("--max-labels", type=int, default=400)
    # FIX 3. The three defects this guards, all measured on 2026-12-19:
    #   * --key defaulted to the v9.2 answer key while --tasks pointed at the v9.3 run packets.
    #     The paper loop was `if not os.path.exists(tp): continue`, so 50 of the 100 cohort
    #     papers were skipped in silence and the layer printed "papers swept: 50".
    #   * The v9.3 run key spells its documents `doc_36854` and the v9.2 key `36854`, while the
    #     loop built "doc_%s.json" % doc_num -- so passing the CORRECT key for the v9.3 cohort
    #     produced `doc_doc_36854.json`, which exists for no paper, and swept 0/100, exit 0.
    #   * An empty output was written and reported as a result.
    # Coverage is now ASSERTED against the cohort, ids are normalised in ONE place, and an
    # unreachable cohort paper is an ERROR.
    ap.add_argument("--cohort", default=None,
                    help="FIX 3: glob of the extraction submissions this layer is being run "
                         "FOR. Every paper it reaches must be swept, or the run fails. Without "
                         "it the sweep is bounded only by the key, which is how the half-corpus "
                         "run happened; a warning says so.")
    ap.add_argument("--expect-papers", type=int, default=None,
                    help="FIX 3: assert exactly this many papers are swept.")
    ap.add_argument("--max-papers-unreachable", type=int, default=0,
                    help="FIX 3: declared budget for cohort papers with no packet. Default 0.")
    # v9.3.1 workstream F. `legacy` reproduces the v9.3 reports bit for bit, so the intended diff
    # can be SHOWN rather than asserted; `review_first` is the policy the audit forced.
    ap.add_argument("--identity-policy", choices=IDENTITY_POLICIES, default="review_first",
                    help="review_first (default): automatic exclusion only for demonstrated "
                         "faults, every other identity flag goes to a review queue. legacy: the "
                         "v9.3 behaviour, for regression comparison.")
    a = ap.parse_args()

    prov = packet_provenance(a.tasks)
    print("=== v9.3 molecular identity correction layer ===")
    print("packet corpus      : %s" % prov["tasks_dir_abs"])
    print("  content sha256   : %s" % prov["content_sha256"])
    print("  packets          : %d (%d carry a repair block -> corpus=%s)"
          % (prov["n_packets"], prov["n_packets_carrying_a_repair_block"], prov["corpus"]))
    if prov["n_packets"] == 0:
        print("  NOTHING TO SWEEP: no packets at that path")

    # FIX 3: no input file may be missing, and none may be empty.
    for pth, what in ((a.key, "answer key"), (a.verdicts, "identity verdicts"),
                      (a.pairs, "exported pairs CSV")):
        IG.require_file(pth, what)
    key = json.load(open(a.key))
    verdicts = json.load(open(a.verdicts))
    df = pd.read_csv(a.pairs)
    IG.require_nonempty(df, "exported pairs CSV rows")
    IG.require_columns(list(df.columns),
                       ["pair_uid", "paper_id", "parent_label", "product_label",
                        "parent_smiles", "product_smiles"],
                       "exported pairs CSV schema")

    key_docs = {IG.norm_doc(d) for d, v in key.items() if d != "meta" and isinstance(v, dict)}
    IG.require_nonempty(key_docs, "answer key documents")

    cohort_docs = None
    if a.cohort:
        cohort_docs = IG.norm_docs(os.path.basename(f) for f in glob.glob(a.cohort))
        IG.require_nonempty(cohort_docs, "cohort glob %s" % a.cohort)
        # The check the half-corpus run would have failed: the v9.2 key and the v9.3 cohort
        # intersect in exactly 50 of 100 papers.
        kc = IG.require_key_covers_cohort(key_docs, cohort_docs, "answer key vs cohort")
        print(IG.coverage_line("answer key covers cohort papers", kc))
        # A cohort paper may be absent from the pairs CSV ONLY because it recorded no pair at
        # all -- a real extraction outcome carrying a `no_change_reason`, not a dropped paper.
        # The exemption is computed from the submissions (EVIDENCE), never granted as a budget:
        # measured on the v9.3 run, doc_10342 / doc_36854 / doc_7409 record 0 pairs across 5
        # episodes, each with a stated reason, and they are the only three absent from the CSV.
        zero_pair = set()
        for f in sorted(glob.glob(a.cohort)):
            rec = json.load(open(f))
            if not sum(len(e.get("pair_changes") or []) for e in (rec.get("episodes") or [])):
                zero_pair.add(IG.norm_doc(os.path.basename(f)))
        pc = IG.require_join(cohort_docs - zero_pair, IG.norm_docs(df["paper_id"]),
                             "cohort papers WITH pairs -> exported pairs CSV")
        print("  exported CSV covers %d/%d cohort papers that record a pair "
              "(%d record none, each with a stated reason)"
              % (pc["n_hits"], pc["n_left"], len(zero_pair)))
        # and nothing in the CSV may come from a paper outside the cohort
        stray = IG.norm_docs(df["paper_id"]) - cohort_docs
        if stray:
            IG._fail("exported pairs CSV carries %d paper(s) that are not in the cohort -- the "
                     "export and the cohort are not the same corpus" % len(stray),
                     stray=sorted(stray)[:10])
    else:
        print("  WARNING: no --cohort given; sweep coverage is bounded only by the answer key. "
              "This is the configuration that swept 50 of 100 papers in silence.")

    papers: Dict[str, dict] = {}
    unreachable = []
    for doc_num, labels in key.items():
        if doc_num == "meta" or not isinstance(labels, dict):
            continue
        # FIX 3: ONE spelling, normalised once. The key is `36854` (v9.2) or `doc_36854` (v9.3)
        # and the packets are `doc_36854.json`; "doc_%s.json" % doc_num broke on the second.
        doc = IG.norm_doc(doc_num)
        tp = os.path.join(a.tasks, "doc_%s.json" % doc)
        if not os.path.exists(tp):
            # An unreachable paper is recorded, and -- when it is IN the cohort -- an ERROR.
            unreachable.append(doc)
            continue
        rec = sweep_paper(doc, json.load(open(tp)), labels, a.max_labels)
        papers[rec["doc"]] = rec

    IG.require_nonempty(papers, "papers swept")
    if cohort_docs is not None:
        cov = IG.require_coverage(cohort_docs, papers.keys(), "cohort papers swept",
                                  max_missing=a.max_papers_unreachable)
        print(IG.coverage_line("cohort papers actually swept", cov))
    if a.expect_papers is not None:
        IG.require_cardinality(len(papers), a.expect_papers, "papers swept")
    if unreachable:
        print("  %d key document(s) have no packet and were not swept: %s"
              % (len(unreachable), unreachable[:10]))

    tiers = collections.Counter(p["tier"] for p in papers.values())
    nulls = null_edit_scan(df)
    tauts = tautomer_scan(df)

    # a04's A-28, two mechanically detectable faults. Both are REVIEW signals. Skipped entirely
    # under the legacy policy so a legacy run stays byte-identical to the frozen reports.
    values_scan = conj_scan = None
    if a.identity_policy == "review_first":
        # NOT filtered by a doc set: `df` IS the cohort, and IG.norm_doc returns the BARE number
        # while paper_id is spelled `doc_17246`, so a doc filter built from it matches nothing and
        # the scan would silently examine zero pairs.
        values_scan = IP.values_before_provenance_scan(df, a.tasks)
        IG.require_nonempty(values_scan["counts"], "A-28a values_before provenance scan counts")
        if not sum(v for k, v in values_scan["counts"].items()
                   if k != "skipped__not_a_table_outcome"):
            IG._fail("A-28a examined 0 table-sourced outcomes -- the packet directory or the "
                     "outcome columns are not being read", counts=values_scan["counts"])
        conj_scan = IP.conjugate_formula_scan(key, lambda smi: formula_counts(mol_of(smi)))

    quar = build_quarantine(df, papers, verdicts, nulls, tauts,
                            policy=a.identity_policy,
                            values_scan=values_scan, conjugate_scan=conj_scan)
    recall = score_recall(papers, verdicts)

    # how many pairs the demonstrated-fault test itself confirms, measured on the raw strings
    byte_identical = sorted(
        str(r["pair_uid"]) for _, r in df.iterrows()
        if IP.demonstrated_null_edit(r.get("parent_smiles"), r.get("product_smiles"),
                                     parses=lambda smi: mol_of(smi) is not None))

    report = {
        "meta": {
            "layer_version": LAYER_VERSION,
            "generated": "2026-12-19",
            "inputs": {"tasks": a.tasks, "key": a.key, "pairs": a.pairs, "verdicts": a.verdicts},
            "packet_provenance": prov,
            "n_papers_swept": len(papers),
            "cohort_glob": a.cohort,
            "n_cohort_papers": (None if cohort_docs is None else len(cohort_docs)),
            "n_answer_key_documents": len(key_docs),
            "key_documents_without_a_packet": unreachable,
            "coverage_assertions": (
                "FIX 3: with --cohort, the answer key must cover every cohort paper and every "
                "cohort paper must be swept; both are asserted, not reported. Without --cohort "
                "the sweep is bounded only by the key, which is the configuration that swept 50 "
                "of 100 papers in silence, and a warning says so."
            ),
            "mutates_nothing": True,
            "evidence_note": (
                "Which packet directory a report was built from is recorded here with a content "
                "hash because it was once wrong and silent: --tasks defaulted to the frozen v9.2 "
                "packets while packet repair wrote to data/v9_3_packets_repaired/tasks, so every "
                "earlier report swept the unrepaired evidence. The default is now the repaired "
                "corpus; compare content_sha256 before comparing two reports."
            ),
        },
        "paper_sweep": {
            "tier_counts": dict(tiers),
            "signal_paper_counts": {
                "formula_mismatch": sum(bool(p["formula_mismatches"]) for p in papers.values()),
                "mw_mismatch": sum(bool(p["mw_mismatches"]) for p in papers.values()),
                "stereo": sum(bool(p["stereo_findings"]) for p in papers.values()),
                "shared_shape": sum(bool(p["shared_shapes"]) for p in papers.values()),
                "duplicate_structure": sum(bool(p["duplicate_structures"]) for p in papers.values()),
                "multi_structure_label": sum(bool(p["multi_structure_labels"]) for p in papers.values()),
                "case_colliding_labels": sum(bool(p["case_colliding_label_groups"]) for p in papers.values()),
                "table_formula_mismatch": sum(bool(p["table_formula_mismatches"]) for p in papers.values()),
            },
            "evidence_consumed": {
                "n_tables_in_packets": sum(p["n_tables_in_packet"] for p in papers.values()),
                "n_table_rows_in_packets": sum(p["n_table_rows_in_packet"] for p in papers.values()),
                "papers_with_a_table_the_mw_sweep_could_read":
                    sum(bool(p["mw_mismatches"]) for p in papers.values()),
                "labels_confirmed_by_their_own_table_formula":
                    sum(len(p["table_formula_labels_confirmed"]) for p in papers.values()),
                "table_formula_mismatches":
                    sum(len(p["table_formula_mismatches"]) for p in papers.values()),
                "prose_formula_mismatches_cleared_by_a_table_row":
                    sum(len(p["prose_formula_mismatches_cleared_by_own_table_row"]) for p in papers.values()),
                "mined_labels_below_chembl_floor":
                    sum(len(p["mined_labels_below_chembl_floor"]) for p in papers.values()),
                "papers_with_mined_labels_below_floor":
                    sum(bool(p["mined_labels_below_chembl_floor"]) for p in papers.values()),
                "formulas_withheld_from_a_key_label_by_an_unregistered_compound":
                    sum(p["formula_attribution_blocking"].get(
                        "formulas_withheld_from_a_key_label_by_a_blocker", 0) for p in papers.values()),
                "reading": (
                    "A mined-but-unregistered compound cannot be identity-checked at all -- there "
                    "is no structure to check against -- so it is consumed as an ATTRIBUTION "
                    "BLOCKER and reported as unverifiable, never quarantined -- measured with the "
                    "blockers disabled, tiers and flag sets are IDENTICAL, so the mechanism is a "
                    "safeguard with no current effect, not an improvement. The table formula "
                    "column is read by the same FORMULA channel as the prose and is wired to "
                    "confirm a label or raise a review; it never auto-quarantines."
                ),
            },
            "papers": papers,
        },
        "identity_policy": {
            "policy": a.identity_policy,
            "policy_version": IP.POLICY_VERSION,
            "demonstrated_reasons": sorted(IP.DEMONSTRATED_REASONS),
            "presumptive_reasons_routed_to_review": sorted(IP.PRESUMPTIVE_REASONS),
            "null_edits_demonstrated_as_supplied": len(nulls["pair_uids"]["as_supplied"]),
            "null_edits_counterion_or_salt_only": len(
                set(nulls["pair_uids"]["after_largest_fragment"])
                - set(nulls["pair_uids"]["as_supplied"])),
            "pairs_with_byte_identical_parent_and_product": len(byte_identical),
            "byte_identical_pair_uids": byte_identical[:50],
        },
        "new_check_reach": {
            "a28a_pairs_flagged": sum(1 for d in quar["decisions"]
                                      if "outcome_values_not_from_parent_label_row" in d["reasons"]),
            "a28b_pairs_flagged": sum(1 for d in quar["decisions"]
                                      if "conjugate_formula_breaks_series_arithmetic" in d["reasons"]),
            "note": ("A check whose findings reach 0 pairs has silently failed to join -- the "
                     "answer key, the packets and the pairs CSV spell document ids three "
                     "different ways."),
        },
        "values_before_provenance": (
            {k: v for k, v in values_scan.items() if k != "findings"} if values_scan else None),
        "values_before_provenance_findings": (values_scan or {}).get("findings"),
        "conjugate_formula_arithmetic": conj_scan,
        "recall_vs_adjudicated_contradictions": recall,
        "precision_hand_check": PRECISION_HAND_CHECK,
        "precision_summary": PRECISION_SUMMARY,
        "null_edits": nulls,
        "spurious_tautomer_edits": {k: v for k, v in tauts.items() if k != "records"},
        "spurious_tautomer_records": tauts["records"][:50],
        "quarantine": quar,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1, default=str)

    print("papers swept: %d of %s" % (
        len(papers),
        ("%d cohort papers" % len(cohort_docs)) if cohort_docs is not None
        else ("%d answer-key documents (NO COHORT ASSERTED)" % len(key_docs))))
    print("paper tiers: %s" % dict(tiers))
    print("\n-- recall against the %d adjudicated contradictions --"
          % recall["n_known_contradicted_endpoints"])
    print("   label directly flagged : %d/%d"
          % (recall["endpoint_level_recall"]["label_directly_flagged"],
             recall["n_known_contradicted_endpoints"]))
    print("   paper flagged          : %d/%d endpoints, %d/%d papers"
          % (recall["endpoint_level_recall"]["paper_flagged"],
             recall["n_known_contradicted_endpoints"],
             recall["paper_level_recall"]["papers_flagged"],
             recall["paper_level_recall"]["papers_total"]))
    for r in recall["detail"]:
        print("     %-22s %-6s %-14s tier=%-8s label_flagged=%s"
              % (r["pair_uid"], r["endpoint"], r["label"][:14], r["paper_tier"], r["label_flagged"]))
    ev = report["paper_sweep"]["evidence_consumed"]
    print("\n-- evidence consumed from %s --" % prov["corpus"])
    for k in ("n_tables_in_packets", "n_table_rows_in_packets",
              "labels_confirmed_by_their_own_table_formula", "table_formula_mismatches",
              "prose_formula_mismatches_cleared_by_a_table_row",
              "mined_labels_below_chembl_floor", "papers_with_mined_labels_below_floor",
              "formulas_withheld_from_a_key_label_by_an_unregistered_compound"):
        print("   %-60s %5d" % (k, ev[k]))

    print("\n-- null edits (normalisation NAMED, three separate questions) --")
    for k, v in nulls["counts"].items():
        print("   %-38s %4d   [%s]" % (k, v, nulls["normalisation_declared"][k]))
    if values_scan is not None:
        print("\n-- A-28a: values_before must come from the parent label's own table row --")
        for k, v in sorted(values_scan["counts"].items()):
            print("   %-56s %5d" % (k, v))
        print("   findings: %d in %s" % (values_scan["n_findings"],
                                         values_scan["papers_with_a_finding"]))
    if conj_scan is not None:
        print("\n-- A-28b: conjugate formula arithmetic --")
        print("   conjugate pairs examined: %d | findings: %d in %s"
              % (conj_scan["n_conjugate_pairs_examined"], conj_scan["n_findings"],
                 conj_scan["papers_with_a_finding"]))
        for f in conj_scan["findings"]:
            print("     %s %-8s diff=%s cohort=%s"
                  % (f["doc"], f["label"], f["arithmetic_difference"], f["cohort"]))
    print("\n-- quarantine (identity policy: %s) --" % a.identity_policy)
    for k, v in sorted(quar["rule_hits"].items(), key=lambda x: -x[1]):
        print("   %-56s %4d" % (k, v))
    print("   scopes: %s" % quar["scope_counts"])
    print("\nwritten: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
