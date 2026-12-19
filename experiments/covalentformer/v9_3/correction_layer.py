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

RDLogger.DisableLog("rdApp.*")

LAYER_VERSION = "v9.3-correction-layer-1"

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


def implausible(counts: collections.Counter) -> bool:
    """A parsed count of 502 nitrogens is a misread, not a molecule."""
    return any(v > 200 for v in counts.values()) or counts.get("C", 0) == 0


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
        # "(38)" and "38." heading forms are the strong ones; a bare mention is weaker but kept
        # ONLY the parenthesised heading form. In an experimental section a compound's own
        # characterisation follows "...-4-(dimethylamino)-2-butenamide (38)."; a bare "38." or a
        # table reference sits next to formulas belonging to intermediates, and attributing those
        # produced most of this layer's early false positives.
        for m in re.finditer(r"\(\s*%s\s*\)" % lab, text):
            offs.append(m.start())
    return sorted(set(offs))


def classify_formula_delta(stated: collections.Counter, mapped: collections.Counter) -> Tuple[str, dict]:
    """-> (verdict, delta). verdict in {match, adduct, salt_or_solvate, mismatch}."""
    if stated == mapped:
        return "match", {}
    # protonated / cationised molecular ion
    for name, add in (("H", parse_formula("H")), ("Na", parse_formula("Na")),
                      ("K", parse_formula("K")), ("NH4", parse_formula("NH4"))):
        if stated == mapped + add:
            return "adduct", {"adduct": name}
    if stated == mapped - parse_formula("H"):
        return "adduct", {"adduct": "-H"}
    # salt / solvate: stated strictly contains mapped, remainder is k * a known addendum
    rem = collections.Counter({k: stated.get(k, 0) - mapped.get(k, 0)
                               for k in set(stated) | set(mapped)})
    if all(v >= 0 for v in rem.values()) and any(v > 0 for v in rem.values()):
        rem = +rem
        for name, add in ADDENDA.items():
            for k in range(1, 5):
                if rem == collections.Counter({e: c * k for e, c in add.items()}):
                    return "salt_or_solvate", {"addendum": name, "n": k}
    delta = {k: stated.get(k, 0) - mapped.get(k, 0) for k in set(stated) | set(mapped)
             if stated.get(k, 0) != mapped.get(k, 0)}
    return "mismatch", delta


def sweep_formula(text: str, mapped_by_label: Dict[str, collections.Counter],
                  window: int = 1600) -> List[dict]:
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
      * A 900-character window, i.e. roughly one experimental paragraph."""
    mentions: List[Tuple[int, str]] = []
    for lab in mapped_by_label:
        for off in label_mention_offsets(text, lab):
            mentions.append((off, lab))
    mentions.sort()
    if not mentions:
        return []
    offs = [m[0] for m in mentions]

    import bisect
    findings = []
    for m in FORMULA_CUE.finditer(text):
        pos = m.start()
        i = bisect.bisect_right(offs, pos) - 1
        if i < 0:
            continue
        off, lab = mentions[i]
        if pos - off > window:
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
    findings = []
    for tb in tables or []:
        rows = tb.get("rows") or []
        if not rows:
            continue
        head = " ".join(str(c) for c in rows[0] if c)
        if not MW_HEADER.search(head):
            continue
        for row in rows[1:]:
            cell = " ".join(str(c) for c in row if c).strip()
            if not cell:
                continue
            first = cell.split()[0].strip(",;")
            if first not in mapped_mw:
                continue
            nums = [float(n) for n in NUMBER.findall(cell)]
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
                "tabulated_candidates": plausible,
                "mapped_mw": round(mw, 2),
                "closest_delta_da": round(best - mw, 2),
                "verdict": "mismatch",
                "quote": re.sub(r"\s+", " ", cell)[:160],
            })
    return findings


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
# paper sweep
# --------------------------------------------------------------------------------------------

def sweep_paper(doc_num: str, task: dict, labels: Dict[str, list], max_labels: int) -> dict:
    """One paper -> its fault candidates. doc_num is the BARE number ("6690"), which is how
    ANSWER_KEY_DO_NOT_SHIP.json is keyed; an earlier script looked up "doc_6690" and silently
    blanked every structure."""
    text = task.get("paper_text") or ""
    idx = LabelIndex(labels)

    mols, mapped_formula, mapped_mw, canon_by_label = {}, {}, {}, {}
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
        canon_by_label[lab] = canon(p)

    # (c) two distinct labels, one structure
    by_struct = collections.defaultdict(list)
    for lab, c in canon_by_label.items():
        by_struct[c].append(lab)
    dup = [{"labels": sorted(v), "canonical_smiles": k, "verdict": "distinct_labels_same_structure"}
           for k, v in by_struct.items() if len(v) > 1]

    fo = sweep_formula(text, mapped_formula) if text else []
    mw = sweep_mw(task.get("tables"), mapped_mw)
    st = sweep_stereo(text, mols) if text else []

    fo_bad = [f for f in fo if f["verdict"] == "mismatch"]
    # (b) shared disagreement shape: >=2 labels off by the same element delta
    shapes = collections.defaultdict(set)
    for f in fo_bad:
        shapes[json.dumps(f["delta"], sort_keys=True)].add(f["label"])
    shared = [{"delta": json.loads(k), "labels": sorted(v), "verdict": "shared_disagreement_shape"}
              for k, v in shapes.items() if len(v) > 1]

    flagged = set()
    for f in fo_bad + mw + st + multi:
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
    n_signals = sum(bool(x) for x in (fo_bad, mw, st, multi, dup))
    if shared or multi or dup or st or len(mw) >= 2:
        tier = "strong"
    elif n_signals >= 2:
        tier = "strong"
    elif fo_bad or mw:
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
        "formula_attributions": len(fo),
        "formula_verdicts": dict(collections.Counter(f["verdict"] for f in fo)),
        "formula_mismatches": fo_bad[:20],
        "mw_mismatches": mw[:20],
        "stereo_findings": st[:20],
        "shared_shapes": shared,
        "duplicate_structures": dup[:20],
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
                     nulls: dict, tauts: dict) -> dict:
    """Pair-level. Preserves unaffected pairs from the same paper. No label blacklists."""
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

    null_gen = set(nulls["pair_uids"]["as_supplied"]) | set(nulls["pair_uids"]["after_largest_fragment"])
    taut_uids = {r["pair_uid"] for r in tauts["records"]}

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
        grp = collide.get(paper) or set()
        if pl.lower() in grp or cl.lower() in grp:
            reasons.append("label_case_collision__no_structure_returned")
            scope = scope or "quarantine_pair"
        tier_lab = swept.get(paper)
        if tier_lab and (pl in tier_lab[1] or cl in tier_lab[1]):
            reasons.append("sweep_flagged_identity__tier_%s" % tier_lab[0])
            if tier_lab[0] == "strong":
                scope = scope or "quarantine_pair"
            else:
                scope = scope or "review_queue"   # single-channel formula evidence only

        gen_block = uid in null_gen
        if gen_block:
            reasons.append("null_edit__salt_normalisation_declared")
        if uid in taut_uids:
            reasons.append("spurious_tautomer_edit__normalised_originals_preserved")

        if reasons:
            for x in reasons:
                rules[x] += 1
            decisions.append({
                "pair_uid": uid, "paper": paper,
                "parent_label": pl, "product_label": cl,
                "reasons": reasons,
                "scope": scope or ("quarantine_from_generation_training_only" if gen_block
                                   else "normalise_only"),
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
    ap.add_argument("--tasks", default="data/v9_repr100/tasks")
    ap.add_argument("--key", default="data/v9_repr100/ANSWER_KEY_DO_NOT_SHIP.json")
    ap.add_argument("--pairs", default=os.path.expanduser("~/Downloads/res_pair/v9_2_all_pairs.csv"))
    ap.add_argument("--verdicts", default="data/v9_final_validation/identity_verdicts.json")
    ap.add_argument("--out", default="data/v9_3_applicability/correction_layer_report.json")
    ap.add_argument("--max-labels", type=int, default=400)
    a = ap.parse_args()

    key = json.load(open(a.key))
    verdicts = json.load(open(a.verdicts))
    df = pd.read_csv(a.pairs)

    papers: Dict[str, dict] = {}
    for doc_num, labels in key.items():
        if doc_num == "meta" or not isinstance(labels, dict):
            continue
        tp = os.path.join(a.tasks, "doc_%s.json" % doc_num)   # BARE number in the key, doc_ in tasks
        if not os.path.exists(tp):
            continue
        rec = sweep_paper(doc_num, json.load(open(tp)), labels, a.max_labels)
        papers[rec["doc"]] = rec

    tiers = collections.Counter(p["tier"] for p in papers.values())
    nulls = null_edit_scan(df)
    tauts = tautomer_scan(df)
    quar = build_quarantine(df, papers, verdicts, nulls, tauts)
    recall = score_recall(papers, verdicts)

    report = {
        "meta": {
            "layer_version": LAYER_VERSION,
            "generated": "2026-12-19",
            "inputs": {"tasks": a.tasks, "key": a.key, "pairs": a.pairs, "verdicts": a.verdicts},
            "n_papers_swept": len(papers),
            "mutates_nothing": True,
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
            },
            "papers": papers,
        },
        "recall_vs_adjudicated_contradictions": recall,
        "null_edits": nulls,
        "spurious_tautomer_edits": {k: v for k, v in tauts.items() if k != "records"},
        "spurious_tautomer_records": tauts["records"][:50],
        "quarantine": quar,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1, default=str)

    print("=== v9.3 molecular identity correction layer ===")
    print("papers swept: %d" % len(papers))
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
    print("\n-- null edits (normalisation NAMED, three separate questions) --")
    for k, v in nulls["counts"].items():
        print("   %-38s %4d   [%s]" % (k, v, nulls["normalisation_declared"][k]))
    print("\n-- quarantine --")
    for k, v in sorted(quar["rule_hits"].items(), key=lambda x: -x[1]):
        print("   %-56s %4d" % (k, v))
    print("   scopes: %s" % quar["scope_counts"])
    print("\nwritten: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
