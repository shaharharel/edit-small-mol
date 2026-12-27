#!/usr/bin/env python
"""Reasoning-product consistency in five classes, deterministic where it can be.

WHAT IS AND IS NOT DETERMINISTIC. Three of the five classes are decidable from the artifact:
whether the rationale proposes a structural change (lexical), whether the product equals the
parent (canonical SMILES), and whether a rationale exists at all. **Whether the implemented edit
is THE PROPOSED edit is not decidable this way** -- it needs a chemist reading the sentence
against the transformation. So classes 2 and 3 are reported as ONE deterministic bucket,
`changed_edit_described`, and split only over a small review sample that is drawn and printed
here. Presenting a deterministic 2-vs-3 split would be inventing a measurement.

SELECTION. Representative cases are chosen by the MEDIAN of Tanimoto(product, parent) within the
class, never from a sorted tail. Picking by descending Tanimoto once selected the only 4 of 617
attempts at exactly 1.000 -- fingerprint-indistinguishable pairs -- and inverted the finding. Both
tails are degenerate here: the high tail is fingerprint-identical, the low tail is the model
emitting a fragment rather than an edit.

M1 CANNOT EXHIBIT MOST OF THESE CLASSES. It emits `<product>` only, with no reasoning block, so
its rate in any reasoning class is structurally zero -- silence, not coherence. That is printed
with its counts rather than left for a reader to infer.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import statistics
import sys

from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

#: Verbs that assert a structural change. Deliberately narrow: these are change CLAIMS, not
#: chemistry vocabulary, so "the aniline ring is important" does not match while "replace the
#: aniline ring" does.
#: TWO LEXICON VERSIONS, published side by side, because they are two INSTRUMENTS and not two
#: readings. v1 produced every emptiness figure reported before 2026-12-27; v2 adds operation verbs
#: that a hand inspection of 100 rejected targets found the corpus actually uses -- 52 of those 100
#: turned on this gap.
#:
#: REJECTED CANDIDATES, with the measurement that rejected them, because "considered and rejected"
#: is more useful than silence:
#:   select  -> `select\w*` matches "selectivity" and "selective", which are PROPERTIES (82 hits)
#:   use     -> generic; "use substituents", "using an appropriate linker" (99 strategy hits)
#:   occupy  -> a POSE statement: "occupies the S1 pocket" (46 hypothesis hits)
#:   fill    -> mostly "solvent-filled"; this COSTS the genuine "Fill the hydrophobic cavity with a
#:              larger ring system" case, which stays rejected. Stated rather than hidden.
LEXICON_V1 = (r"\b(replac\w*|substitut\w*|introduc\w*|add(?:ing|ed|s)?|remov\w*|swap\w*|convert\w*"
              r"|modif\w*|install\w*|extend\w*|cyclis\w*|cycliz\w*|fluorinat\w*|methylat\w*"
              r"|truncat\w*|shorten\w*|lengthen\w*|append\w*)\b")
LEXICON_V2 = (LEXICON_V1[:-3]
              + r"|rigidif\w*|vary|varied|varying|variation\w*|constrain\w*|restrain\w*"
              + r"|fus(?:e|es|ed|ing|ion)|exchang\w*|alkylat\w*|mask\w*|block\w*"
              + r"|drop|dropp\w+|lose|losing|cut|cutting)\b")
LEXICONS = {"v1": LEXICON_V1, "v2": LEXICON_V2}
LEXICON_VERSION = os.environ.get("REASONING_LEXICON", "v2")
if LEXICON_VERSION not in LEXICONS:
    raise SystemExit(f"REFUSED: REASONING_LEXICON={LEXICON_VERSION!r} is not one of {sorted(LEXICONS)}")
EDIT_VERB = re.compile(LEXICONS[LEXICON_VERSION], re.I)

#: A rationale that states a goal but no structural operation.
GENERIC = re.compile(r"\b(improve|increase|reduce|optimi[sz]e|enhance|better|affinity|potency|"
                     r"selectivity|stability)\b", re.I)

REASONING_BLOCK = re.compile(r"<(hypothesis|strategy)>(.*?)</\1>", re.S | re.I)
PRODUCT_BLOCK = re.compile(r"<product>\s*(.+?)\s*</product>", re.S | re.I)


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def tan(a, b):
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return None
    return DataStructs.TanimotoSimilarity(Chem.RDKFingerprint(ma), Chem.RDKFingerprint(mb))


#: WHERE THE MOLECULE LIVES IS ARM-DEPENDENT, and reading one field scores the other arm as empty.
#: Measured on the E2Dev streams: M0-HSY has product_canonical 658 non-empty and untagged_canonical
#: 0; M0-Y has product_canonical 0 of 1600 and untagged_canonical 1382. So a scorer reading
#: `product_canonical` alone returns a clean ZERO for every molecule-dependent cell on M0-Y -- the
#: absent-field-as-zero trap, armed in three scorers for an arm already on disk. The two fields are
#: never both non-empty on these streams (measured: 0 rows), so the precedence below is a tie-break
#: that does not fire rather than a choice between competing values.
PRODUCT_FIELDS = ("product_canonical", "untagged_canonical", "product_raw")


def parents_from_panel(obj):
    """query_id -> parent SMILES, for BOTH panel shapes. MODULE-LEVEL so other scripts share it.

    E2Dev's scoring panel is a DICT carrying parent_smiles. E1Dev's scoring panel has NO parent at
    all (direct/engine/pair_uids/paper_id) and keeps it in its INPUTS file, a LIST of
    {join_keys:{query_id}, inputs:{parent_smiles}}. Calling .items() on that list raises, and
    guessing one shape scores the other with no parents -- the manufactured zero this guard exists
    for, which fired on its own author once already. A second copy of this logic in another script
    is the same risk again, so there is exactly one.
    """
    if isinstance(obj, dict):
        return {q: (v.get("parent_smiles") or (v.get("inputs") or {}).get("parent_smiles"))
                for q, v in obj.items()}
    out = {}
    for e in obj:
        q = (e.get("join_keys") or {}).get("query_id") or e.get("query_id")
        pa = (e.get("inputs") or {}).get("parent_smiles") or e.get("parent_smiles")
        if q:
            out[q] = pa
    return out


def product_of(attempt):
    """-> (smiles_or_empty, which_field_supplied_it). The FIELD is returned so an artifact can
    record that one arm was scored from the tagged product and another from untagged recovery,
    rather than leaving a reader to assume both came from the same place."""
    for f in PRODUCT_FIELDS:
        v = (attempt.get(f) or "").strip()
        if v:
            return v, f
    return "", None


def reasoning_text(raw):
    return " ".join(m.group(2).strip() for m in REASONING_BLOCK.finditer(raw or ""))


def plan_reasoning(row, attempt):
    """M3 is a two-stage CHAIN: its reasoning is in ``row['plans']``, NOT in the attempt text.

    Each attempt carries ``plan_index`` into ``row['plans']``, where the hypothesis and strategy
    live (5 plans x 10 products = 50 attempts per query; 230 plans, all non-empty). Reading only
    ``raw_text`` for this arm reports 100% "no reasoning emitted" -- an ABSENT FIELD scored as a
    zero, which is this project's most-repeated defect and was the first result this script
    produced. The field is present; it is in a different place.
    """
    plans = row.get("plans")
    if not plans:
        return None
    i = attempt.get("plan_index")
    if i is None or not (0 <= int(i) < len(plans)):
        return None
    pl = plans[int(i)]
    return " ".join(x for x in (pl.get("hypothesis"), pl.get("strategy")) if x)


def classify(raw, product, parent):
    """-> (class_key, reasoning_text). Classes 2/3 are ONE bucket by design."""
    rt = reasoning_text(raw)
    has_reasoning = bool(rt.strip())
    proposes = bool(EDIT_VERB.search(rt)) if has_reasoning else False
    same = (product is not None and parent is not None and product == parent)

    if not has_reasoning:
        # The arm emitted no reasoning block at all. Not a coherence failure: an absent field.
        return ("no_reasoning_emitted", rt)
    if proposes and same:
        return ("1_unchanged_despite_proposal", rt)
    if proposes and not same:
        return ("2or3_changed_edit_described", rt)       # split only by review sample
    if not proposes and GENERIC.search(rt):
        return ("4_generic_or_unsupported_rationale", rt)
    if not proposes and not same:
        return ("5_design_without_adequate_reasoning", rt)
    return ("other", rt)


ORDER = ["1_unchanged_despite_proposal", "2or3_changed_edit_described",
         "4_generic_or_unsupported_rationale", "5_design_without_adequate_reasoning",
         "no_reasoning_emitted", "other"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--review-sample", type=int, default=8)
    ap.add_argument("--restrict-to", default=None, metavar="FROZEN_PANEL_JSON",
                    help="restrict scoring to the query_ids of a frozen panel manifest. "
                         "Absent, every query in --panel is scored, byte-identically to "
                         "before this flag existed. Present, every reported denominator is "
                         "over the restricted set and the manifest is named in the output.")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    # BOTH panel shapes. E2Dev's scoring panel is a DICT carrying parent_smiles; E1Dev's is a LIST
    # of {join_keys, inputs}. This scorer indexed the list form unconditionally and raised
    # "string indices must be integers" on an E2Dev dict -- the same two-shape trap the structural
    # check already guards, in the one scorer that never got the shared resolver.
    inputs = {q: p for q, p in parents_from_panel(panel).items() if p}
    if not inputs:
        raise SystemExit("REFUSED: the panel yielded no parent SMILES. E1Dev keeps the parent in "
                         "its INPUTS file, not its scoring panel -- pass that one.")

    restrict = None
    restrict_meta = None
    if a.restrict_to:
        man = json.load(open(a.restrict_to))
        if "query_ids" not in man:
            raise SystemExit("REFUSED: %s carries no 'query_ids'; keys present: %s"
                             % (a.restrict_to, sorted(man.keys())))
        restrict = set(man["query_ids"])
        missing = sorted(restrict - set(inputs))
        if missing:
            raise SystemExit("REFUSED: %d of %d frozen query_ids are absent from --panel, so "
                             "the restricted denominator would be silently short: %s"
                             % (len(missing), len(restrict), missing[:3]))
        restrict_meta = {"path": a.restrict_to, "panel_id": man.get("panel_id"),
                         "n_query_ids": len(restrict),
                         "query_ids_sha256": man.get("query_ids_sha256")}
        print("RESTRICTED to %s: %d query_ids (sha %s)"
              % (restrict_meta["panel_id"], len(restrict),
                 str(restrict_meta["query_ids_sha256"])[:16]))
    out_restriction = restrict_meta
    rng = random.Random(20261226)
    out = {"classes": {}, "review_sample": {}, "selection_rule":
           "representative case = MEDIAN Tanimoto(product,parent) within class, never a tail",
           "note_2or3": ("classes 2 and 3 are ONE deterministic bucket: whether the implemented "
                         "edit is the PROPOSED edit is not decidable from the artifact and is "
                         "split only over the printed review sample")}

    for spec in a.arm:
        label, _, path = spec.partition("=")
        hits = sorted(glob.glob(path))
        if not hits:
            raise SystemExit("REFUSED: no artifact at %s" % path)
        rows = []
        for h in hits:
            rows.extend(json.load(open(h))["rows"])
        buckets = {k: [] for k in ORDER}
        field_src = {}
        n_ok = 0
        n_rows_seen = len(rows)
        if restrict is not None:
            rows = [r for r in rows if r["query_id"] in restrict]
        n_rows_scored = len(rows)
        for r in rows:
            parent = canon(inputs[r["query_id"]])
            for att in r["attempts"]:
                if att.get("status") != "ok":
                    continue
                n_ok += 1
                raw_prod, prod_field = product_of(att)
                prod = canon(raw_prod)
                if prod_field:
                    field_src[prod_field] = field_src.get(prod_field, 0) + 1
                if prod is None:
                    continue
                raw = str(att.get("raw_text") or "")
                planned = plan_reasoning(r, att)
                if planned is not None:
                    # chain arm: synthesise the block so one classifier serves both schemas
                    raw = "<hypothesis>%s</hypothesis>%s" % (planned, raw)
                k, rt = classify(raw, prod, parent)
                buckets[k].append({"query_id": r["query_id"], "reasoning": rt,
                                   "product": prod, "parent": parent,
                                   "tanimoto": tan(prod, parent)})
        print("=== %s : %d parseable attempts over %d of %d rows ==="
              % (label, n_ok, n_rows_scored, n_rows_seen))
        out.setdefault("restriction", out_restriction)
        out.setdefault("product_field_provenance", {})[label] = {
            "counts": dict(field_src),
            "note": ("which trace field supplied the molecule. M0-HSY is scored from "
                     "product_canonical and M0-Y only from untagged_canonical; a scorer reading "
                     "one field returns a clean zero on the other arm."),
        }
        out.setdefault("row_accounting", {})[label] = {
            "rows_in_artifact": n_rows_seen, "rows_scored": n_rows_scored,
            "parseable_attempts": n_ok}
        out["classes"][label] = {}
        for k in ORDER:
            v = buckets[k]
            pct = 100.0 * len(v) / n_ok if n_ok else 0.0
            print("   %-38s %5d  %5.1f%%" % (k, len(v), pct))
            out["classes"][label][k] = {"n": len(v), "pct_of_parseable": pct}
        # the marginal that reverses the reading, printed next to the classes
        changed = len(buckets["2or3_changed_edit_described"])
        unchanged = len(buckets["1_unchanged_despite_proposal"])
        if changed + unchanged:
            print("   -> of attempts PROPOSING an edit, %.1f%% changed the molecule (%d of %d)"
                  % (100.0 * changed / (changed + unchanged), changed, changed + unchanged))
            out["classes"][label]["pct_of_proposals_implemented"] = \
                100.0 * changed / (changed + unchanged)
        if not buckets["1_unchanged_despite_proposal"] and not changed:
            print("   -> NOTE: this arm emits no reasoning block, so every reasoning class is")
            print("      structurally zero. That is SILENCE, not coherence.")
        print()

        # representative case per class, by MEDIAN tanimoto
        out["review_sample"][label] = {}
        for k in ("1_unchanged_despite_proposal", "2or3_changed_edit_described",
                  "4_generic_or_unsupported_rationale",
                  "5_design_without_adequate_reasoning"):
            v = [x for x in buckets[k] if x["tanimoto"] is not None]
            if not v:
                continue
            v.sort(key=lambda x: x["tanimoto"])
            med = v[len(v) // 2]
            ts = [x["tanimoto"] for x in v]
            print("   --- %s : representative (MEDIAN of %d) ---" % (k, len(v)))
            print("       Tanimoto distribution: min %.3f p25 %.3f MED %.3f p75 %.3f max %.3f"
                  % (ts[0], ts[len(ts) // 4], ts[len(ts) // 2], ts[3 * len(ts) // 4], ts[-1]))
            print("       query     %s" % med["query_id"])
            print("       reasoning %s" % med["reasoning"][:200].replace("\n", " "))
            print("       parent    %s" % (med["parent"] or "")[:78])
            print("       product   %s" % (med["product"] or "")[:78])
            print("       Tanimoto  %.3f%s" % (med["tanimoto"],
                  "   <- product IS the parent" if med["product"] == med["parent"] else ""))
            print()
            out["review_sample"][label][k] = {
                "n_in_class": len(v), "representative": med,
                "tanimoto_quartiles": {"min": ts[0], "p25": ts[len(ts) // 4],
                                       "median": ts[len(ts) // 2],
                                       "p75": ts[3 * len(ts) // 4], "max": ts[-1]},
            }
        # review sample for the 2-vs-3 split, drawn not cherry-picked
        v = buckets["2or3_changed_edit_described"]
        if v:
            samp = rng.sample(v, min(a.review_sample, len(v)))
            out["review_sample"][label]["2_vs_3_manual_split_sample"] = samp
            print("   [review] drew %d of %d from 2or3 for the manual 2-vs-3 split "
                  "(seeded, not selected)" % (len(samp), len(v)))
            print()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out["lexicon_versions"] = {
        "EDIT_VERB": LEXICON_VERSION,
        "note": ("the instrument that produced these figures. v1 and v2 are two INSTRUMENTS, not two "
                 "readings: emptiness figures differ by ~24 points between them, so a count without "
                 "its version cannot be compared with the count beside it."),
    }
    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
