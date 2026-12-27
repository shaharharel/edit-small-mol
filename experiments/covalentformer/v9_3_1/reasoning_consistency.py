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
EDIT_VERB = re.compile(
    r"\b(replac\w*|substitut\w*|introduc\w*|add(?:ing|ed|s)?|remov\w*|swap\w*|convert\w*|"
    r"modif\w*|install\w*|extend\w*|cyclis\w*|cycliz\w*|fluorinat\w*|methylat\w*|"
    r"truncat\w*|shorten\w*|lengthen\w*|append\w*)\b", re.I)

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
    inputs = {r["join_keys"]["query_id"]: r["inputs"]["parent_smiles"] for r in panel}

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
                prod = canon(att.get("product_canonical") or att.get("product_raw") or "")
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
    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
