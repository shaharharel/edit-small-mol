#!/usr/bin/env python
"""Independent validator for intents_v4 extractions (ONE-list + flags schema).

Checks, per paper file:
  1. JSON parses; top level is {"paper": {...}, "records": [...]}.
  2. Every record carries the full key set, with the right types.
  3. Every `quote` appears VERBATIM in the source paper's body_text or caption_text
     (whitespace-normalised, because the PDF text layer carries hard line breaks).
  4. `evidence_location` is consistent with which channel the quote was found in.
  5. Every non-null SMARTS compiles in RDKit.
  6. matchable == False implies both SMARTS are null (brief's hard rule).
  7. is_design_intent == False implies NOT reason_stated and NOT matchable
     (a pure preference has neither, by definition).
  8. Duplicate quotes within a paper (same sentence recorded twice).
  9. Reports the five consumer filter counts from the brief.

Usage:
  python scripts/extraction/validate_intents_v4.py \
      --src data/lit_extract/round4 --out data/lit_extract/intents_v4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
except ImportError:  # pragma: no cover
    HAVE_RDKIT = False

RECORD_KEYS = {
    "intent_id": str,
    "quote": str,
    "is_design_intent": bool,
    "intent_type": str,
    "purpose": str,
    "reason_stated": bool,
    "matchable": bool,
    "transformation": dict,
    "compounds_named": list,
    "scope": str,
    "pocket_related": bool,
    "residues_verbatim": list,
    "evidence_location": str,
    "confidence": str,
}
TRANSFORM_KEYS = {"from", "to", "position", "smarts_from", "smarts_to"}
VALID_SCOPE = {"single_pair", "series", "programme"}
VALID_LOC = {"body", "caption", "table"}
VALID_CONF = {"high", "medium", "low"}
VALID_TYPE = {"prospective", "retrospective"}


def norm(s: str) -> str:
    """Collapse all whitespace so PDF line breaks don't defeat a substring test."""
    return re.sub(r"\s+", " ", s).strip()


def locate_spliced(qn: str, src_n: str, max_gap: int = 400) -> bool:
    """True if the quote is the source sentence minus ONE contiguous interpolation.

    The PDF text layer splices running heads and page feet into the middle of a
    sentence ("Among the different | 40 | RSC Med. Chem., 2024 ... | substituents at
    the C-3 position"). An extractor that removes the interpolation has NOT
    paraphrased, but the result is no longer a substring of the source.

    This tries every word boundary as the splice point: the prefix must occur in
    the source, the suffix must occur after it, and the gap between them must be at
    most `max_gap` chars (about one running head plus a page number). Both halves
    must be long enough that a match cannot be coincidental.
    """
    words = qn.split()
    if len(words) < 8:
        return False
    for k in range(2, len(words) - 3):
        pre, suf = " ".join(words[:k]), " ".join(words[k:])
        if len(pre) < 12 or len(suf) < 30:
            continue
        i = src_n.find(pre)
        while i != -1:
            j = src_n.find(suf, i + len(pre))
            if j != -1 and (j - (i + len(pre))) <= max_gap:
                return True
            i = src_n.find(pre, i + 1)
    return False


def validate_paper(out_path: Path, src_path: Path) -> dict:
    problems: list[str] = []
    rep: dict = {"file": out_path.name, "problems": problems}

    try:
        data = json.loads(out_path.read_text())
    except Exception as exc:
        problems.append(f"FATAL: JSON does not parse: {exc}")
        return rep

    src = json.loads(src_path.read_text())
    body_n = norm(src.get("body_text", ""))
    cap_n = norm(src.get("caption_text", ""))

    if not isinstance(data, dict) or "records" not in data or "paper" not in data:
        problems.append("FATAL: top level must be {'paper': {...}, 'records': [...]}")
        return rep

    records = data["records"]
    rep["n_records"] = len(records)
    if not isinstance(records, list):
        problems.append("FATAL: 'records' is not a list")
        return rep

    smarts_seen: set[str] = set()
    smarts_bad: list[str] = []
    quotes_seen: dict = {}
    n_sib: dict[str, int] = {}
    n_quote_fail = 0
    n_quote_spliced = 0
    spliced_ids: list[str] = []
    n_loc_mismatch = 0

    for rec in records:
        rid = rec.get("intent_id", "<no id>")

        for key, typ in RECORD_KEYS.items():
            if key not in rec:
                problems.append(f"{rid}: missing key '{key}'")
            elif not isinstance(rec[key], typ):
                problems.append(
                    f"{rid}: key '{key}' is {type(rec[key]).__name__}, expected {typ.__name__}"
                )

        tr = rec.get("transformation")
        if isinstance(tr, dict):
            missing = TRANSFORM_KEYS - set(tr)
            if missing:
                problems.append(f"{rid}: transformation missing {sorted(missing)}")

        if rec.get("scope") not in VALID_SCOPE:
            problems.append(f"{rid}: bad scope {rec.get('scope')!r}")
        if rec.get("evidence_location") not in VALID_LOC:
            problems.append(f"{rid}: bad evidence_location {rec.get('evidence_location')!r}")
        if rec.get("confidence") not in VALID_CONF:
            problems.append(f"{rid}: bad confidence {rec.get('confidence')!r}")
        if rec.get("intent_type") not in VALID_TYPE:
            problems.append(f"{rid}: bad intent_type {rec.get('intent_type')!r}")

        # --- quote fidelity: the single check that stops paraphrase shipping ---
        q = rec.get("quote") or ""
        if not q.strip():
            problems.append(f"{rid}: empty quote")
        else:
            qn = norm(q)
            in_body = qn in body_n
            in_cap = qn in cap_n
            if not (in_body or in_cap):
                sp_body = locate_spliced(qn, body_n)
                sp_cap = locate_spliced(qn, cap_n)
                if sp_body or sp_cap:
                    n_quote_spliced += 1
                    spliced_ids.append(rid)
                    in_body, in_cap = sp_body, sp_cap
                else:
                    n_quote_fail += 1
                    problems.append(
                        f"{rid}: QUOTE NOT VERBATIM in body or captions: {qn[:110]!r}"
                    )
            if in_body or in_cap:
                loc = rec.get("evidence_location")
                if loc == "body" and not in_body and in_cap:
                    n_loc_mismatch += 1
                    problems.append(f"{rid}: evidence_location 'body' but quote is only in captions")
                elif loc == "caption" and not in_cap and in_body:
                    n_loc_mismatch += 1
                    problems.append(f"{rid}: evidence_location 'caption' but quote is only in body")
            # A sentence stating several edits SHOULD yield several records (brief,
            # Pass 1 sibling exhaustion). Only flag it when the transformation is
            # identical too -- that is a real duplicate, not a sibling.
            tr_key = (
                str((tr or {}).get("from")),
                str((tr or {}).get("to")),
                str((tr or {}).get("position")),
            )
            key = (qn, tr_key)
            if key in quotes_seen:
                problems.append(
                    f"{rid}: TRUE DUPLICATE (same quote and same transformation) "
                    f"as {quotes_seen[key]}"
                )
            else:
                quotes_seen[key] = rid
            n_sib[qn] = n_sib.get(qn, 0) + 1

        # --- flag coherence ---
        matchable = rec.get("matchable")
        sf = (tr or {}).get("smarts_from")
        st = (tr or {}).get("smarts_to")
        if matchable is False and (sf or st):
            problems.append(f"{rid}: matchable=false but a SMARTS is non-null")
        if rec.get("is_design_intent") is False:
            if rec.get("reason_stated") or rec.get("matchable"):
                problems.append(
                    f"{rid}: is_design_intent=false but reason_stated/matchable is true "
                    "(a pure preference has neither)"
                )

        # --- SMARTS compile ---
        for label, pat in (("smarts_from", sf), ("smarts_to", st)):
            if pat:
                smarts_seen.add(pat)
                if HAVE_RDKIT and Chem.MolFromSmarts(pat) is None:
                    smarts_bad.append(pat)
                    problems.append(f"{rid}: {label} does not compile: {pat!r}")

    def count(pred) -> int:
        return sum(1 for r in records if pred(r))

    rep["filters"] = {
        "rationale_training (is_design_intent AND reason_stated)": count(
            lambda r: r.get("is_design_intent") and r.get("reason_stated")
        ),
        "pair_retrieval (is_design_intent AND matchable)": count(
            lambda r: r.get("is_design_intent") and r.get("matchable")
        ),
        "edit_effect_pairs (matchable)": count(lambda r: r.get("matchable")),
        "strict (reason_stated AND matchable)": count(
            lambda r: r.get("reason_stated") and r.get("matchable")
        ),
        "sar_trends (NOT is_design_intent)": count(lambda r: not r.get("is_design_intent")),
    }
    rep["evidence_location_counts"] = {
        loc: count(lambda r, L=loc: r.get("evidence_location") == L) for loc in sorted(VALID_LOC)
    }
    rep["scope_counts"] = {
        s: count(lambda r, S=s: r.get("scope") == S) for s in sorted(VALID_SCOPE)
    }
    rep["intent_type_counts"] = {
        t: count(lambda r, T=t: r.get("intent_type") == T) for t in sorted(VALID_TYPE)
    }
    rep["n_unique_smarts"] = len(smarts_seen)
    rep["n_smarts_uncompilable"] = len(smarts_bad)
    rep["n_sibling_records_sharing_a_sentence"] = sum(
        v for v in n_sib.values() if v > 1
    )
    rep["n_quote_not_verbatim"] = n_quote_fail
    rep["n_quote_header_splice_removed"] = n_quote_spliced
    rep["spliced_ids"] = spliced_ids
    rep["n_evidence_location_mismatch"] = n_loc_mismatch
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/lit_extract/round4")
    ap.add_argument("--out", default="data/lit_extract/intents_v4")
    ap.add_argument("--max-problems", type=int, default=25)
    ap.add_argument("--only", default="", help="comma-separated doc stems to validate")
    args = ap.parse_args()

    src_dir, out_dir = Path(args.src), Path(args.out)
    files = sorted(out_dir.glob("doc_*.json"))
    if args.only:
        want = {w.strip() for w in args.only.split(",") if w.strip()}
        files = [f for f in files if f.stem in want]
        missing = want - {f.stem for f in files}
        for m in sorted(missing):
            print(f"{m}: OUTPUT NOT WRITTEN YET")
    if not files:
        print(f"no extraction files in {out_dir}")
        return 1
    if not HAVE_RDKIT:
        print("WARNING: rdkit unavailable — SMARTS compilation NOT checked\n")

    totals = {"records": 0, "quote_fail": 0, "smarts_bad": 0, "problems": 0}
    agg_filters: dict[str, int] = {}

    for f in files:
        src = src_dir / f.name
        if not src.exists():
            print(f"{f.name}: SOURCE MISSING at {src}")
            continue
        rep = validate_paper(f, src)
        print(f"=== {rep['file']} ===")
        print(f"  records: {rep.get('n_records', 0)}")
        for k, v in rep.get("filters", {}).items():
            print(f"    {k}: {v}")
            agg_filters[k] = agg_filters.get(k, 0) + v
        print(f"  evidence_location: {rep.get('evidence_location_counts')}")
        print(f"  scope: {rep.get('scope_counts')}")
        print(
            "  sibling records sharing one sentence: "
            f"{rep.get('n_sibling_records_sharing_a_sentence', 0)}"
        )
        print(f"  intent_type: {rep.get('intent_type_counts')}")
        print(
            f"  unique SMARTS: {rep.get('n_unique_smarts', 0)}"
            f" (uncompilable: {rep.get('n_smarts_uncompilable', 0)})"
        )
        print(f"  quotes not verbatim: {rep.get('n_quote_not_verbatim', 0)}"
              f"  (header-splice removed, sentence located: "
              f"{rep.get('n_quote_header_splice_removed', 0)} {rep.get('spliced_ids', [])})")
        probs = rep["problems"]
        print(f"  problems: {len(probs)}")
        for p in probs[: args.max_problems]:
            print(f"    - {p}")
        if len(probs) > args.max_problems:
            print(f"    ... {len(probs) - args.max_problems} more")
        print()

        totals["records"] += rep.get("n_records", 0)
        totals["quote_fail"] += rep.get("n_quote_not_verbatim", 0)
        totals["spliced"] = totals.get("spliced", 0) + rep.get("n_quote_header_splice_removed", 0)
        totals["smarts_bad"] += rep.get("n_smarts_uncompilable", 0)
        totals["problems"] += len(probs)

    print("=== TOTALS ===")
    print(f"  papers: {len(files)}   records: {totals['records']}")
    for k, v in agg_filters.items():
        print(f"  {k}: {v}")
    print(f"  quotes not verbatim: {totals['quote_fail']}")
    print(f"  quotes needing header-splice removal: {totals.get('spliced', 0)}")
    print(f"  uncompilable SMARTS: {totals['smarts_bad']}")
    print(f"  total problems: {totals['problems']}")
    return 0 if totals["problems"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
