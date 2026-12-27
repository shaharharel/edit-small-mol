#!/usr/bin/env python3
"""STRUCTURE-BASED strategy implementation: did the model DO what its rationale SAID?

This is the class 2-vs-3 split, which the prior work deliberately refused to manufacture: "whether
the implemented edit is THE PROPOSED edit needs a chemist reading the sentence against the
transformation, and a deterministic split would be inventing a measurement."

THIS SCRIPT DOES NOT OVERTURN THAT. It decides a measurable MINORITY of claims and reports
NOT_DECIDABLE for the rest. The headline is therefore the DECIDABLE FRACTION, not an
implementation rate: a rule that can read 15% of rationales has not answered the question for the
other 85%, and quoting only the rate over what it could read would be the unstated-selection
failure with the selection chosen by the instrument.

WHAT IS STRUCTURALLY DECIDABLE -- the claim names an operation that molecules can settle:
    scaffold_preserved      "hold the scaffold fixed", "modify only the side chain"
    ring_count_increase     "add a ring", "ring closure"
    ring_count_decrease     "ring opening", "remove the ring"
    nitrogen_introduced     "ring nitrogen", "introduce a nitrogen", "aza"
    halogen_introduced      "introduce fluorine", "add a chlorine"
    size_increase           "extend", "add a substituent", "grow"
    size_decrease           "truncate", "reduce the size", "shorten"
    saturate_aromatic       "saturate the ring", "reduce the aromatic ring"

WHAT IS NOT, AND WHY -- measured on the real corpus, not assumed. On the frozen 100 the reasoning
vocabulary is dominated by PROPERTY claims and by one semantic relation:
    bioisostere / bioisosteric / bioisosterism   73 mentions
    "more electron-withdrawing", "less basic", "lower ClogP", "improve selectivity"
Bioisosterism is a semantic relation between groups, not a graph operation: deciding it needs a
bioisostere table, and a table is a chemist's judgement compiled in advance rather than a
structural fact. A property claim is about what the molecule DOES, which no parent/product pair can
settle. Both render NOT_DECIDABLE.

CONTRADICTED IS NEVER THE DEFAULT. A rationale the rule cannot parse is NOT_DECIDABLE, because an
unreadable claim and a broken promise are different states and only one of them is the model's
fault. That asymmetry is the whole reason this is reportable at all.
"""
import argparse
import importlib.util
import json
import os
import re
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "reasoning_consistency", os.path.join(HERE, "reasoning_consistency.py"))
_rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rc)

#: Claims whose truth a parent/product pair can settle. Each is (regex, predicate-name).
#: The regexes were written AFTER measuring the corpus vocabulary, not before.
#: The CLAIM lexicon is versioned separately from EDIT_VERB because they feed DIFFERENT published
#: figures: EDIT_VERB -> the emptiness rates (55.7% / 58.3%), DECIDABLE_CLAIMS -> the decidability
#: rates (7.1% / 9.9%) and the structural settled/refuted verdicts. Both are published side by side
#: with the version that produced them.
CLAIM_LEXICON_VERSION = os.environ.get("CLAIM_LEXICON", "v2")
if CLAIM_LEXICON_VERSION not in ("v1", "v2"):
    raise SystemExit(f"REFUSED: CLAIM_LEXICON={CLAIM_LEXICON_VERSION!r} is not v1 or v2")

DECIDABLE_CLAIMS = [
    # The negative lookahead is load-bearing: "introduce a ring NITROGEN" is a heteroatom placed
    # INSIDE an existing ring, not a new ring, and without it that phrase matched both this claim
    # and nitrogen_introduced -- inflating the ring-count claims and their contradictions on the
    # real corpus. Caught by a unit test whose fixture used exactly that phrase.
    ("ring_count_increase",
     r"\b(add|introduc\w+|append|install|form\w*|close|cycliz\w+)\b[^.]{0,30}"
     r"\bring\b(?!\s*(nitrogen|heteroatom|oxygen|sulfur|sulphur|carbon|atom|n\b|o\b|s\b))"
     r"|\bring (closure|formation|annulation)\b|\badditional ring\b|\bfus\w+ ring\b"
     # v2: cyclisation STANDALONE. v1 required "ring" within 30 chars of the verb, so
     # "cyclizing the amino group to the carbon backbone" was missed -- a cyclisation creates a
     # ring whether or not the sentence uses the word. Conservative on purpose: "constrain the
     # linker into a ring" stays UNDECIDABLE here, because `constrain\w*.{0,30}ring` would also
     # match "constrain the ring geometry", where no ring is created.
     + (r"|\bcycli[sz]\w*\b|\bannulat\w*\b" if CLAIM_LEXICON_VERSION == "v2" else "")),
    ("ring_count_decrease",
     r"\bring[- ]open\w*\b|\bopen\w*\b[^.]{0,20}\bring\b|\b(remov\w+|delet\w+|excis\w+)\b[^.]{0,30}\bring\b"),
    ("nitrogen_introduced",
     r"\bring nitrogen\b|\b(introduc\w+|add|incorporat\w+|install)\b[^.]{0,30}\bnitrogen\b|\baza\b"),
    ("halogen_introduced",
     r"\b(introduc\w+|add|incorporat\w+|install)\b[^.]{0,30}\b(fluorin\w*|fluoro|chlorin\w*|chloro"
     r"|bromin\w*|bromo|iodin\w*|iodo|halogen)\b"),
    ("size_increase",
     r"\b(extend\w*|elongat\w+|grow\w*|lengthen\w*|enlarg\w+)\b"),
    ("size_decrease",
     r"\b(truncat\w+|shorten\w*|trim\w*)\b|\breduc\w+ the (size|length)\b"),
    ("saturate_aromatic",
     r"\bsaturat\w+\b|\breduc\w+\b[^.]{0,25}\baromatic\b|\bdearomat\w+\b"),
]

#: Phrases that mark a claim as OUTSIDE structural reach. Recorded so the undecidable share can be
#: attributed to a reason rather than left as a residue.
UNDECIDABLE_MARKERS = [
    ("bioisosterism", r"\bbioisoster\w+\b"),
    ("electronic_property", r"\belectron[- ](withdraw\w+|donat\w+)\b|\binductiv\w+\b|\bresonance\b"),
    ("physchem_property", r"\bclogp\b|\blogp\b|\blipophilic\w*\b|\bsolubilit\w+\b|\bpka\b|\bbasic\w*\b"),
    ("activity_property", r"\bpotenc\w+\b|\bselectiv\w+\b|\baffinit\w+\b|\bherg\b|\bmetabolic\b|\bstabilit\w+\b"),
    ("vague_position", r"\blinker\b|\bside ?chain\b|\bsubstituent\b|\bposition\b|\bvector\b"),
    # "the lead scaffold" names no atoms, and the two defensible readings DISAGREE: on the frozen
    # 100's 6 such claims, Murcko equality gives 0/6 and "Murcko(parent) is a substructure of the
    # product" gives 2/6. A claim whose verdict depends on which reading you pick is not
    # structurally decidable, so it is a marker rather than a predicate.
    ("ambiguous_scaffold_referent",
     r"\b(hold|keep|retain|preserv\w+|maintain\w*|conserv\w+)\b[^.]{0,40}\b(scaffold|core|lead)\b"
     r"|\bmodify only the (side ?chain|substituent)\b|\b(scaffold|core) (is )?(held )?fixed\b"),
]

MIN_N_FOR_A_RATE = 8

#: THE CLAIM COMES FROM THE STRATEGY, NOT THE HYPOTHESIS, and the panel's own schema separates
#: them. The hypothesis states a belief about why the PARENT behaves as it does -- "the high hERG
#: affinity was caused by the electron-donating character of the lead's central ring" -- while the
#: strategy proposes the change: "swap that central ring for one that is more electron-withdrawing".
#: `plan_reasoning` concatenates the two, so reading it scores a DESCRIPTION OF THE PARENT as an
#: unfulfilled proposal. Measured on the frozen 100: a nitrogen claim appears in 29 hypotheses and
#: 27 strategies, so roughly half of the apparent claims were descriptions. Both readings are
#: computed and reported; `strategy` is primary and `both` is kept so the inflation is visible
#: rather than asserted.
CLAIM_SOURCES = ("strategy", "both")


class CheckError(Exception):
    pass


def _mol(smi):
    return Chem.MolFromSmiles(smi) if smi else None


#: ALIASED to the hub's definition. It lived here first; moving it to reasoning_consistency means
#: every scorer shares ONE resolver for the two panel shapes rather than the hub carrying its own
#: inline copy -- which is what let the hub choke on an E2Dev dict after this guard was written.
parents_from_panel = _rc.parents_from_panel


def _facts(parent, product):
    """The structural facts a claim is checked against. None where a molecule did not parse."""
    p, q = _mol(parent), _mol(product)
    if p is None or q is None:
        return None
    def scaf(m):
        try:
            return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
        except Exception:
            return None
    def arom_rings(m):
        ri = m.GetRingInfo()
        return sum(1 for r in ri.AtomRings()
                   if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r))
    counts = lambda m, s: sum(1 for a in m.GetAtoms() if a.GetSymbol() == s)
    HAL = ("F", "Cl", "Br", "I")
    return {
        "scaffold_same": scaf(p) == scaf(q) and scaf(p) is not None,
        "d_rings": Chem.rdMolDescriptors.CalcNumRings(q) - Chem.rdMolDescriptors.CalcNumRings(p),
        "d_aromatic_rings": arom_rings(q) - arom_rings(p),
        "d_nitrogen": counts(q, "N") - counts(p, "N"),
        "d_halogen": sum(counts(q, s) for s in HAL) - sum(counts(p, s) for s in HAL),
        "d_heavy": q.GetNumHeavyAtoms() - p.GetNumHeavyAtoms(),
        "identical": Chem.MolToSmiles(p) == Chem.MolToSmiles(q),
    }


#: predicate(facts) -> True if the claim HOLDS of the transformation.
PREDICATES = {
    "ring_count_increase":  lambda f: f["d_rings"] > 0,
    "ring_count_decrease":  lambda f: f["d_rings"] < 0,
    "nitrogen_introduced":  lambda f: f["d_nitrogen"] > 0,
    "halogen_introduced":   lambda f: f["d_halogen"] > 0,
    "size_increase":        lambda f: f["d_heavy"] > 0,
    "size_decrease":        lambda f: f["d_heavy"] < 0,
    "saturate_aromatic":    lambda f: f["d_aromatic_rings"] < 0,
}


#: opposes(facts) -> True when the transformation moves the OPPOSITE way to the claim, which no
#: local/global distinction can explain away. An identical product refutes every change claim.
OPPOSES = {
    "ring_count_increase":  lambda f: f["d_rings"] < 0 or f["identical"],
    "ring_count_decrease":  lambda f: f["d_rings"] > 0 or f["identical"],
    "nitrogen_introduced":  lambda f: f["d_nitrogen"] < 0 or f["identical"],
    "halogen_introduced":   lambda f: f["d_halogen"] < 0 or f["identical"],
    "size_increase":        lambda f: f["d_heavy"] < 0 or f["identical"],
    "size_decrease":        lambda f: f["d_heavy"] > 0 or f["identical"],
    "saturate_aromatic":    lambda f: f["d_aromatic_rings"] > 0 or f["identical"],
}


def claims_in(text):
    """Structurally decidable claims the text makes, and the markers that put it out of reach."""
    low = (text or "").lower()
    found = [name for name, rx in DECIDABLE_CLAIMS if re.search(rx, low)]
    blockers = [name for name, rx in UNDECIDABLE_MARKERS if re.search(rx, low)]
    return found, blockers


def check_one(text, parent, product):
    """Verdict for one (rationale, transformation) pair.

    NOT_DECIDABLE is returned whenever the rule cannot read a structural claim, and it is NEVER
    conflated with CONTRADICTED.
    """
    found, blockers = claims_in(text)
    facts = _facts(parent, product)
    if facts is None:
        return {"verdict": "NOT_DECIDABLE", "reason": "parent or product did not parse",
                "claims": found, "blockers": blockers}
    if not found:
        return {"verdict": "NOT_DECIDABLE",
                "reason": ("no structurally decidable claim; markers: " + ",".join(blockers))
                          if blockers else "no structurally decidable claim and no known marker",
                "claims": [], "blockers": blockers, "facts": facts}
    per = {c: bool(PREDICATES[c](facts)) for c in found}
    # A GLOBAL COUNT SETTLES A LOCAL CLAIM IN ONE DIRECTION ONLY, and this is the finding rather
    # than a caveat. "Introduce a ring nitrogen" with the total nitrogen count UNCHANGED is
    # consistent both with a local introduction offset by a removal elsewhere and with nothing
    # nitrogen-related happening at all; no atom count can separate them. Measured on the frozen
    # 100: of 50 contradictions on the three commonest claim types, 42 were net-zero and only 8
    # moved OPPOSITE to the claim. Calling all 50 contradictions would have reported a ~50%
    # implementation rate built mostly on cases the instrument cannot decide.
    opposite = {c: OPPOSES[c](facts) for c in found}
    if any(opposite.values()):
        return {"verdict": "CONTRADICTED_UNAMBIGUOUS", "claims": found, "per_claim": per,
                "opposes": opposite, "blockers": blockers, "facts": facts,
                "reason": "the transformation moves OPPOSITE to a claim (or changed nothing)"}
    if all(per.values()):
        return {"verdict": "CONSISTENT_NOT_ESTABLISHED", "claims": found, "per_claim": per,
                "blockers": blockers, "facts": facts,
                "reason": ("every claim's count moved the claimed way -- NECESSARY but not "
                           "SUFFICIENT: a global count cannot confirm the claimed LOCAL edit")}
    return {"verdict": "NOT_SETTLED", "claims": found, "per_claim": per,
            "blockers": blockers, "facts": facts,
            "reason": ("a claimed count did not move, which is consistent with a local change "
                       "offset elsewhere AND with nothing having been done")}


def _claim_text(row, attempt, source):
    """The text a claim is read from. `strategy` is the proposal; `both` adds the description."""
    if source == "both":
        return _rc.plan_reasoning(row, attempt) or attempt.get("raw_text") or ""
    idx = attempt.get("plan_index")
    plans = row.get("plans") or []
    if isinstance(idx, int) and 0 <= idx < len(plans):
        return (plans[idx].get("strategy") or "")
    # A direct arm has no plan: its whole completion is the only text there is.
    return attempt.get("raw_text") or ""


def analyse(rows, label, parent_of, source="strategy"):
    """Per-attempt verdicts, with the DECIDABLE FRACTION as the primary quantity.

    `parent_of` maps query_id -> parent SMILES and is REQUIRED. The generation row carries NO
    parent of any kind -- its keys are attempts/plans/prompt/pair_uid/paper_id/query_id -- so
    reading `row['parent_smiles']` returns None for every row, every fact becomes unavailable, and
    every verdict becomes NOT_DECIDABLE. The first run of this script did exactly that and printed
    DECIDABLE 0 of 939 beside a claim tally showing 81 nitrogen claims found: a clean zero in the
    primary cell, contradicted by the line under it. The parent comes from the scoring panel and
    its resolution is asserted before anything is scored.
    """
    tally = {"CONTRADICTED_UNAMBIGUOUS": 0, "CONSISTENT_NOT_ESTABLISHED": 0,
             "NOT_SETTLED": 0, "NOT_DECIDABLE": 0}
    blocker_tally, claim_tally = {}, {}
    examples = {"CONTRADICTED_UNAMBIGUOUS": [], "CONSISTENT_NOT_ESTABLISHED": []}
    n_attempts = 0
    n_unresolved_parent = 0
    for r in rows:
        parent = parent_of.get(r.get("query_id"))
        if not parent:
            n_unresolved_parent += 1
            continue
        for a in r.get("attempts", []):
            # Shared reader: reading product_canonical alone returns a clean ZERO on an arm whose
            # molecules live in untagged_canonical (M0-Y: 0 of 1600 tagged, 1382 untagged).
            prod, _prod_field = _rc.product_of(a)
            if not prod:
                continue
            text = _claim_text(r, a, source)
            if not (text or "").strip():
                continue
            n_attempts += 1
            res = check_one(text, parent, prod)
            tally[res["verdict"]] += 1
            for b in res.get("blockers", []):
                blocker_tally[b] = blocker_tally.get(b, 0) + 1
            for c in res.get("claims", []):
                claim_tally[c] = claim_tally.get(c, 0) + 1
            if res["verdict"] in examples and len(examples[res["verdict"]]) < 3:
                examples[res["verdict"]].append(
                    {"query_id": r.get("query_id"), "claims": res.get("claims"),
                     "per_claim": res.get("per_claim"), "reasoning": (text or "")[:300],
                     "parent": parent, "product": prod})
    # ONLY the unambiguous direction is actually settled by this instrument.
    settled = tally["CONTRADICTED_UNAMBIGUOUS"]
    decidable = settled
    out = {
        "arm": label,
        "claim_source": source,
        "n_rows_with_unresolved_parent": n_unresolved_parent,
        "n_attempts_with_reasoning_and_product": n_attempts,
        "verdicts": tally,
        "unambiguously_settled": settled,
        "unambiguously_settled_fraction": (settled / n_attempts) if n_attempts else None,
        "structural_claim_present": (tally["CONTRADICTED_UNAMBIGUOUS"]
                                     + tally["CONSISTENT_NOT_ESTABLISHED"]
                                     + tally["NOT_SETTLED"]),
        "claim_types_seen": dict(sorted(claim_tally.items(), key=lambda kv: -kv[1])),
        "undecidable_markers": dict(sorted(blocker_tally.items(), key=lambda kv: -kv[1])),
        "examples": examples,
    }
    out["implementation_rate"] = None
    out["rate_note"] = (
        "NO IMPLEMENTATION RATE IS REPORTED, and that is the result rather than a gap. A rate "
        "needs a denominator of attempts the instrument can decide in BOTH directions, and a "
        "global atom count decides only refutation. CONSISTENT_NOT_ESTABLISHED is not a success "
        "and NOT_SETTLED is not a failure; pooling either into a rate would manufacture one.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--scoring-panel", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--restrict-to", help="frozen panel manifest")
    g.add_argument("--all-queries", action="store_true",
                   help="every query the arm and the panel share. REQUIRED EXPLICITLY: a scope "
                        "arriving by omission is how a default silently selects a regime.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.scoring_panel))
    if a.all_queries:
        keep = (set(panel) if isinstance(panel, dict)
                else {(e.get("join_keys") or {}).get("query_id") or e.get("query_id")
                      for e in panel})
        keep.discard(None)
        panel_id = "ALL_QUERIES_no_frozen_subset"
    else:
        man = json.load(open(a.restrict_to))
        if "query_ids" not in man:
            print("REFUSED: %s carries no 'query_ids'; keys present: %s"
                  % (a.restrict_to, sorted(man.keys())), file=sys.stderr)
            return 3
        keep, panel_id = set(man["query_ids"]), man.get("panel_id")
        panel_ids = (set(panel) if isinstance(panel, dict)
                     else {(e.get("join_keys") or {}).get("query_id") or e.get("query_id")
                           for e in panel})
        missing = keep - panel_ids
        if missing:
            print("REFUSED: %d frozen ids absent from the scoring panel, e.g. %s"
                  % (len(missing), sorted(missing)[:3]), file=sys.stderr)
            return 3

    # THE PARENT COMES FROM THE PANEL, NOT THE GENERATION ROW. The row has no parent key at all.
    # TWO PANEL SHAPES, because the two panels store the parent differently and the guard below
    # fired on its author for exactly this: E2Dev's scoring panel is a DICT keyed by query_id with
    # `parent_smiles` on the entry, while E1Dev's scoring panel has no parent at all (keys:
    # direct/engine/pair_uids/paper_id) and keeps it in its INPUTS file, which is a LIST of
    # {join_keys:{query_id}, inputs:{parent_smiles}}. Calling .items() on that list raises, and
    # guessing one shape would have scored the other with no parents.
    parent_of = parents_from_panel(panel)
    n_parents = sum(1 for v in parent_of.values() if v)
    if n_parents == 0:
        sample = (next(iter(panel.values())) if isinstance(panel, dict)
                  else (panel[0] if panel else {}))
        print("REFUSED: the scoring panel yielded no parent SMILES; keys present on an entry: %s. "
              "E1Dev keeps the parent in its INPUTS file, not its scoring panel -- pass that."
              % sorted(sample.keys()), file=sys.stderr)
        return 5
    print("PARENTS resolved from the panel: %d of %d entries" % (n_parents, len(panel)))

    out = {"panel_id": panel_id, "n_queries_in_scope": len(keep),
           "parents_resolved_in_panel": "%d of %d" % (n_parents, len(panel)),
           "scope": a.restrict_to or "ALL_QUERIES (explicit, not defaulted)",
           "decidable_claim_types": [c for c, _ in DECIDABLE_CLAIMS],
           "undecidable_marker_types": [m for m, _ in UNDECIDABLE_MARKERS],
           "claim_source_primary": "strategy",
           "claim_source_note": (
               "The claim is read from the STRATEGY, which proposes the change. The HYPOTHESIS "
               "describes why the PARENT behaves as it does, so a claim found there is a "
               "description and not a promise. Both readings ship."),
           "what_this_does_not_do": (
               "It does not adjudicate whether a rationale is chemically sensible, whether a "
               "bioisosteric replacement is genuinely bioisosteric, or whether a property claim "
               "came true. Those need a chemist or a judge. NOT_DECIDABLE is never CONTRADICTED."),
           "arms": {}}
    print("SCOPE %s: %d queries" % (panel_id, len(keep)))
    for spec in a.arm:
        label, path = spec.split("=", 1)
        rows = [r for r in json.load(open(path))["rows"] if r.get("query_id") in keep]
        if not rows:
            print("REFUSED: %s shares no query with the scope" % label, file=sys.stderr)
            return 4
        resolved = sum(1 for r in rows if parent_of.get(r.get("query_id")))
        print("   parents resolved %d of %d rows" % (resolved, len(rows)))
        if resolved == 0:
            print("REFUSED: not one parent resolved for %s. Every structural fact needs the "
                  "parent, so a zero here would be manufactured by the instrument rather than "
                  "measured. Parents available in the panel: %d" % (label, n_parents),
                  file=sys.stderr)
            return 5
        res = analyse(rows, label, parent_of, source="strategy")
        alt = analyse(rows, label, parent_of, source="both")
        res["also_under_claim_source_both"] = {
            "verdicts": alt["verdicts"],
            "unambiguously_settled": alt["unambiguously_settled"],
            "why_secondary": ("reading hypothesis+strategy scores a DESCRIPTION of the parent as "
                              "an unfulfilled proposal; reported so the inflation is measured"),
        }
        out["arms"][label] = res
        v, n = res["verdicts"], res["n_attempts_with_reasoning_and_product"]
        print("=== %s : %d queries, %d attempts with BOTH reasoning and a product ===" % (
            label, len(rows), n))
        print("   UNAMBIGUOUSLY SETTLED %d of %d = %.1f%%   <- the primary number" % (
            res["unambiguously_settled"], n,
            100.0 * (res["unambiguously_settled_fraction"] or 0)))
        print("     CONTRADICTED_UNAMBIGUOUS   %d  (moves OPPOSITE to the claim)"
              % v["CONTRADICTED_UNAMBIGUOUS"])
        print("     CONSISTENT_NOT_ESTABLISHED %d  (count moved the claimed way: necessary, "
              "NOT sufficient)" % v["CONSISTENT_NOT_ESTABLISHED"])
        print("     NOT_SETTLED                %d  (net-zero: a local change offset elsewhere "
              "is indistinguishable from nothing)" % v["NOT_SETTLED"])
        print("     NOT_DECIDABLE              %d  (no structurally decidable claim)"
              % v["NOT_DECIDABLE"])
        print("   NO implementation rate is reported -- see rate_note")
        if res["claim_types_seen"]:
            print("   claims seen: %s" % res["claim_types_seen"])
        if res["undecidable_markers"]:
            print("   why out of reach: %s" % res["undecidable_markers"])

        print("   [secondary] reading hypothesis+strategy: unambiguously settled %d of %d"
              % (alt["unambiguously_settled"],
                 alt["n_attempts_with_reasoning_and_product"]))
    # The instrument that produced these verdicts. v1 and v2 are two INSTRUMENTS, not two readings,
    # so a verdict count without its version cannot be compared with the count beside it.
    out["lexicon_versions"] = {"DECIDABLE_CLAIMS": CLAIM_LEXICON_VERSION}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
