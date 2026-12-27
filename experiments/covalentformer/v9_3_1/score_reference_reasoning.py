#!/usr/bin/env python3
"""Score the CHEMISTS' OWN reasoning with the same five-class scheme used on generated reasoning.

THE QUESTION THIS ANSWERS, which the generated figure cannot answer alone: M3's rationales are
generic-or-goal-only (classes 4+5) on 58.3% of attempts. Three explanations are consistent with
that number and they have completely different consequences:

    SOURCE SUPERVISION   the chemists' own recorded hypotheses and strategies are themselves
                         goal-stating rather than operation-stating, and the model reproduces what
                         it was shown. Then the finding is about the CORPUS, not the model.
    MODEL LEARNING       the source states operations and the model does not learn to.
    CLASSIFIER LIMITS    the classifier scores operation-stating text as goal-only, in which case
                         the number is about the instrument and not about anything else.

**The reference annotations are the control that separates the first from the second**, and the
third is bounded by the same run: a classifier that scores HUMAN expert reasoning as
overwhelmingly empty is more likely to be mis-scoring than to have discovered that chemists do not
state operations.

THE SAME `classify` IS USED, imported from reasoning_consistency rather than reimplemented. A
second implementation of the scheme could drift from the one that produced the generated figures,
and then the comparison would measure the difference between two classifiers.

UNITS DIFFER AND IT IS STATED, NOT HIDDEN. A chemist contributes ONE hypothesis+strategy per pair;
a model contributes K attempts per query. So this compares a per-PAIR human distribution against a
per-ATTEMPT model distribution, and the per-attempt figure is additionally shaped by how often an
arm repeats itself. The plan-level model figure is the closer analogue and is reported beside it.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "reasoning_consistency", os.path.join(HERE, "reasoning_consistency.py"))
_rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rc)

CLASSES = ("1_unchanged_despite_proposal", "2or3_changed_edit_described",
           "4_generic_or_unsupported_rationale", "5_design_without_adequate_reasoning",
           "no_reasoning_emitted", "other")


def _rows_from_training(path, limit=None):
    """One record per (parent, product, hypothesis, strategy) -- the supervision as given."""
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # `product_smiles` is None on these rows and `product` carries the value; asking for
            # the first would silently yield a record with no product and score as unparseable.
            prod = r.get("product") or r.get("product_smiles")
            parent = r.get("parent_smiles")
            hyp, strat = (r.get("hypothesis") or ""), (r.get("strategy") or "")
            if not (prod and parent and (hyp or strat)):  # noqa: E501
                continue
            out.append({"text": (hyp + " " + strat).strip(), "product": prod, "parent": parent,
                        "paper_id": r.get("paper_id"), "partition": r.get("partition"),
                        "pair_uid": r.get("pair_uid")})
            if limit and len(out) >= limit:
                break
    return out


def _rows_from_panel(path, limit=None):
    """A validation query contributes one record per reference: one rationale, one real edit."""
    panel = json.load(open(path))
    out = []
    for q, v in panel.items():
        parent = v.get("parent_smiles")
        rz = v.get("reasoning") or {}
        text = ((rz.get("hypothesis") or "") + " " + (rz.get("strategy") or "")).strip()
        refs = v.get("direct") or []
        if isinstance(refs, dict):
            refs = list(refs.values())
        for ref in refs:
            smi = ref if isinstance(ref, str) else (ref or {}).get("smiles")
            if parent and smi and text:
                out.append({"text": text, "product": smi, "parent": parent,
                            "paper_id": v.get("paper_id"), "partition": "validation",
                            "query_id": q})
        if limit and len(out) >= limit:
            break
    return out


def score(rows, label):
    # `classify` returns a TUPLE (class_name, reason_tag). Keying a Counter by the tuple and then
    # looking the class up BY STRING returns 0 for every class, which produced an exact 0.0% on
    # 9,271 and 1,379 records -- a clean, plausible, entirely manufactured zero in the one cell
    # this comparison exists to measure. Unpack, and assert the class is one we know.
    tally = collections.Counter()
    reasons = collections.Counter()
    for r in rows:
        # MATCHED TREATMENT, not a convenience. `classify` reads tagged blocks via
        # `reasoning_text`, and reasoning_consistency.main() SYNTHESISES
        # "<hypothesis>%s</hypothesis>" for the chain arm so one classifier serves both schemas.
        # Passing the chemists' plain text instead put 100% of 10,650 records into
        # `no_reasoning_emitted` -- the absent-field-as-zero defect, in the control itself. The
        # chemist rationale is wrapped exactly as the chain arm's is, so the two are comparable by
        # construction rather than by assertion.
        verdict = _rc.classify(_rc.REASONING_WRAP % r["text"] if hasattr(_rc, "REASONING_WRAP")
                               else "<hypothesis>%s</hypothesis>" % r["text"],
                               r["product"], r["parent"])
        cls, reason = verdict if isinstance(verdict, tuple) else (verdict, None)
        if cls not in CLASSES:
            raise SystemExit(f"REFUSED: classify returned an unknown class {cls!r}. A class this "
                             f"code does not know would be counted as zero in every reported cell.")
        tally[cls] += 1
        reasons[reason] += 1
    n = sum(tally.values())
    parse = n - tally["no_reasoning_emitted"]
    c4 = tally["4_generic_or_unsupported_rationale"]
    c5 = tally["5_design_without_adequate_reasoning"]
    prop = tally["1_unchanged_despite_proposal"] + tally["2or3_changed_edit_described"]
    return {
        "label": label,
        "n_records": n,
        "n_parseable": parse,
        "classes": {k: tally[k] for k in CLASSES},
        "pct_of_parseable": {k: (100.0 * tally[k] / parse if parse else None) for k in CLASSES},
        "generic_or_goal_only_pct": (100.0 * (c4 + c5) / parse) if parse else None,
        "pct_of_proposals_accompanied_by_a_change": (
            100.0 * tally["2or3_changed_edit_described"] / prop) if prop else None,
        "n_distinct_papers": len({r.get("paper_id") for r in rows if r.get("paper_id")}),
        "unit": "one record per (parent, product, rationale) -- a PAIR, not an attempt",
        "reason_tags": dict(reasons.most_common()),
        "class_counts_sum_check": sum(tally.values()),
    }


#: Operation verbs a chemist actually uses, probed against the classifier's own lexicon. This is
#: printed WITH the result because the hand-check refuted the comfortable reading: the classifier
#: scores "Fill the hydrophobic cavity with a larger ring system" as inadequate reasoning, and that
#: is an OPERATION. A rate built on an incomplete lexicon is an UPPER BOUND on emptiness, for the
#: human reference and the model alike -- so it inflates the LEVEL and cannot explain a
#: model-versus-human DIFFERENCE, because the same lexicon scores both.
LEXICON_PROBE = ("vary", "fill", "constrain", "use", "select", "rigidify", "introduce", "replace",
                 "add", "remove", "substitute", "modify", "truncate", "cyclise")


def audit_lexicon():
    present, absent = [], []
    for v in LEXICON_PROBE:
        (present if _rc.EDIT_VERB.search("We %s the ring" % v) else absent).append(v)
    return {
        "operation_verbs_present": present,
        "operation_verbs_ABSENT": absent,
        "noun_form_inconsistency": {
            "substitutions": bool(_rc.EDIT_VERB.search("aromatic substitutions")),
            "substituents": bool(_rc.EDIT_VERB.search("vary the substituents")),
            "note": ("'substitut\\w*' matches 'substitutions' and NOT 'substituents', which is a "
                     "different stem; so noun forms are admitted inconsistently"),
        },
        "consequence": ("every classes-4+5 rate here is an UPPER BOUND on emptiness. It inflates "
                        "the LEVEL for human reference and model alike, so it cannot explain a "
                        "model-vs-human DIFFERENCE -- the same lexicon scores both sides."),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--training", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--panel", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare-to", action="append", default=[], metavar="LABEL=PATH",
                    help="a generated-reasoning consistency artifact, for the side-by-side")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not (a.training or a.panel):
        print("REFUSED: give at least one --training or --panel source", file=sys.stderr)
        return 2

    out = {"sources": {}, "generated_for_comparison": {}, "classifier_lexicon_audit": audit_lexicon(),
           "classifier": "reasoning_consistency.classify -- IMPORTED, not reimplemented",
           "unit_caveat": ("reference rows are per-PAIR and generated rows are per-ATTEMPT; the "
                           "per-attempt figure is additionally shaped by how often an arm repeats "
                           "itself, so the plan-level generated figure is the closer analogue")}
    for spec in a.training:
        label, path = spec.split("=", 1)
        rows = _rows_from_training(path, a.limit)
        if not rows:
            print("REFUSED: %s yielded 0 usable records. A zero here would be indistinguishable "
                  "from a source with no reasoning." % path, file=sys.stderr)
            return 3
        sc = score(rows, label)
        if not sc["n_parseable"]:
            print(f"REFUSED: 0 of {sc['n_records']} reference records parsed as carrying "
                  f"reasoning. A control that parses nothing reports every class as zero, which "
                  f"is indistinguishable from a source whose reasoning is empty -- and that is "
                  f"the exact question this script exists to answer.", file=sys.stderr)
            return 4
        out["sources"][label] = sc
    for spec in a.panel:
        label, path = spec.split("=", 1)
        rows = _rows_from_panel(path, a.limit)
        if not rows:
            print("REFUSED: %s yielded 0 usable records." % path, file=sys.stderr)
            return 3
        sc = score(rows, label)
        if not sc["n_parseable"]:
            print(f"REFUSED: 0 of {sc['n_records']} reference records parsed as carrying "
                  f"reasoning; see the training-source refusal above for why this is fatal.",
                  file=sys.stderr)
            return 4
        out["sources"][label] = sc
    for spec in a.compare_to:
        label, path = spec.split("=", 1)
        d = json.load(open(path))
        for arm, c in (d.get("classes") or {}).items():
            parse = sum(c[k]["n"] for k in CLASSES if k in c) - c.get(
                "no_reasoning_emitted", {}).get("n", 0)
            if not parse:
                continue
            g = (c.get("4_generic_or_unsupported_rationale", {}).get("n", 0)
                 + c.get("5_design_without_adequate_reasoning", {}).get("n", 0))
            out["generated_for_comparison"][f"{label}:{arm}"] = {
                "n_parseable": parse, "generic_or_goal_only_pct": 100.0 * g / parse}

    aud = out["classifier_lexicon_audit"]
    print("CLASSIFIER LEXICON AUDIT -- read this BEFORE the rates below")
    print(f"  operation verbs ABSENT from EDIT_VERB: {aud['operation_verbs_ABSENT']}")
    print("  so every 4+5 rate is an UPPER BOUND on emptiness, for reference AND model alike.")
    print("  It inflates the LEVEL and cannot explain a model-vs-human DIFFERENCE.")
    print()
    print("GENERIC-OR-GOAL-ONLY (classes 4+5), one classifier, reference vs generated")
    print(f"  {'source':34s} {'n_parseable':>12s} {'4+5 %':>8s} {'papers':>7s}")
    for k, v in out["sources"].items():
        print(f"  {('REFERENCE ' + k):34s} {v['n_parseable']:12d} "
              f"{v['generic_or_goal_only_pct']:7.1f}% {v['n_distinct_papers']:7d}")
    for k, v in out["generated_for_comparison"].items():
        print(f"  {('generated ' + k):34s} {v['n_parseable']:12d} "
              f"{v['generic_or_goal_only_pct']:7.1f}%       -")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
