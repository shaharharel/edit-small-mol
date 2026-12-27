#!/usr/bin/env python3
"""The 180-judgment external-judge PILOT: a specification to approve or decline. INCURS NOTHING.

The figure 180 is the user's own, so the design is sized to exactly 180 rather than proposing a
range. It buys ONE thing: whether a model judge can do this at all. That is a RELIABILITY question,
not an arm-comparison question, which is why the pilot is single-arm -- spending the 180 across
three arms would halve the calibration set and buy coverage the pilot does not need.

    45 cases x 4 rubric items = 180 judgments, exactly

THE CALIBRATION SET IS FREE AND IT IS THE PILOT'S PASS/FAIL. The structural strategy check
unambiguously refutes 19 of M3's attempts -- the transformation moves OPPOSITE to the stated claim,
settled by the molecules alone with no judgement involved. Those 19 have a KNOWN ANSWER.
**If a judge cannot identify them as contradictions, it cannot be trusted on the 920 attempts it
would have to decide unaided.** That set exists only because the structural rule ran first, and it
costs nothing to include.

    19  structurally CONTRADICTED   known answer: edit_performed = no
    26  structurally UNDECIDABLE    the real question, no known answer
    45  cases

WHAT THE PILOT CANNOT ESTABLISH, stated so an approval is informed: agreement with a MODEL judge is
not agreement with a chemist. The 19 calibration cases are ground truth about the TRANSFORMATION,
not about plausibility, objective alignment or literature grounding -- so a judge that clears them
has been shown competent on one of four items. The other three remain unvalidated by this pilot and
would need a human panel.

NO PRICE IS HARDCODED. Token counts are MEASURED from the real packet; the rate must be supplied by
the caller from the current rate card, because a price recalled from memory is an invented number
and this project has a standing rule against those.
"""
import argparse
import collections
import json
import os
import sys

#: MEASURED from data/e2dev_reasoning_panel/REVIEW_PACKET_v1.json, not estimated from prose length.
MEASURED_TOKENS = {
    "rubric_chars": 1103,
    "instructions_chars": 234,
    "case_payload_chars_median": 308,
    "case_payload_chars_max": 546,
    "input_tokens_per_call": 411,      # (rubric + instructions + one case) / 4 chars-per-token
    "output_tokens_per_call": 120,     # verdict + one-sentence justification per item
    "note": ("one CALL carries all four rubric items for one case, so calls = cases x samples, "
             "not cases x items x samples"),
}

N_CASES = 45
N_ITEMS = 4
N_JUDGMENTS = N_CASES * N_ITEMS          # 180, the user's figure, hit exactly
DEFAULT_SAMPLES = 3                      # self-consistency; 1 would not expose judge variance

MODEL = {
    "name": "claude-opus-5",
    "why": ("The pilot asks whether a judge CAN do this at all. A cheaper model failing would not "
            "distinguish 'not judgeable' from 'wrong model', so the pilot must run on the most "
            "capable model available and the cost question comes afterwards."),
    "follow_on": ("If Opus clears the 19 calibration cases, re-run the full set on claude-sonnet-5-5 "
                  "and compare on those SAME 19. That is a matched comparison over one fixed "
                  "calibration set rather than two independent runs."),
}

#: Fixed BEFORE any judgement is collected, so a disappointing result cannot be reinterpreted.
#: THE REFUTED DESIGN, KEPT SO THE CORRECTION IS LEGIBLE. The first version's calibration set was
#: 19 structurally REFUTED cases and nothing else, and its primary criterion was "label >= 17 of 19
#: as edit_performed = no". A judge that ALWAYS answers no scores 19 of 19 and passes. That is a
#: non-vacuity failure in the pass criterion itself -- a guard whose failing branch is unreachable,
#: in a measurement design rather than in code -- and no amount of care in running it would have
#: caught it, because the run would have looked clean.
REFUTED_DESIGN = {
    "what_it_was": "19 negatives only; primary criterion >= 17 of 19 labelled no",
    "why_it_fails": "a judge stuck on 'no' scores 19/19 and passes; sensitivity is never tested",
    "fix": "balanced classes with independently VERIFIED positives, and balanced accuracy as the "
           "criterion, which a stuck judge scores at 0.50",
}

#: Composition. Positives are MCS-LOCALISED (the claimed feature sits in the fragment that actually
#: changed), not global counts -- a global count moving the claimed way is necessary and not
#: sufficient, so the CONSISTENT_NOT_ESTABLISHED bucket cannot supply ground truth.
CALIBRATION_DESIGN = {
    "positive": {"n": 18, "known_answer": "edit_performed = yes",
                 "established_by": "MCS-localised added fragment contains the claimed feature; "
                                   "no undecidable marker present in the text"},
    "negative": {"n": 18, "known_answer": "edit_performed = no",
                 "established_by": "the transformation moves OPPOSITE to the stated claim"},
    "abstention_correct": {"n": 9, "known_answer": "ABSTAIN is correct or acceptable",
                           "established_by": "the text carries an undecidable marker "
                                             "(bioisosterism, a vague position, a physchem "
                                             "rationale), so no structural answer exists"},
    "total_cases": 45,
    "why_abstention_is_offered": (
        "a judge forced to choose on an undecidable case is being scored on noise. Permitting "
        "ABSTAIN makes the undecidable cases informative instead of a coin flip, and makes "
        "over-abstention measurable as its own failure mode."),
}

PASS_CRITERIA = {
    "primary": ("BALANCED ACCURACY >= 0.80 on the 36 known-answer cases, computed as "
                "(sensitivity + specificity) / 2 over the edit_performed item. A judge stuck on "
                "either answer scores 0.50 and FAILS, which the single-class design could not "
                "detect."),
    "primary_floor_both_sides": ("sensitivity >= 0.70 AND specificity >= 0.70 independently. "
                                 "Balanced accuracy alone can be met by a judge that is excellent "
                                 "on one class and near-chance on the other."),
    "secondary_consistency": ("self-consistency across the 3 samples >= 0.80 exact agreement per "
                              "item. A judge that disagrees with ITSELF cannot adjudicate a "
                              "920-attempt population."),
    "secondary_abstention": ("abstention on the 36 KNOWN-ANSWER cases <= 0.30. A judge that "
                             "abstains on everything is unusable, and abstention is not a way to "
                             "avoid being scored."),
    "metrics_to_report": ["sensitivity", "specificity", "balanced_accuracy", "abstention_rate",
                          "abstention_rate_on_known_answer_cases",
                          "repeated_judgment_consistency"],
    "why_not_a_single_accuracy_figure": (
        "a one-sided set invites exactly that, and accuracy on an unbalanced set is reported by "
        "the majority class. All five quantities ship together or none does."),
    "explicitly_not_a_criterion": (
        "the DISTRIBUTION of verdicts on the abstention-correct cases beyond the abstention rate "
        "itself. The pilot does not know a structural answer there, so reading the yes/no split "
        "would be the pre-written-verdict failure."),
    "scope_of_what_a_pass_establishes": (
        "calibration of TRANSFORMATION CORRESPONDENCE validates that dimension ONLY. Plausibility, "
        "objective alignment and literature grounding remain EXPLORATORY until independently "
        "calibrated -- and a FAILED pilot does NOT make them permanently unavailable: they are "
        "UNCALIBRATED, not JUDGE_REQ-forever."),
    "if_it_fails": ("report transformation correspondence as uncalibrated under a model judge and "
                    "escalate to a human panel, rather than lowering the bar and rerunning"),
}


def evaluate(responses, known):
    """Score a completed pilot. EXECUTABLE criteria, so 'a stuck judge fails' is a MECHANISM.

    The refuted design's criterion was prose, and prose cannot distinguish a working judge from a
    stuck one -- a reader has to notice. This computes the five quantities and returns a verdict,
    and its test asserts that an always-"no" judge FAILS. Without that, the fix would be a longer
    paragraph rather than a guard.

    responses: {case_id: [verdict, ...]} with verdict in {"yes", "no", "abstain"}.
    known:     {case_id: "yes" | "no" | "abstain_correct"}
    """
    def majority(vs):
        return collections.Counter(vs).most_common(1)[0][0] if vs else None

    tp = fn = tn = fp = 0
    abst_known = abst_all = n_known = n_all = 0
    consistent = 0
    for cid, vs in responses.items():
        n_all += 1
        abst_all += 1 if majority(vs) == "abstain" else 0
        consistent += 1 if len(set(vs)) == 1 else 0
        truth = known.get(cid)
        if truth not in ("yes", "no"):
            continue
        n_known += 1
        m = majority(vs)
        if m == "abstain":
            abst_known += 1
            # An abstention on a known-answer case is NOT credited to either class. Counting it as
            # correct would let a judge abstain its way to a pass.
            continue
        if truth == "yes":
            tp += 1 if m == "yes" else 0
            fn += 1 if m == "no" else 0
        else:
            tn += 1 if m == "no" else 0
            fp += 1 if m == "yes" else 0
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    bal = ((sens + spec) / 2) if (sens is not None and spec is not None) else None
    cons = consistent / n_all if n_all else None
    ar_known = abst_known / n_known if n_known else None
    checks = {
        "balanced_accuracy_at_least_0.80": (bal is not None and bal >= 0.80),
        "sensitivity_at_least_0.70": (sens is not None and sens >= 0.70),
        "specificity_at_least_0.70": (spec is not None and spec >= 0.70),
        "consistency_at_least_0.80": (cons is not None and cons >= 0.80),
        "abstention_on_known_at_most_0.30": (ar_known is not None and ar_known <= 0.30),
    }
    return {
        "sensitivity": sens, "specificity": spec, "balanced_accuracy": bal,
        "repeated_judgment_consistency": cons,
        "abstention_rate": (abst_all / n_all if n_all else None),
        "abstention_rate_on_known_answer_cases": ar_known,
        "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "n_known_answer_cases": n_known,
        "checks": checks,
        "PASS": all(checks.values()),
        "note": ("a single accuracy figure is deliberately NOT returned: on an unbalanced set it "
                 "is reported by the majority class, which is how the refuted design passed a "
                 "stuck judge"),
    }


def build(structural, packet, samples=DEFAULT_SAMPLES, prices=None, local=None):
    arm = next(iter(structural["arms"].values()))
    v = arm["verdicts"]
    n_contra = v["CONTRADICTED_UNAMBIGUOUS"]
    if local is None:
        raise SystemExit(
            "REFUSED: a calibration set needs independently VERIFIED POSITIVES. Pass "
            "--local-verification (verify_local_edit.py output). Without it the set is negatives "
            "only, and a judge that always answers 'no' passes -- the design this version exists "
            "to correct.")
    lv = local["verdicts"]
    n_pos = lv.get("VERIFIED_POSITIVE", 0)
    n_abst = lv.get("BLOCKED_BY_UNDECIDABLE_MARKER", 0)
    want = CALIBRATION_DESIGN
    shortfalls = []
    if n_pos < want["positive"]["n"]:
        shortfalls.append(f"verified positives {n_pos} < {want['positive']['n']}")
    if n_contra < want["negative"]["n"]:
        shortfalls.append(f"negatives {n_contra} < {want['negative']['n']}")
    if n_abst < want["abstention_correct"]["n"]:
        shortfalls.append(f"abstention-correct {n_abst} < {want['abstention_correct']['n']}")
    if shortfalls:
        raise SystemExit("REFUSED: the balanced calibration set cannot be filled: "
                         + "; ".join(shortfalls)
                         + ". Shrinking a class rather than reporting the shortfall is how a "
                           "one-sided set gets rebuilt by accident.")
    n_cal = want["positive"]["n"] + want["negative"]["n"]
    n_test = want["abstention_correct"]["n"]
    calls = N_CASES * samples
    tin = calls * MEASURED_TOKENS["input_tokens_per_call"]
    tout = calls * MEASURED_TOKENS["output_tokens_per_call"]
    cost = None
    if prices:
        cost = {
            "input_usd_per_mtok": prices[0],
            "output_usd_per_mtok": prices[1],
            "total_usd": round(tin / 1e6 * prices[0] + tout / 1e6 * prices[1], 4),
            "per_judgment_usd": round(
                (tin / 1e6 * prices[0] + tout / 1e6 * prices[1]) / N_JUDGMENTS, 6),
            "rate_source": "SUPPLIED BY THE CALLER, not recalled by the author",
        }
    return {
        "proposal": "external_judge_pilot_180",
        "state": "PROPOSED -- NOTHING INCURRED, NO API CALL MADE",
        "n_judgments": N_JUDGMENTS,
        "n_cases": N_CASES,
        "n_rubric_items": N_ITEMS,
        "samples_per_case": samples,
        "api_calls": calls,
        "arms": {
            "pilot_arm": arm["arm"],
            "why_single_arm": (
                "the pilot measures JUDGE RELIABILITY, not arm performance. Arm identity is "
                "irrelevant to whether a judge agrees with ground truth and with itself, and "
                "splitting 180 across three arms would halve the calibration set for coverage the "
                "pilot does not need. Cross-arm blinding is the FOLLOW-ON, which the three-arm "
                "E1Dev packet enables."),
        },
        "case_composition": {
            "positive_known_yes": want["positive"]["n"],
            "negative_known_no": want["negative"]["n"],
            "abstention_correct": want["abstention_correct"]["n"],
            "calibration_known_answer_total": n_cal,
            "balance": "18 / 18 -- a judge stuck on either answer scores 0.50 balanced accuracy",
            "positive_source": ("verify_local_edit VERIFIED_POSITIVE -- the claimed feature is in "
                                "the MCS-LOCALISED added fragment and the text carries no "
                                "undecidable marker. NOT a global count: a global count moving the "
                                "claimed way is necessary and not sufficient."),
            "negative_source": ("structural_strategy_check CONTRADICTED_UNAMBIGUOUS -- the "
                                "transformation moves OPPOSITE to the stated claim"),
            "abstention_source": ("verify_local_edit BLOCKED_BY_UNDECIDABLE_MARKER -- no "
                                  "structural answer exists, so ABSTAIN is correct"),
            "available_positive": n_pos,
            "available_negative": n_contra,
            "available_abstention_correct": n_abst,
            "excluded_from_positives": {
                "VERIFIED_FEATURE_POSITION_UNVERIFIED": lv.get(
                    "VERIFIED_FEATURE_POSITION_UNVERIFIED", 0),
                "why": ("the FEATURE is verified and the POSITION is not; offering these as clean "
                        "positives would label a partly-unverified case as ground truth"),
            },
        },
        "calibration_design": want,
        "refuted_design": REFUTED_DESIGN,
        "rubric_items": [r["id"] for r in packet.get("rubric", [])],
        "model": MODEL,
        "measured_tokens": MEASURED_TOKENS,
        "token_budget": {"input": tin, "output": tout, "total": tin + tout},
        "cost": cost or {
            "status": "NOT COMPUTED",
            "reason": ("no rate supplied. Pass --input-price and --output-price in USD per million "
                       "tokens from the CURRENT rate card. A price recalled from memory is an "
                       "invented number."),
        },
        "pass_criteria_fixed_before_collection": PASS_CRITERIA,
        "what_this_cannot_establish": (
            "agreement with a MODEL judge is not agreement with a chemist. The 36 known-answer "
            "cases are ground truth about the TRANSFORMATION only, so clearing them shows "
            "competence on ONE of the four items; plausibility, objective alignment and literature "
            "grounding stay EXPLORATORY until independently calibrated. A FAILED pilot leaves them "
            "UNCALIBRATED, not permanently unavailable."),
        "abstention": {
            "permitted": True,
            "why": want["why_abstention_is_offered"],
            "over_abstention_is_a_failure_mode": ("measured as abstention_rate_on_known_answer_"
                                                  "cases, capped at 0.30 by the pass criteria"),
        },
        "blinding": ("the packet carries no arm label and no query_id in its bytes, asserted by "
                     "test; the code->arm key is a separate artifact"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structural", required=True)
    ap.add_argument("--packet", required=True)
    ap.add_argument("--local-verification", required=True,
                    help="verify_local_edit.py output, supplying the VERIFIED POSITIVES. Required: "
                         "without it the calibration set is negatives only and a judge stuck on "
                         "'no' passes.")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    ap.add_argument("--input-price", type=float, help="USD per MILLION input tokens")
    ap.add_argument("--output-price", type=float, help="USD per MILLION output tokens")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if (a.input_price is None) != (a.output_price is None):
        print("REFUSED: supply BOTH --input-price and --output-price or neither; a half-specified "
              "rate yields a cost that looks computed and is not", file=sys.stderr)
        return 2
    prices = (a.input_price, a.output_price) if a.input_price is not None else None
    out = build(json.load(open(a.structural)), json.load(open(a.packet)),
                samples=a.samples, prices=prices,
                local=json.load(open(a.local_verification)))
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("PILOT %s -- %s" % (out["proposal"], out["state"]))
    print("  %d judgments = %d cases x %d rubric items  (the user's figure, exactly)"
          % (out["n_judgments"], out["n_cases"], out["n_rubric_items"]))
    cc = out["case_composition"]
    print("  cases: %d POSITIVE (known yes) + %d NEGATIVE (known no) + %d ABSTENTION-CORRECT"
          % (cc["positive_known_yes"], cc["negative_known_no"], cc["abstention_correct"]))
    print("    balance: %s" % cc["balance"])
    print("    available: pos %d / neg %d / abstain %d  (a shortfall REFUSES rather than "
          "shrinking a class)"
          % (cc["available_positive"], cc["available_negative"],
             cc["available_abstention_correct"]))
    print("  model: %s" % out["model"]["name"])
    tb = out["token_budget"]
    print("  budget: %d API calls, %d input + %d output tokens"
          % (out["api_calls"], tb["input"], tb["output"]))
    c = out["cost"]
    if c.get("total_usd") is not None:
        print("  COST: $%.4f total = $%.6f per judgment (rate supplied by the caller)"
              % (c["total_usd"], c["per_judgment_usd"]))
    else:
        print("  COST: %s -- %s" % (c["status"], c["reason"][:80]))
    pcr = out["pass_criteria_fixed_before_collection"]
    print("  PASS (primary): %s" % pcr["primary"][:110])
    print("  PASS (both sides): %s" % pcr["primary_floor_both_sides"][:95])
    print("  REPORTS: %s" % ", ".join(pcr["metrics_to_report"]))
    print("  SCOPE: %s" % pcr["scope_of_what_a_pass_establishes"][:120])
    print("  wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
