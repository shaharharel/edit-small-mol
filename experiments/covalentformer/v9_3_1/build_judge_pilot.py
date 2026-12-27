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
PASS_CRITERIA = {
    "primary": ("the judge labels >= 17 of the 19 calibration cases as edit_performed = no. "
                "These are settled by the molecules; a judge below that is not measuring the "
                "transformation."),
    "secondary": ("self-consistency across the 3 samples >= 0.80 exact agreement per item. A judge "
                  "that disagrees with ITSELF cannot adjudicate a 920-attempt population."),
    "explicitly_not_a_criterion": (
        "the DISTRIBUTION of verdicts on the 26 undecidable cases. The pilot does not know the "
        "answer there, so any distribution is consistent with a working judge and with a broken "
        "one. Reading it as a result would be the pre-written-verdict failure."),
    "if_it_fails": ("report the four metrics as permanently JUDGE_REQ under a model judge and "
                    "escalate to a human panel, rather than lowering the bar and rerunning"),
}


def build(structural, packet, samples=DEFAULT_SAMPLES, prices=None):
    arm = next(iter(structural["arms"].values()))
    v = arm["verdicts"]
    n_contra = v["CONTRADICTED_UNAMBIGUOUS"]
    n_undec = (v["NOT_DECIDABLE"] + v["NOT_SETTLED"] + v["CONSISTENT_NOT_ESTABLISHED"])
    n_cal = min(n_contra, N_CASES)
    n_test = N_CASES - n_cal
    if n_test > n_undec:
        raise SystemExit("REFUSED: only %d undecidable attempts available for %d test cases"
                         % (n_undec, n_test))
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
            "calibration_known_answer": n_cal,
            "calibration_source": ("structural_strategy_check CONTRADICTED_UNAMBIGUOUS -- the "
                                   "transformation moves OPPOSITE to the stated claim, settled by "
                                   "the molecules with no judgement involved"),
            "test_unknown_answer": n_test,
            "test_source": "structurally undecidable attempts (the population a judge must decide)",
            "available_calibration": n_contra,
            "available_undecidable": n_undec,
        },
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
            "agreement with a MODEL judge is not agreement with a chemist. The 19 calibration cases "
            "are ground truth about the TRANSFORMATION only, so clearing them shows competence on "
            "ONE of the four items; plausibility, objective alignment and literature grounding stay "
            "unvalidated by this pilot and would need a human panel."),
        "blinding": ("the packet carries no arm label and no query_id in its bytes, asserted by "
                     "test; the code->arm key is a separate artifact"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structural", required=True)
    ap.add_argument("--packet", required=True)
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
                samples=a.samples, prices=prices)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("PILOT %s -- %s" % (out["proposal"], out["state"]))
    print("  %d judgments = %d cases x %d rubric items  (the user's figure, exactly)"
          % (out["n_judgments"], out["n_cases"], out["n_rubric_items"]))
    cc = out["case_composition"]
    print("  cases: %d CALIBRATION with a known answer + %d test with none"
          % (cc["calibration_known_answer"], cc["test_unknown_answer"]))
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
    print("  PASS: %s" % out["pass_criteria_fixed_before_collection"]["primary"][:95])
    print("  wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
