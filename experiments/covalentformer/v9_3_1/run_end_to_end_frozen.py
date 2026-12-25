"""END-TO-END SCORING for a FROZEN arm's `infer_*.json`, under TWO declared parse conditions.

WHY TWO CONDITIONS AND NOT ONE. The prompt these arms are given says "Answer with the product
only" and never mentions a `<product>` tag; the inference parser requires one. The frozen model
obeyed the prompt: at the full budget, 2,187 of 2,300 attempts (95.1%) are valid untagged SMILES
and 0 of 2,300 have a product extracted. Reporting only the strict reading would publish a zero
that measures tag emission, and reporting only the permissive one would hide that the contract
was not met. Both are reported, named, side by side:

  contract_strict        the declared contract. `missing_tag:product` is a failed attempt.
                         THIS IS PRIMARY and stays primary.
  tier3_sole_candidate   the baselines' sole-candidate tier applied to the same bytes, so the
                         frozen arms and the LM baselines are read by ONE parser.

TIER 3 PREDATES THIS RUN -- that provenance is the whole difference between a condition and a
rationalisation. `parsing.py` has declared tier1_marker / tier2_code_fence / tier3_sole_candidate
since before any frozen arm ran, its `parse_generation(allow_tier3=...)` switch exists precisely
so "the result can be recomputed under the strict reading" with "both numbers reportable", and
the mode-A ChemDFM stream USED tier 3 (tier1 2,368 / tier3 6 / none 26 of 2,400). Equally
important: this was found BEFORE any K=50 score existed. After a score it would have been
parser-tuning whatever the dates said.

WHAT THE COMPARISON MEANS, and the sentence that must travel with it. The M1 and M2 prompts are
IDENTICAL for frozen and trained arms -- neither mentions the tag. So the zero is attributable to
TRAINING, not to prompt variation: it measures whether training installs an unstated output
contract. That is a real and reportable finding. It is NOT a chemistry finding and must never sit
in a table that reads as design ability. M2 - M1 is unaffected; both are trained.

NOTHING IS REGENERATED. The same tokens, seed and checkpoint underlie both conditions; only the
reading differs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                "src"))

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

#: (condition_id, allow_tier3, what the condition means)
CONDITIONS = (
    ("contract_strict", False,
     "the declared contract: a generation without the product tag is a failed attempt. PRIMARY."),
    ("tier3_sole_candidate", True,
     "the baselines' pre-existing sole-candidate tier, so the frozen arm and the LM baselines "
     "are read by one parser. Declared in parsing.py before this run and used by the mode-A "
     "ChemDFM stream (tier1 2,368 / tier3 6 / none 26 of 2,400)."),
)

INTERPRETATION = (
    "The M1/M2 prompts are IDENTICAL for frozen and trained arms and neither mentions the "
    "product tag, so a frozen-vs-trained gap here is attributable to TRAINING, not to prompt "
    "variation: it measures whether training installs an unstated output contract. That is a "
    "real finding and it is NOT a chemistry finding. It must never appear in a table that reads "
    "as design ability. M2 - M1 is unaffected; both arms are trained.")


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                       text=True).strip()
    except Exception:                                                     # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infer", required=True, help="the frozen arm's infer_<task>.json")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--out", required=True, help="directory; one subdirectory per condition")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--profile", default="production", choices=("production", "fixture"))
    a = ap.parse_args()

    from sarsmith_eval import cli
    from sarsmith_eval.baselines import e1dev as E
    from sarsmith_eval.baselines import writers
    from sarsmith_eval.baselines.join_gate import gate_a_scored_stream
    from sarsmith_eval.baselines.lm.parsing import parse_generation
    from sarsmith_eval.molkey import mol_key

    infer = json.load(open(a.infer))
    attempts = [(r["query_id"], att) for r in infer["rows"] for att in r["attempts"]]

    # ---- THE INVARIANT, CHECKED BEFORE ANYTHING IS SCORED ------------------------------------
    rows, scoring = E.resolve_panel(a.queries, a.scoring_only)
    shape = E.panel_shape(rows, scoring)
    print("E1Dev panel: " + json.dumps(shape))
    scheduled = shape["n_queries"] * int(infer["budget_k"])
    print("INVARIANT %d queries x %d budget_k = %d scheduled; found %d attempts -> %s"
          % (shape["n_queries"], infer["budget_k"], scheduled, len(attempts),
             "RECONCILES" if scheduled == len(attempts) else "MISMATCH"))
    if scheduled != len(attempts):
        print("BLOCKED: the slot count does not reconcile. A run that cannot account for its "
              "own scheduled attempts cannot be scored; missing attempts are not zero.")
        return 2
    if not shape["ids_match_scoring_side"]:
        print("BLOCKED: the inputs panel and the scoring panel name different queries.")
        return 2

    # ---- references, with the parent key DERIVED ---------------------------------------------
    refs_by_q = {}
    for row in E.pair_rows(scoring):
        refs_by_q.setdefault(row["query_id"], []).append(row["product_key"])
    qmeta, pair_rows = {}, []
    for rec in rows:
        qid = E.query_id(rec)
        pi = E.prompt_inputs(rec, goal_aware=True)
        sc = scoring.get(qid, {})
        # Derived, never copied from a panel that does not carry one. A null here files every
        # reference under a null parent and the arm scores a clean zero.
        pkey = mol_key(pi["parent_smiles"]).key
        qmeta[qid] = {"parent_smiles": pi["parent_smiles"], "paper_id": sc.get("paper_id"),
                      "episode_uid": None, "mode": "B", "split": "dev", "parent_key": pkey,
                      "n_reference": len(refs_by_q.get(qid, [])),
                      "objective_consumed_by_this_method": True}
        for pk in sorted(refs_by_q.get(qid, [])):
            pair_rows.append({"paper_id": sc.get("paper_id"), "episode_uid": None,
                              "query_id": qid, "parent_key": pkey, "product_key": pk})

    method = infer["method_id"]
    ck = os.path.basename(str(infer.get("checkpoint") or "OpenDFM/ChemDFM-v2.0-14B"))
    results = {}

    for cond, allow_tier3, meaning in CONDITIONS:
        stream = writers.PredictionStream(
            method_id=method, checkpoint=ck, condition_id=cond, seed=a.seed,
            budget=int(infer["budget_k"]), is_stand_in=False,
            policy_disclosure="%s | %s" % (meaning, INTERPRETATION))
        tiers, statuses = Counter(), Counter()
        for qid, att in attempts:
            raw = att.get("raw_text")
            pg = parse_generation(raw, allow_tier3=allow_tier3) if raw is not None else None
            status = pg.status if pg else "empty"
            tiers[pg.tier if pg else "none"] += 1
            statuses[status] += 1
            stream.add({
                "query_id": qid, "method_id": method, "checkpoint": ck, "condition_id": cond,
                "seed": a.seed, "attempt_index": att["attempt_index"], "status": status,
                "product_smiles_raw": (pg.smiles or pg.smiles_raw or "") if pg else "",
                "raw_text": raw, "parse_tier": pg.tier if pg else "none",
                "parse_reason": (pg.reason or "") if pg else "no_raw_text",
                "hit_token_limit": bool(att.get("hit_token_limit")),
            })
        out_dir = os.path.join(a.out, cond)
        os.makedirs(out_dir, exist_ok=True)
        preds = os.path.join(out_dir, "predictions.jsonl")
        wrote = writers.write_streams([stream], preds, os.path.join(out_dir, "raw_log.jsonl"))
        manifest = writers.build_manifest(
            [stream], qmeta, budget=int(infer["budget_k"]), source="real", pair_rows=pair_rows,
            primary_condition=cond,
            method_specs={method: {"family": "frozen base LM, no adapter",
                                   "checkpoint": ck,
                                   "frozen_backbone": infer.get("frozen_backbone"),
                                   "n_trainable_tensors": infer.get("n_trainable_tensors"),
                                   "resolved_max_new_tokens": infer.get("resolved_max_new_tokens"),
                                   "goal_blind": False}})
        # E1Dev has no episode level; the guard is right to refuse rather than score an empty set.
        manifest["reference_episode_key"] = None
        # The production profile scores prefixes [1, 10, 50] off the ONE ordered list of draws;
        # omitting it left the manifest declaring only [50] and the budget guard refused, which
        # is the guard working: budgets are rejected, never clamped.
        manifest["profile"] = a.profile
        # THE PREFIX GRID. Every prefix K is the first N DRAWS of the ONE ordered list this run
        # produced -- not a re-generation at a smaller budget. Attempts are added in index order
        # above, so cutting at 1 and 10 is a prefix of the same stream scored at 50.
        manifest["k_values"] = [1, 10, int(infer["budget_k"])]
        manifest["parse_condition"] = {"condition_id": cond, "allow_tier3": allow_tier3,
                                       "meaning": meaning, "interpretation": INTERPRETATION,
                                       "tier_distribution": dict(tiers),
                                       "status_distribution": dict(statuses)}
        manifest["parser_commit"] = _git_rev()
        man = os.path.join(out_dir, "manifest.json")
        with open(man, "w") as fh:
            json.dump(manifest, fh, indent=2)
        report_dir = os.path.join(out_dir, "report")
        os.makedirs(report_dir, exist_ok=True)
        cli.run(preds, man, report_dir)
        g = gate_a_scored_stream(preds, man, os.path.join(report_dir, "report.json"),
                                 label="%s/%s" % (method, cond))
        rep = json.load(open(os.path.join(report_dir, "report.json")))
        t0 = [t for t in rep["tables"] if t.get("table_id") == "T0"][0]["rows"]
        hits = sum(1 for r in t0 if r.get("hit_D"))
        results[cond] = {"rows": wrote["n_rows"], "hits": hits, "n_queries": len(t0),
                         "tiers": dict(tiers), "statuses": dict(statuses),
                         "same_query": g["n_same_query_matches"],
                         "cross_query": g["n_cross_query_matches"]}
        print("  %-22s Hit@%d = %d/%d   gate: %d same / %d cross   tiers=%s"
              % (cond, infer["budget_k"], hits, len(t0), g["n_same_query_matches"],
                 g["n_cross_query_matches"], dict(tiers)))

    with open(os.path.join(a.out, "BOTH_CONDITIONS.json"), "w") as fh:
        json.dump({"method": method, "scheduled": scheduled, "attempts": len(attempts),
                   "budget_k": infer["budget_k"], "conditions": results,
                   "interpretation": INTERPRETATION,
                   "primary": "contract_strict"}, fh, indent=2, sort_keys=True)
    print("\nPRIMARY is contract_strict. " + INTERPRETATION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
