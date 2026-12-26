"""Actual training exposure per arm (investigation item B).

WHAT THIS ANSWERS, AND HOW IT KNOWS
-----------------------------------
How many of the 3,647 fit-only records actually contributed to each SELECTED model, and
with what repetition -- computed from the `example_ids` that `train_log.jsonl` records at
every optimizer step.

It does NOT replay the sampler. A replay predicts what the sampler WOULD draw; the logged
ids are what it DID draw. Where those two disagree the log is right by construction, and a
replay would additionally depend on reproducing seed, panel order and exclusion state
exactly -- three things that have each been wrong at least once on this project. So the
log is the source and the replay is not built.

THE CUTOFF IS THE SELECTED CHECKPOINT, NOT THE END OF TRAINING
--------------------------------------------------------------
Exposure is reported at each arm's RESTORE TARGET as well as at its stopping step, because
the shipped model is the selected snapshot. Counting every example the run ever consumed
would overstate what the selected model was trained on -- for M1 by a third, since it was
selected at step 27 and ran to 81.

THE EXAMPLE COUNT RECONCILES ONLY VIA THE EPOCH REMAINDER
---------------------------------------------------------
A naive check -- examples == (selected_step + 1) x accum -- holds for M1 (448 == 28 x 16)
and FAILS for the other three (865 vs 880, 877 vs 880). It is the naive check that is
wrong. With 849 presentations and accum 16, epoch 1 is 53 full steps plus a final partial
batch of 1, so 54 steps consume 849 examples rather than 864; step 54 is the first step of
epoch 2 and adds 16, giving 865. M3-M has 861 presentations, a final batch of 13, and so
877. The shortfalls are exactly 16-1=15 and 16-13=3.

That is the epoch-remainder flush working as intended in production: the remainder is its
own step rather than being rolled into the next epoch. Anyone checking exposure with a
flat step x accum product will conclude examples are missing when none are.

THE JOIN IS INTO THE ELIGIBLE LIST, WHICH IS NOT THE FILE ORDER
--------------------------------------------------------------
`example_id` is `task|paper_id|pair_uid|plan_id|rowN`, and `rowN` indexes the records
handed to the trainer: panel -> connectivity exclusion -> shared_episodes. The LAST step
REORDERS the rows. Joining against the panel in file order instead produces a join that
is wrong on essentially every row -- measured at 1,280 of 1,281 -- while still being
in range, so a bounds assertion does not catch it and every downstream count looks
plausible.

The script therefore rebuilds the eligible list with the production selection path and
ASSERTS the join against the id's own paper_id, pair_uid and plan_id. Those three fields
are carried in the id precisely so the join can be checked rather than trusted, and the
check is not optional: an unverified positional join silently reassigns every record.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Dict, List


def _rows(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _parse_id(eid: str) -> dict:
    parts = eid.split("|")
    if len(parts) != 5:
        raise ValueError("example_id has %d parts, expected 5: %r" % (len(parts), eid))
    task, paper, pair_uid, plan_id, rown = parts
    if not rown.startswith("row"):
        raise ValueError("final segment is not rowN: %r" % eid)
    return {"task": task, "paper_id": paper, "pair_uid": pair_uid,
            "plan_id": plan_id, "row": int(rown[3:])}


def exposure(ids: List[str], panel: List[dict], task: str) -> dict:
    """Distinct exposure over a list of consumed example ids."""
    parsed = [_parse_id(i) for i in ids]
    for p in parsed:
        if not (0 <= p["row"] < len(panel)):
            raise IndexError("row %d out of range for a %d-row panel; the log and the "
                             "panel are not the same population" % (p["row"], len(panel)))
    recs = [panel[p["row"]] for p in parsed]
    # ASSERT the join rather than trust it. The id carries paper_id, pair_uid and plan_id
    # so this is checkable; joining against the wrong row order is in-range and silent.
    bad = sum(1 for p, r in zip(parsed, recs)
              if r.get("paper_id") != p["paper_id"] or r.get("pair_uid") != p["pair_uid"]
              or r.get("plan_id") != p["plan_id"])
    if bad:
        raise AssertionError(
            "%d of %d ids do not match the row they joined to. The row order is wrong: "
            "rowN indexes the eligible list (panel -> exclusion -> shared_episodes), and "
            "shared_episodes REORDERS. Every per-record count would be fiction."
            % (bad, len(parsed)))

    # The prompt group is the task's INPUT identity. For M1/M2/M3-R that is
    # (parent, objective); for M3-M the prompt also carries the plan, so the plan is part
    # of its input identity and omitting it would merge prompts the model sees as distinct.
    def pgroup(r):
        base = (r.get("parent_smiles"), r.get("objective"))
        if task == "M3-M":
            return base + (r.get("hypothesis"), r.get("strategy"))
        return base

    axes = {
        "training_rows": [p["row"] for p in parsed],
        "parent_molecules": [r.get("parent_smiles") for r in recs],
        "products": [r.get("product") for r in recs],
        "parent_product_pairs": [(r.get("parent_smiles"), r.get("product")) for r in recs],
        "objectives": [r.get("objective") for r in recs],
        "hypotheses": [r.get("hypothesis") for r in recs],
        "strategies": [r.get("strategy") for r in recs],
        "hypothesis_strategy_pairs": [(r.get("hypothesis"), r.get("strategy")) for r in recs],
        "prompt_groups": [pgroup(r) for r in recs],
        "publications": [r.get("paper_id") for r in recs],
        "plans": [p["plan_id"] for p in parsed],
    }

    out: Dict[str, dict] = {}
    for name, vals in axes.items():
        c = Counter(vals)
        reps = Counter(c.values())
        out[name] = {
            "distinct": len(c),
            "total_presentations": len(vals),
            "mean_repetition": round(len(vals) / len(c), 3) if c else None,
            "max_repetition": max(c.values()) if c else None,
            "repetition_histogram": {str(k): v for k, v in sorted(reps.items())},
        }

    # Products never encountered from a prompt group the model DID see. This is the
    # coverage question that a distinct-product count cannot answer: a group can be
    # heavily sampled and still have most of its products unseen.
    seen_by_group: Dict[tuple, set] = {}
    for r in recs:
        seen_by_group.setdefault(pgroup(r), set()).add(r.get("product"))
    all_by_group: Dict[tuple, set] = {}
    for r in panel:
        all_by_group.setdefault(pgroup(r), set()).add(r.get("product"))
    unseen = {}
    for g, seen in seen_by_group.items():
        tot = all_by_group.get(g, set())
        unseen[len(tot - seen)] = unseen.get(len(tot - seen), 0) + 1
    out["products_unseen_per_visited_prompt_group"] = {
        "histogram_unseen_count_to_n_groups": {str(k): v for k, v in sorted(unseen.items())},
        "groups_visited": len(seen_by_group),
        "groups_in_panel": len(all_by_group),
        "groups_never_visited": len(all_by_group) - len(seen_by_group),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--arms", default="m1,m2,m3r,m3m")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    # The EXACT eligible list the run used, not the panel in file order.
    import argparse as _ap
    from sarsmith_model import cli as _cli
    _ns = _ap.Namespace(records=a.panel, monitor=None, tasks=['M1'],
                        arms=['M1', 'M2', 'M3-R', 'M3-M'], max_episodes=0,
                        exclude_disconnected=True, pocket_mode='none',
                        connectivity_json=None, seed=20261222, sampler='grouped',
                        n_records=0, hand_written=False)
    _recs, _eligible, _conn, _arms = _cli.resolve_training_selection(_ns)
    panel = [{'parent_smiles': r.get_field('parent_smiles'),
              'objective': r.get_field('objective'),
              'product': r.get_field('product'),
              'hypothesis': r.get_field('hypothesis'),
              'strategy': r.get_field('strategy'),
              'plan_id': r.get_field('plan_id'),
              'pair_uid': r.get_field('pair_uid'),
              'paper_id': r.paper_id} for r in _eligible]
    task_of = {"m1": "M1", "m2": "M2", "m3r": "M3-R", "m3m": "M3-M"}
    report: Dict[str, dict] = {"panel_rows": len(panel), "arms": {}}

    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        tl = os.path.join(a.logs_dir, "%s.train_log.jsonl" % arm)
        es = os.path.join(a.logs_dir, "%s.early_stopping.json" % arm)
        if not os.path.exists(tl):
            report["arms"][arm] = {"absent_because": "%s not present" % tl}
            continue
        rows = _rows(tl)
        task = task_of[arm]

        sel_step = None
        stopped_reason = None
        if os.path.exists(es):
            d = json.load(open(es, encoding="utf-8"))
            stopped_reason = d.get("stopped_reason")
            rt = d.get("restore_target") or ""
            base = os.path.basename(rt)
            if "step_" in base:
                sel_step = int(base.split("step_")[-1])

        by_step = {r["step"]: r.get("example_ids", []) for r in rows}
        last_step = max(by_step) if by_step else 0
        # THE BOUNDARY IS EXCLUSIVE, established from the console event order, not from
        # reading the loop. m1/console.log shows:
        #
        #     [step 26] loss=0.2422 ...
        #     [train] checkpoint at step 27 -> snapshot_best_step_000027
        #     [earlystop] step 27 epoch 0.50 monitor 0.2370 NEW MIN
        #     [step 27] loss=0.1354 ...
        #
        # `[step N]` is printed AFTER step N's update, so the snapshot named step 27 was
        # written before step 27's update and holds weights from steps 0..26 -- 27
        # updates, 432 examples. Step 27's own 16 ids were drawn afterwards and were
        # never seen by the selected weights. An inclusive slice overstates every arm by
        # one accumulation batch.
        upto_sel = [i for s in sorted(by_step) if sel_step is None or s < sel_step
                    for i in by_step[s]]
        upto_end = [i for s in sorted(by_step) for i in by_step[s]]

        report["arms"][arm] = {
            "task": task,
            "steps_logged": len(rows),
            "last_logged_step": last_step,
            "selected_step": sel_step,
            "stopped_reason": stopped_reason,
            "examples_consumed_to_selected": len(upto_sel),
            "examples_consumed_to_stop": len(upto_end),
            "at_selected_checkpoint": exposure(upto_sel, panel, task),
            "at_stopping_checkpoint": exposure(upto_end, panel, task),
        }
        e = report["arms"][arm]["at_selected_checkpoint"]
        print("  === %s (task %s, selected step %s of %s) ===" % (arm, task, sel_step, last_step))
        print("      consumed %d examples -> %d of %d distinct rows (%.1f%%)" % (
            len(upto_sel), e["training_rows"]["distinct"], len(panel),
            100.0 * e["training_rows"]["distinct"] / len(panel)))
        for k in ("parent_molecules", "products", "prompt_groups", "publications",
                  "hypothesis_strategy_pairs"):
            print("      %-26s %5d distinct  mean rep %.2f  max %d" % (
                k, e[k]["distinct"], e[k]["mean_repetition"], e[k]["max_repetition"]))
        g = e["products_unseen_per_visited_prompt_group"]
        print("      prompt groups visited %d of %d (never visited %d)" % (
            g["groups_visited"], g["groups_in_panel"], g["groups_never_visited"]))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
        print("  wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
