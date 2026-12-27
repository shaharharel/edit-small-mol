#!/usr/bin/env python3
"""Build the reasoning-intervention manifest over the frozen panel. PREPARES, never generates.

This script writes a manifest and nothing else. Running the arms it describes needs a GPU; the
manifest is the thing that can be reviewed, hash-pinned and costed first, and it is CPU-only.

WHAT A MANIFEST IS FOR. The question is whether a model USES the reasoning it is given or
generates from the parent molecule and ignores the text. An arm that ignores the text scores
identically under every intervention, so the signal is the DIFFERENCE between conditions on the
SAME query -- never the absolute score of any one condition. Every intervention is therefore
paired to its own control by query_id, and unpaired arms are dropped from the paired comparison
rather than compared against a different population.

THE UNIT ID IS THE QUERY, AND THAT IS DELIBERATE. `build_manifest` names its identifier
`episode_uid`; this driver passes the panel's `query_id` into it, because the frozen panel's unit
is the query and arms must pair back to it. Both of the builder's uses of that field survive the
substitution -- self-exclusion (`!= qid`) and the same-paper donor ban (`paper_id`) -- so the
donor rules still hold. Stated because silently repurposing a field is how a key mismatch becomes
a clean wrong answer.

TWO SUBSETS, FOR DIFFERENT REASONS, AND NEITHER IS A SORTED PREFIX. An earlier version of `--n`
computed a per-cell allocation and then discarded it, taking the first n ids in sorted order; a
sorted prefix is not stratified, and the docstring claiming otherwise was wrong. Both subsets now
preserve the frozen panel's own cells, recomputed through `freeze_reasoning_panel.cell_of` so
there is ONE definition of a cell:

  `--n K`                  cost control: K queries allocated across the SAME cells by largest
                           remainder, nested in the 100 and VERIFIED contained by membership.
  `--complete-paired-only` the only fully interpretable subset: the queries where ALL FOUR
                           interventions can be built. This selects on an INSTRUMENT property
                           (whether a deterministic paraphrase exists), never on an arm's output,
                           and it is declared here rather than discovered in the results.

NOTHING HERE INVENTS TEXT. Replacement hypotheses and objectives are real text from other
episodes, and `paraphrase` is a lexical rule. Where a field cannot be paraphrased the arm is
emitted as UNAVAILABLE with its reason, never as an unchanged copy of the control -- an
unparaphrased arm silently equal to its control would read as "the model was unmoved by
paraphrase", which is the finding the arm exists to test.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))

from sarsmith_eval.interventions.reasoning import (  # noqa: E402
    CONTROL, INTERVENTIONS, INTERVENTION_SEED, build_manifest, manifest_report, paired_arms)

_fspec = importlib.util.spec_from_file_location(
    "freeze_reasoning_panel",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "freeze_reasoning_panel.py"))
_frp = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(_frp)


class PrepError(RuntimeError):
    pass


def nested_subset(frozen: dict, panel: dict, exposure: dict, n: int) -> list:
    """A strict, STRATIFIED subset of the frozen panel: same cells, same within-cell ordering.

    Not a sorted prefix. The frozen manifest does not record each id's cell, so the cell is
    recomputed through `freeze_reasoning_panel.cell_of` -- the same function that built the panel,
    so a subset cannot drift from the stratification it claims to preserve.
    """
    ids = list(frozen["query_ids"])
    if n >= len(ids):
        return ids
    cells = collections.defaultdict(list)
    for q in ids:
        cells[_frp.cell_of(q, panel, exposure)].append(q)
    cells = {k: sorted(v, key=_frp._rank) for k, v in cells.items()}
    alloc = _frp.largest_remainder(cells, n)
    out = []
    for k in sorted(cells):
        out.extend(cells[k][:alloc[k]])
    return sorted(out)


def episodes_from_panel(panel: dict, query_ids) -> list:
    eps = []
    for q in query_ids:
        v = panel[q]
        r = v.get("reasoning") or {}
        if not v.get("paper_id"):
            raise PrepError(f"{q} carries no paper_id; the same-paper donor ban cannot be applied")
        if not v.get("parent_smiles"):
            raise PrepError(f"{q} carries no parent_smiles")
        eps.append({
            "episode_uid": q,            # the QUERY is the unit; see the module docstring
            "paper_id": v["paper_id"],
            "parent_smiles": v["parent_smiles"],
            "objective": v.get("objective"),
            "hypothesis": r.get("hypothesis"),
            "strategy": r.get("strategy"),
        })
    return eps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scoring-panel", required=True)
    ap.add_argument("--frozen-panel", required=True)
    ap.add_argument("--exposure", required=True,
                    help="reference-level exposure artifact, needed to recompute a query's cell")
    ap.add_argument("--n", type=int, default=0,
                    help="stratified nested subset size for a 'start small' run; 0 = all 100")
    ap.add_argument("--complete-paired-only", action="store_true",
                    help="keep only queries where ALL FOUR interventions can be built")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.scoring_panel))
    frozen = json.load(open(a.frozen_panel))
    if "query_ids" not in frozen:
        print(f"REFUSED: {a.frozen_panel} carries no 'query_ids'; keys present: "
              f"{sorted(frozen.keys())}", file=sys.stderr)
        return 3

    exposure = json.load(open(a.exposure))["per_query"]
    try:
        ids = nested_subset(frozen, panel, exposure, a.n) if a.n else list(frozen["query_ids"])
        missing = sorted(set(ids) - set(panel))
        if missing:
            raise PrepError(f"{len(missing)} frozen ids are absent from the scoring panel: "
                            f"{missing[:3]}")
        eps = episodes_from_panel(panel, ids)
        rows = build_manifest(eps, interventions=list(INTERVENTIONS))
        if a.complete_paired_only:
            full = set.intersection(*[
                {c.query_id for c, _ in paired_arms(rows, iv)}
                for iv in INTERVENTIONS if iv != CONTROL])
            if not full:
                raise PrepError("no query has a complete paired set, so there is nothing "
                                "interpretable to run")
            ids = sorted(full)
            # Rebuilt over the kept pool so every donor comes from a query that is itself in the
            # run. A donor drawn from a dropped query would make the manifest unreproducible from
            # its own contents.
            rows = build_manifest(episodes_from_panel(panel, ids),
                                  interventions=list(INTERVENTIONS))
    except PrepError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3

    # NESTING VERIFIED BY MEMBERSHIP, not inferred from how the subset was built.
    if not set(ids) <= set(frozen["query_ids"]):
        print("REFUSED: the subset is not contained in the frozen panel", file=sys.stderr)
        return 3

    avail = collections.Counter()
    unavail = collections.defaultdict(collections.Counter)
    for r in rows:
        if getattr(r, "unavailable_reason", None):
            unavail[r.intervention][r.unavailable_reason] += 1
        else:
            avail[r.intervention] += 1

    # paired_arms is PER INTERVENTION: a query is fully paired only if every non-control arm
    # pairs against its control. Reported per intervention AND as the complete-set count.
    paired = {iv: len(paired_arms(rows, iv)) for iv in INTERVENTIONS if iv != CONTROL}
    fully_paired = set.intersection(*[
        {c.query_id for c, _ in paired_arms(rows, iv)} for iv in INTERVENTIONS if iv != CONTROL
    ]) if len(INTERVENTIONS) > 1 else set()
    n_q = len(ids)
    out = {
        "manifest_id": f"E2Dev_REASONING_INTERVENTIONS_n{n_q}_v1",
        "prepared_only": True,
        "generation_required": True,
        "frozen_panel": {"path": a.frozen_panel, "panel_id": frozen.get("panel_id"),
                         "query_ids_sha256": frozen.get("query_ids_sha256")},
        "nested_in_frozen_panel": True,
        "n_queries": n_q,
        "subset_rule": ("complete_paired_only" if a.complete_paired_only
                        else (f"stratified_nested_n{a.n}" if a.n else "whole_frozen_panel")),
        "seed": INTERVENTION_SEED,
        "interventions": list(INTERVENTIONS),
        "arms_available_per_intervention": dict(sorted(avail.items())),
        "arms_unavailable_per_intervention": {k: dict(v) for k, v in sorted(unavail.items())},
        "n_arms_total": len(rows),
        "n_arms_generatable": sum(avail.values()),
        "queries_paired_per_intervention": paired,
        "queries_with_a_complete_paired_set": len(fully_paired),
        "paired_note": ("an intervention score is interpretable only as a difference from the "
                        "SAME query's control; queries without a complete set are dropped from "
                        "the paired comparison, never compared against a different population"),
        "arms": [
            {k: v for k, v in r.__dict__.items()} if hasattr(r, "__dict__") else r
            for r in rows],
    }
    out["arms_sha256"] = hashlib.sha256(
        json.dumps(out["arms"], sort_keys=True).encode()).hexdigest()

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")

    print(f"PREPARED {out['manifest_id']} -- NOT GENERATED")
    print(f"  queries {n_q}, arms {len(rows)}, generatable {out['n_arms_generatable']}")
    print(f"  arms_sha256 {out['arms_sha256'][:16]}")
    for iv in INTERVENTIONS:
        u = sum(unavail[iv].values())
        print(f"  {iv:24s} available {avail[iv]:4d}   unavailable {u:4d}")
        for reason, c in sorted(unavail[iv].items()):
            print(f"      {c:4d}  {reason}")
    print("  queries paired per intervention: " +
          ", ".join(f"{k} {v}" for k, v in sorted(paired.items())))
    print(f"  queries with a COMPLETE paired set (ALL four): "
          f"{out['queries_with_a_complete_paired_set']} of {n_q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
