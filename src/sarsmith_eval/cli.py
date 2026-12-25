"""Run the whole evaluation from prediction files, without editing any source.

    python -m src.covalentformer_eval.cli \\
        --predictions preds.jsonl --manifest manifest.json --out report/

Everything in the report is COMPUTED from the inputs. Nothing is supplied by this module as a
finished metric. An earlier dry run hardcoded the per-query hit columns to None and produced
"intervention effects" by subtracting a constant derived from the length of each condition's
name; the tables rendered and looked complete, which is exactly what made it dangerous. Those
were report fixtures wearing the shape of results.

The manifest (JSON) declares what was scheduled and what to score against:

    {
      "budget": 50,
      "source": "real" | "fixture",
      "primary_condition": "primary",
      "scheduled": {"method_a": 50, "method_b": 50},
      "queries": {"q1": {"parent_smiles": "CCO", "paper_id": "p1", "mode": "B", "split": "test"}},
      "pair_rows": [{"paper_id": "p1", "episode_uid": "e1",
                     "parent_key": "...", "product_key": "..."}],
      "series_members": {"s1": ["key", ...]},
      "paper_products": {"p1": ["key", ...]},

      # -- added 2026-12-24, all with behaviour-preserving defaults ------------------------
      "schedule": [{"query_id": "q1", "method_id": "method_a",
                    "condition_id": "primary", "seed": 1}],
      "unsupported": [{"method_id": "method_b", "condition_id": "h_a",
                       "reason": "no hypothesis channel"}],
      "seed_aggregation": "separate" | "pooled",
      "reference_paper_key": "paper_id",
      "reference_goal_key": null,
      "reference_episode_key": null,          # e.g. "episode_uid" -- isolate by design episode
      "reference_target_key": null,           # e.g. "target_id"   -- isolate by target context
      "merge_reference_papers": false,
      "allow_reference_merge": [],            # e.g. ["episode"] to aggregate at paper level
      "training_keys": ["canonical key", ...],
      "case_scores":  [ ... case EVIDENCE, see _case_rows_from_evidence ... ],
      "pocket_experiment": { ... pocket ARMS + per-arm candidates, see _pocket_from_evidence },
      "programmes":   [ ... programme CARDS + dated, MEASURED successors + candidates ... ],
      "mol1":         { ... Mol1 candidates (optionally with poses) + split declaration ... }
    }

Added 2026-12-24 for the eight independent v3-review findings, all with behaviour-preserving
defaults except where the previous behaviour was the defect:

* ``reference_episode_key`` / ``reference_target_key`` / ``allow_reference_merge`` -- reference
  isolation now covers episode and applicable target context, not publication alone. Keying is
  opt-in; DETECTION is not, so an accidental merge raises wherever the keys are left out.
* ``pocket_experiment`` replaces ``pocket_effects``. The old key is REFUSED: pocket effects and
  the falsification verdict are computed from the matched per-arm candidates, never asserted.
* programme references carry ``measurement``, steps carry ``baseline_measurement`` and cards carry
  a dated ``improvement_criterion``. A reference asserting its own ``successful``/``improvement``
  is refused. ``k_values``/``attempts_budget`` declare the prefix budgets, and every T4 rate is
  labelled with the K it was actually computed at.
* mol1 candidates may be objects carrying ``molblock`` (or ``molblock_file``, resolved relative
  to the manifest), ``anchor_sg_xyz`` and ``bond_declared``, so C3/C4 can be scored through this
  path at all. A bare SMILES still means no pose, and C3/C4 stay UNSCORED -- visibly.
* schedule cells may declare per-cell ``attempts``; reconciliation is per cell.

`source` is declared, never guessed: a report built on fixtures is stamped as such on every table
and in the banner. A caller who forgets to declare it gets an error rather than a result that
looks real.

THE SCORING POPULATION IS THE SCHEDULE, NOT THE RETURNED FILE. A method that emitted nothing for
a query it was scheduled for is scored there as a real zero and stays in the denominator. Only a
task a method CANNOT EXPRESS is held out, and only when the manifest declares it unsupported.
See ``_build_schedule`` and ``_unsupported_reason``.

NOTHING IN T3-T5 IS TAKEN FROM THE MANIFEST AS A FINISHED NUMBER. Those sections carry evidence --
candidate lists, programme cards, dated references, split declarations -- and this module
recomputes every reported figure from them with the ordinary scoring functions. A manifest that
supplies a derived score is REFUSED (``ManifestEvidenceError``) rather than preferred or quietly
ignored: see ``_refuse_derived``.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .molkey import mol_key
from .io.predictions import (
    assert_one_checkpoint_per_method, assert_single_checkpoint, attempts_for_query,
    load_predictions, reconcile, reconcile_cells,
    assert_unique_attempts,
)
from .interventions.cases import (
    CaseCard, fault_injection, paraphrase_drift, redirection_score, smarts_family,
    validate_predicates,
)
from .interventions.pocket import (
    COUNTERFACTUAL_POCKET, POCKET_OMITTED, POCKET_SEED, build_manifest as build_pocket_manifest,
    compute_pocket_effects, compute_pocket_panel, falsification_check, falsification_from_panel,
    manifest_report as pocket_manifest_report,
)
from .programs.historical import (
    PROTOCOL_CATEGORIES, PROTOCOL_CHRONOLOGICAL, PROTOCOL_RETROSPECTIVE, RECOVERY_CATEGORIES,
    RECOVERY_FUTURE, RECOVERY_IMPROVED, RECOVERY_UNKNOWN, assert_no_hindsight, build_steps,
    check_mol1_split, echo_rate, improvement_fold, score_step,
)
from .profiles import (
    FIXTURE as PROFILE_FIXTURE, PRODUCTION as PROFILE_PRODUCTION, PROFILE_NAMES,
    PRODUCTION_PROFILES, ProfileError, assert_single_ordered_stream, check_profile,
)
from .references.build import build_reference_sets, reference_query_id
from .report.tables import (
    FIXTURE, REAL, t0_per_query, t1_generation_quality, t2_literature_recovery,
    t3_interventions, t3a_reasoning, t3b_pocket, t4_historical_programmes, t5_mol1, write_report,
)
from .scoring.cascade import PROGRAM_CARDS, Verdict, run_cascade, summarise as summarise_cascade
from .scoring.maxtan import max_tan_at_k
from .scoring.metrics import (
    AttemptStream, parent_distance_summary, score_query,
)
from .stats.paired import compare_clustered, failure_accounting


class CliError(RuntimeError):
    pass


class ManifestEvidenceError(CliError, ValueError):
    """The manifest tried to supply a result instead of the evidence for one.

    Also a ``ValueError``: a finished score in an evidence field is an invalid value, and callers
    that know nothing about this module still refuse it correctly.
    """


class ScheduleError(CliError, ValueError):
    """The declared schedule and the returned predictions do not describe the same run."""


#: Status of one scheduled (query, method, condition, seed) cell.
SCORED = "scored"
MISSING = "missing"          # scheduled, nothing came back -> a real zero, kept in the denominator
UNSUPPORTED = "unsupported"  # the method cannot express this task -> held OUT of the denominator

#: The group a result row belongs to. An intervention is never a primary result.
PRIMARY = "primary"
INTERVENTION = "intervention"

#: Fields of an aggregate row that define its group. Nothing is ever pooled across these.
GROUP_FIELDS = ("method", "checkpoint", "mode", "split", "condition", "seed")


# ---------------------------------------------------------------------------------------------
# the scheduled population
# ---------------------------------------------------------------------------------------------
Cell = Tuple[str, str, str, int]            # (query_id, method_id, condition_id, seed)


def _build_schedule(preds, manifest: dict) -> List[Cell]:
    """Every (query, method, condition, seed) cell the run was supposed to produce.

    THE DENOMINATOR COMES FROM HERE, NEVER FROM THE PREDICTION FILE. Deriving the population from
    what came back is the oldest way to flatter a method: one that emitted nothing at all for a
    hard query simply disappeared from its own denominator, so two of two became one of one and a
    50% hit rate printed as 100%. The schedule is what was asked; the file is what arrived; the
    difference is a result.

    An explicit ``schedule`` is used as given. Otherwise the legacy ``scheduled`` totals are
    TRANSLATED, which is the migration the independent test file asks for: a method is taken to
    have been scheduled on every declared query, under each condition and seed it was actually
    run with. That reproduces the old population for a complete run and fixes it for an
    incomplete one, because a query a method skipped entirely is now a cell.

    The translation cannot invent conditions or seeds a method never ran, so a method that was
    genuinely meant to run an intervention it emitted nothing for must say so in ``schedule``.
    """
    queries = manifest.get("queries") or {}
    explicit = manifest.get("schedule")
    if explicit is not None:
        cells: List[Cell] = []
        for i, c in enumerate(explicit):
            missing = [f for f in ("query_id", "method_id", "condition_id", "seed")
                       if f not in c]
            if missing:
                raise ScheduleError(
                    f"schedule[{i}] is missing {missing}. A scheduled cell is only a denominator "
                    "if it says which query, method, condition and seed it stands for.")
            if c["query_id"] not in queries:
                raise ScheduleError(
                    f"schedule[{i}] names query {c['query_id']!r}, which the manifest does not "
                    "declare; it could never be scored against anything.")
            cells.append((str(c["query_id"]), str(c["method_id"]),
                          str(c["condition_id"]), int(c["seed"])))
        if not cells:
            raise ScheduleError("manifest declares an empty schedule: nothing to score")
        return sorted(set(cells))

    scheduled = manifest.get("scheduled") or {}
    primary = manifest.get("primary_condition")
    methods = sorted(set(scheduled) | {p.method_id for p in preds})
    all_seeds = sorted({p.seed for p in preds})
    cells = []
    for m in methods:
        conds = sorted({p.condition_id for p in preds if p.method_id == m})
        if not conds:
            if not primary:
                raise ScheduleError(
                    f"method {m!r} returned no predictions and the manifest declares neither a "
                    "'schedule' nor a 'primary_condition', so there is no way to say which cells "
                    "it was scheduled for. Declare the schedule explicitly.")
            conds = [primary]
        seeds = sorted({p.seed for p in preds if p.method_id == m}) or all_seeds
        if not seeds:
            raise ScheduleError(
                f"method {m!r} returned no predictions at all and no seed can be inferred. "
                "Declare the schedule explicitly so the missing cells keep their denominator.")
        for q in sorted(queries):
            for c in conds:
                for s in seeds:
                    cells.append((q, m, c, int(s)))
    if not cells:
        raise ScheduleError("nothing was scheduled: no methods and no predictions")
    return sorted(set(cells))


def _cell_budgets(manifest: dict, schedule: Sequence[Cell]) -> Dict[Cell, int]:
    """How many attempts EACH scheduled cell was given.

    Defaults to the manifest's global ``budget``; an explicit ``schedule`` entry may override it
    per cell with ``attempts``. Kept per cell because that is the unit the reconciliation needs:
    one global total cannot tell a cell that over-ran from a cell that came up short, and those
    two cancel exactly in a method-level comparison.
    """
    budget = int(manifest["budget"])
    override: Dict[Cell, int] = {}
    for c in manifest.get("schedule") or []:
        if c.get("attempts") is not None:
            cell = (str(c["query_id"]), str(c["method_id"]), str(c["condition_id"]),
                    int(c["seed"]))
            n = int(c["attempts"])
            if n < 1:
                raise ScheduleError(
                    f"schedule cell {cell} declares {n} attempts; a cell with no attempts is not "
                    "a denominator. Remove it from the schedule or give it a real budget.")
            override[cell] = n
    return {cell: override.get(cell, budget) for cell in schedule}


def _unsupported_reason(manifest: dict, qid: str, method: str, cond: str,
                        seed: int) -> Optional[str]:
    """Why this cell is unscoreable in principle, or None if it was simply expected.

    "Unsupported" and "missing" look identical in a prediction file -- both are an absence -- and
    collapsing them corrupts the result in whichever direction the collapse goes. Counting an
    unsupported task as a miss punishes a method for a question it was never able to be asked;
    dropping a miss as if unsupported hands it a smaller denominator. So the distinction is
    DECLARED, never inferred: a method that cannot express a task says so in the manifest, with a
    reason, and anything else absent is a failure to produce.

    An entry matches a cell when every field it names matches; fields it omits are wildcards.
    """
    for entry in manifest.get("unsupported") or []:
        if not entry.get("reason"):
            raise ManifestEvidenceError(
                f"unsupported entry {entry!r} gives no reason. Holding a task out of the "
                "denominator is a scientific claim about the method and must be stated.")
        if entry.get("method_id") not in (None, method):
            continue
        if entry.get("query_id") not in (None, qid):
            continue
        if entry.get("condition_id") not in (None, cond):
            continue
        if entry.get("seed") is not None and int(entry["seed"]) != seed:
            continue
        return str(entry["reason"])
    return None


#: Deprecated local copy of the key builder. ``references.build.reference_query_id`` is now the
#: single definition: when episode and target joined the key, a second implementation here would
#: have returned "no reference set" for every query -- which renders as 'unavailable', exactly
#: like a query that genuinely has none, so the join failure would have been invisible.
_reference_key = reference_query_id


def _seeds_for(preds, qid, method) -> List[int]:
    return sorted({p.seed for p in preds
                   if p.query_id == qid and p.method_id == method})


def score_everything(preds, manifest: dict, k: Optional[int] = None) -> dict:
    """Score every SCHEDULED (query, method, condition, seed) against real reference sets.

    ``k`` is the PREFIX this pass scores at, defaulting to the manifest's budget. It exists
    because the declared prefix grid used to be gated and never computed: ``k_values`` was handed
    to the profile check and to nothing else, so a manifest declaring 1, 10 and 50 produced one
    recovery result, at 50. The budget gate proved the schedule was *declared*; nothing proved
    recovery was *computed* at each K.

    Each pass rescores THE SAME prediction stream at a different cut. Nothing is generated: the
    attempts are already in the file, and ``AttemptStream.prefix(k)`` inside ``score_query`` does
    the cutting, which is why Hit@K is nested in K by construction rather than by assertion.
    """
    budget = manifest.get("budget")
    if not budget:
        raise CliError("manifest must declare 'budget': every rate here is budget-sensitive")
    k_used = int(k) if k else int(budget)
    queries = manifest.get("queries") or {}
    if not queries:
        raise CliError("manifest declares no queries")

    # Per METHOD, not per file: a multi-method run carries one checkpoint per method by
    # definition. Each row is stamped with ITS OWN method's checkpoint rather than with one value
    # for the whole file, so a row can never advertise a checkpoint that did not produce it.
    checkpoints = assert_one_checkpoint_per_method(preds)
    # Kept for the single-method case so accounting.json reads as before. None means the run spans
    # several methods on DIFFERENT checkpoints -- not that the checkpoint is unknown. The
    # authoritative field is "checkpoints", which is always written.
    distinct_cks = sorted({ck for ck in checkpoints.values() if ck is not None})
    checkpoint = distinct_cks[0] if len(distinct_cks) == 1 else None

    # Isolate reference sets by publication BY DEFAULT. Keyed by parent alone, one popular
    # starting material collapses several unrelated programmes into one query whose D is the
    # union, and a model is credited for recovering the other paper's answer. merge_papers=False
    # turns an accidental pooling into an error instead of a wider denominator; a caller who
    # genuinely wants paper-level aggregation asks for it with merge_reference_papers.
    paper_key = manifest.get("reference_paper_key", "paper_id")
    goal_key = manifest.get("reference_goal_key")
    # Episode and applicable target context complete the isolation. Publication alone left two
    # silent merges inside a single paper: several design episodes on one parent, and one parent
    # optimised against several targets. Keying is opt-in because the QUERY must be able to say
    # which episode and target it is; detection is NOT -- build_reference_sets raises on an
    # accidental pooling whether or not the dimension is keyed, so omitting the key cannot
    # quietly widen a denominator.
    episode_key = manifest.get("reference_episode_key")
    target_key = manifest.get("reference_target_key")
    merge = bool(manifest.get("merge_reference_papers", False))
    allow_merge = tuple(manifest.get("allow_reference_merge") or ())
    refs_by_query = build_reference_sets(manifest.get("pair_rows") or [],
                                         series_members=manifest.get("series_members"),
                                         paper_products=manifest.get("paper_products"),
                                         goal_key=goal_key, paper_key=paper_key,
                                         episode_key=episode_key, target_key=target_key,
                                         allow_merge=allow_merge,
                                         merge_papers=True if merge else False)
    for rs in refs_by_query.values():
        if not merge and not allow_merge:
            rs.assert_isolated()

    training_keys = manifest.get("training_keys")
    training_keys = set(training_keys) if training_keys is not None else None

    schedule = _build_schedule(preds, manifest)
    scheduled_set = set(schedule)

    # A prediction outside the schedule is NOT a bonus; it means the schedule and the run
    # disagree, and every denominator built from the schedule is then wrong. Refused loudly.
    delivered = {(p.query_id, p.method_id, p.condition_id, int(p.seed)) for p in preds}
    stray = sorted(delivered - scheduled_set)
    if stray:
        raise ScheduleError(
            f"{len(stray)} returned cells were never scheduled, e.g. {stray[:3]}. Either the "
            "schedule is incomplete or the run produced work nobody asked for; both make the "
            "reported denominators wrong. Declare them in 'schedule'.")

    per_query: List[dict] = []
    # method -> query -> score, for the paired statistics
    hit_by_method: Dict[str, Dict[str, Optional[float]]] = defaultdict(dict)
    primary_condition = manifest.get("primary_condition") or sorted(
        {c for (_, _, c, _) in schedule})[0]

    for (qid, method, cond, seed) in schedule:
        qmeta = queries[qid]
        parent = qmeta.get("parent_smiles")
        if not parent:
            raise CliError(f"query {qid}: manifest gives no parent_smiles")
        # build_reference_sets keys by parent_key (plus goal and paper), NOT by query_id. Looking
        # up by query_id silently returned None for every query, so every hit column rendered as
        # "unavailable" -- which looks like a missing reference set rather than a broken join.
        parent_key = mol_key(parent).key
        goal = qmeta.get(goal_key) if goal_key else None
        paper = qmeta.get(paper_key) if paper_key else None
        episode = qmeta.get(episode_key) if episode_key else None
        target = qmeta.get(target_key) if target_key else None
        if episode_key and episode is None:
            raise CliError(
                f"query {qid} does not declare {episode_key!r}, but reference sets are keyed by "
                "episode. A query that cannot say which design episode it is would be scored "
                "against an empty set, which prints as 'unavailable' rather than as a join "
                "failure.")
        if target_key and target is None:
            raise CliError(
                f"query {qid} does not declare {target_key!r}, but reference sets are keyed by "
                "applicable target context.")
        rs = refs_by_query.get(_reference_key(parent_key, goal, paper, episode, target))
        if rs is None and paper is not None:
            # The parent has references, but filed under another publication. Scoring the query
            # against nothing would print as "no reference set" -- indistinguishable from a query
            # that genuinely has none -- so the join failure is raised instead.
            others = sorted({r.paper_id for r in refs_by_query.values()
                             if r.parent_key == parent_key and r.paper_id is not None})
            if others:
                raise CliError(
                    f"query {qid} declares {paper_key}={paper!r} but its parent's reference rows "
                    f"are filed under {others}. One of the two is mislabelled; scoring the query "
                    "against an empty reference set would hide that as 'unavailable'.")
        if rs is None and goal is None and qmeta.get("goal_id"):
            rs = refs_by_query.get(
                _reference_key(parent_key, qmeta["goal_id"], paper, episode, target))
        levels = rs.as_dict() if rs is not None else {"D": set(), "E": None,
                                                      "S": None, "P": None}

        unsupported = _unsupported_reason(manifest, qid, method, cond, seed)
        attempts = attempts_for_query([p for p in preds if p.seed == seed],
                                      qid, method, condition_id=cond)
        if unsupported is not None:
            if attempts:
                raise ManifestEvidenceError(
                    f"cell ({qid}, {method}, {cond}, seed {seed}) is declared unsupported "
                    f"({unsupported!r}) but returned {len(attempts)} attempts. A task held out of "
                    "the denominator cannot also be a task the method answered.")
            per_query.append({
                "query_id": qid, "method": method,
                "checkpoint": checkpoints.get(method),
                "mode": qmeta.get("mode"), "split": qmeta.get("split"),
                "condition": cond, "seed": seed,
                "n_attempts": None, "n_unique": None, "uniqueness": None,
                "hit_D": None, "hit_E": None, "hit_S": None, "hit_P": None,
                "recall_D": None, "recall_E": None, "recall_S": None, "recall_P": None,
                "maxtan": None, "maxtan_na": True, "maxtan_failure": False,
                "validity": None, "non_parent_yield": None, "novelty": None, "diversity": None,
                "parent_distance_median": None, "parent_distance_iqr": None,
                "episode_only_hit": None, "series_only_hit": None, "paper_only_hit": None,
                "status": UNSUPPORTED, "status_reason": unsupported,
            })
            continue

        status = SCORED if attempts else MISSING
        stream = AttemptStream(qid, parent, attempts)
        sc = score_query(stream, levels, k_used, training_keys=training_keys)
        mt = max_tan_at_k(stream, sorted(levels.get("D") or set()), k_used)
        pd = parent_distance_summary(stream, k_used)
        per_query.append({
            "query_id": qid, "method": method,
            "checkpoint": checkpoints.get(method),
            "mode": qmeta.get("mode"), "split": qmeta.get("split"),
            "condition": cond, "seed": seed,
            "n_attempts": sc.n_attempts_read, "n_unique": len(sc.u_k),
            "hit_D": sc.hit.get("D"), "hit_E": sc.hit.get("E"),
            "hit_S": sc.hit.get("S"), "hit_P": sc.hit.get("P"),
            "recall_D": sc.recall.get("D"), "recall_E": sc.recall.get("E"),
            "recall_S": sc.recall.get("S"), "recall_P": sc.recall.get("P"),
            # MaxTanResult.value is None only when the reference set is EMPTY (NA).
            # An empty U_K scores 0.0 with failure=True -- a real zero, not an NA.
            "maxtan": mt.value,
            "maxtan_na": mt.na, "maxtan_failure": mt.failure,
            "validity": sc.validity, "non_parent_yield": sc.non_parent_yield,
            "uniqueness": sc.uniqueness, "novelty": sc.training_novelty,
            "diversity": sc.internal_diversity,
            # Parent-distance statistics travel with the per-query row so T1 can be the mean of
            # these values rather than an independent recomputation that nothing reconciles to.
            "parent_distance_median": pd.get("median_dist"),
            "parent_distance_iqr": pd.get("iqr_dist"),
            "parent_distance_dheavy": pd.get("median_abs_dheavy"),
            # Incremental hits come from the scorer, which returns None whenever
            # either level is unavailable. Defaulting them to False here would read
            # an unavailable level as "no hit there".
            "episode_only_hit": sc.episode_only_hit,
            "series_only_hit": sc.series_only_hit,
            "paper_only_hit": sc.paper_only_hit,
            "status": status,
            "status_reason": (None if status == SCORED
                              else "scheduled, nothing returned: scored as a real zero"),
        })
        # One seed and one condition feed the headline comparison, chosen by the manifest rather
        # than by whichever happened to score best. An intervention arm NEVER enters it.
        if cond == primary_condition and seed == min(
                _seeds_for(preds, qid, method) or [seed]):
            hit_by_method[method][qid] = sc.hit.get("D")

    methods = sorted({m for (_, m, _, _) in schedule})
    conditions = sorted({c for (_, _, c, _) in schedule})
    # "budget" is the K THIS PASS SCORED AT, so every rate downstream is labelled with the cut it
    # was computed over rather than with the schedule it was drawn from. They are the same number
    # on the primary pass, and the distinction is the whole point on a prefix pass.
    return {"per_query": per_query, "hit_by_method": dict(hit_by_method),
            "methods": methods, "conditions": conditions, "budget": k_used,
            "scheduled_budget": int(budget),
            "checkpoint": checkpoint, "checkpoints": checkpoints,
            "primary_condition": primary_condition,
            "schedule": [list(c) for c in schedule]}


# ---------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------
def _mean(vals):
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _median(vals):
    vals = [v for v in vals if v is not None]
    return median(vals) if vals else None


def _group_key(row: dict, pool_seeds: bool) -> tuple:
    return tuple(None if (f == "seed" and pool_seeds) else row.get(f) for f in GROUP_FIELDS)


def _grouped(scored: dict) -> List[Tuple[tuple, List[dict]]]:
    """Per-query rows grouped by method x checkpoint x mode x split x condition x seed.

    Every one of those axes changes what the number means. Pooling two modes, two splits or two
    conditions into one row produces an average of incomparable things that reads as a single
    measurement; pooling two checkpoints or two seeds reports one model's result under another's
    name. ``seed_aggregation="pooled"`` is the one axis a caller may collapse deliberately, and
    the row then carries the seeds it covers.
    """
    pool_seeds = scored.get("seed_aggregation") == "pooled"
    out: Dict[tuple, List[dict]] = defaultdict(list)
    for r in scored["per_query"]:
        out[_group_key(r, pool_seeds)].append(r)
    return sorted(out.items(), key=lambda kv: tuple(str(x) for x in kv[0]))


def _result_class(condition, primary_condition) -> str:
    return PRIMARY if condition == primary_condition else INTERVENTION


def _common(key: tuple, rows: List[dict], scored: dict) -> dict:
    g = dict(zip(GROUP_FIELDS, key))
    seeds = sorted({r.get("seed") for r in rows})
    return {
        "method": g["method"], "checkpoint": g["checkpoint"],
        "mode": g["mode"], "split": g["split"], "condition": g["condition"],
        "seed": g["seed"] if g["seed"] is not None else ",".join(str(s) for s in seeds),
        "result_class": _result_class(g["condition"], scored["primary_condition"]),
    }


def aggregate_t1(scored: dict) -> List[dict]:
    """T1 is the mean of the T0 rows in each group -- never an independent recomputation.

    The uniqueness, novelty and parent-distance columns used to be filled from a separate
    bookkeeping dict that carried only validity, yield and diversity, so uniqueness and novelty
    printed '--' while T0 held real per-query values, and the parent-distance column was
    hardcoded None. An aggregate that cannot be rebuilt from T0 by hand is not an aggregate of
    T0; it is a second, unreconciled measurement wearing T1's heading.
    """
    out = []
    for key, rows in _grouped(scored):
        counted = [r for r in rows if r["status"] != UNSUPPORTED]
        row = _common(key, rows, scored)
        row.update({
            "n_queries": len({r["query_id"] for r in counted}),
            "attempts": scored["budget"] * len(counted),
            "validity": _mean(r.get("validity") for r in counted),
            "uniqueness": _mean(r.get("uniqueness") for r in counted),
            "novelty": _mean(r.get("novelty") for r in counted),
            "non_parent_yield": _mean(r.get("non_parent_yield") for r in counted),
            "diversity": _mean(r.get("diversity") for r in counted),
            "parent_distance_median": _median(r.get("parent_distance_median")
                                              for r in counted),
            "parent_distance_q1": None,
            "parent_distance_q3": None,
        })
        out.append(row)
    return out


def aggregate_t2(scored: dict) -> List[dict]:
    """T2 per group, with the scheduled population as the denominator."""
    out = []
    for key, rows in _grouped(scored):
        counted = [r for r in rows if r["status"] != UNSUPPORTED]
        row = _common(key, rows, scored)
        row.update({
            "n": len({r["query_id"] for r in counted}),
            "n_missing": len({r["query_id"] for r in counted if r["status"] == MISSING}),
            "n_unsupported": len({r["query_id"] for r in rows
                                  if r["status"] == UNSUPPORTED}),
            "hit_D": _mean(r["hit_D"] for r in counted),
            "recall_D": _mean(r["recall_D"] for r in counted),
            "hit_E": _mean(r["hit_E"] for r in counted),
            "recall_E": _mean(r["recall_E"] for r in counted),
            "hit_S": _mean(r["hit_S"] for r in counted),
            "recall_S": _mean(r["recall_S"] for r in counted),
            "hit_P": _mean(r["hit_P"] for r in counted),
            "recall_P": _mean(r["recall_P"] for r in counted),
            "incremental_S": _mean(r["series_only_hit"] for r in counted),
            "incremental_P": _mean(r["paper_only_hit"] for r in counted),
            "maxtan": _mean(r["maxtan"] for r in counted),
        })
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------
# T3-T5: recomputed from evidence, never read from the manifest
# ---------------------------------------------------------------------------------------------
#: Fields that are RESULTS. If one of these appears in an evidence block the manifest is trying
#: to supply the answer instead of the material, and the run is refused.
DERIVED_CASE_FIELDS = frozenset({
    "score", "score_pp", "p_a_given_a", "p_a_given_b", "p_b_given_a", "p_b_given_b",
    "drift", "misguided_edit_frequency_change", "misguided_edit_frequency_under_a",
    "misguided_edit_frequency_under_bad", "redirection_pp", "matched_yield", "crossed_yield",
    "paraphrase_drift", "erroneous_edit_rise",
})
DERIVED_PROGRAMME_FIELDS = frozenset(
    {"best_recovered_improvement", "evidence_coverage", "comparable_evidence_coverage",
     "maxtan", "hit_rate", "echo_rate"}
    | {f"{cat}_{suffix}" for cat in RECOVERY_CATEGORIES
       for suffix in ("hits", "scored", "recall", "hit_rate")}
)
DERIVED_MOL1_FIELDS = frozenset({"c1", "c2", "c3", "c4", "distinct_c4", "unscored"})


def _refuse_derived(block: dict, forbidden: frozenset, what: str) -> None:
    """Refuse an evidence block that carries a finished result.

    Chosen over silently recomputing and ignoring the supplied number. Both options stop the
    manifest from overriding the evidence, but ignoring leaves the wrong number sitting in the
    manifest, where the next reader takes it for the result that was reported -- and leaves no
    trace that the pipeline was handed something it refused. An error names the field, so the
    manifest gets fixed instead of quietly disagreeing with the report built from it.
    """
    present = sorted(set(block) & forbidden)
    if present:
        raise ManifestEvidenceError(
            f"{what} supplies derived result field(s) {present}. T3-T5 are recomputed from "
            "evidence (candidates, programme cards, dated references) by the scoring functions; "
            "a manifest-provided score must never override the evidence it claims to summarise. "
            "Remove the field and supply the evidence it was computed from.")


def _family(spec: Optional[dict], what: str):
    if spec is None:
        return None
    for required in ("family_id", "smarts"):
        if not spec.get(required):
            raise ManifestEvidenceError(f"{what}: edit family needs {required!r}")
    return smarts_family(str(spec["family_id"]), str(spec.get("description") or ""),
                         str(spec["smarts"]))


def _case_rows_from_evidence(cases: Sequence[dict], profile: str = PROFILE_FIXTURE
                            ) -> Tuple[List[dict], List[dict]]:
    """Recompute the T3 case columns from candidate lists.

    Evidence per case: the card (parent, objective, both hypotheses, the mistaken premise, the
    paraphrase, both edit families, two reviewers) and the CANDIDATES generated under each
    condition. Everything reported is then produced by ``redirection_score``,
    ``paraphrase_drift`` and ``fault_injection`` -- the same functions a real run uses.

    ``explicit_abstentions`` and ``explicit_challenges`` stay inputs: they can only be read from
    the response text and are observations, not scores. ``plan_quality`` is a human rating, also
    an observation.
    """
    rows: List[dict] = []
    detail: List[dict] = []
    for i, c in enumerate(cases):
        what = f"case_scores[{i}] ({c.get('case_id', '?')})"
        _refuse_derived(c, DERIVED_CASE_FIELDS, what)
        cands = c.get("candidates")
        if not isinstance(cands, dict):
            raise ManifestEvidenceError(
                f"{what}: needs a 'candidates' map of condition -> generated SMILES. Without the "
                "candidates there is no evidence to recompute the redirection score from.")
        n = c.get("n_attempts_per_condition")
        if not n:
            raise ManifestEvidenceError(
                f"{what}: needs n_attempts_per_condition. It is the DENOMINATOR of every p(i|j); "
                "scoring over returned candidates alone rewards a model for declining to answer.")
        # T3a is the reasoning half of the interventions profile: 50 scheduled attempts per
        # condition and 3 MATCHED seeds. Its prefix is the schedule itself.
        assert_single_ordered_stream(c, what)
        _check_task_profile("interventions", int(n), [int(n)], c.get("seeds"), what, profile)
        card = CaseCard(
            case_id=str(c.get("case_id") or f"case_{i}"),
            parent_smiles=str(c["parent_smiles"]),
            objective=str(c.get("objective") or ""),
            h_a=str(c.get("h_a") or ""), h_b=c.get("h_b"), h_bad=c.get("h_bad"),
            paraphrase_a=c.get("paraphrase_a"),
            premise_changed=str(c.get("premise_changed") or ""),
            family_a=_family(c.get("family_a"), what),
            family_b=_family(c.get("family_b"), what),
            chemical_prediction=dict(c.get("chemical_prediction") or {}),
            independent_observables=list(c.get("independent_observables") or []),
            confounders=list(c.get("confounders") or []),
            rationale=str(c.get("rationale") or ""),
            series_id=c.get("series_id"),
            approved_by=list(c.get("approved_by") or []),
            qualitative_only=bool(c.get("qualitative_only", False)),
        )
        validation = validate_predicates(card)
        if not validation["discriminating"]:
            raise ManifestEvidenceError(
                f"{what}: the edit families do not discriminate ({validation['problems']}). A "
                "redirection score computed from non-discriminating families measures nothing; "
                "fix the card rather than reporting the number it would produce.")
        under_a = list(cands.get("h_a") or [])
        under_b = list(cands.get("h_b") or [])
        red = redirection_score(under_a, under_b, card, n_attempts=int(n))
        par = (paraphrase_drift(under_a, list(cands.get("paraphrase_a") or []), card,
                                n_attempts=int(n))
               if cands.get("paraphrase_a") is not None else None)
        fault = (fault_injection(under_a, list(cands.get("h_bad") or []), card,
                                 misguided_family=_family(c.get("misguided_family"), what),
                                 explicit_abstentions=int(c.get("explicit_abstentions") or 0),
                                 explicit_challenges=int(c.get("explicit_challenges") or 0),
                                 n_attempts=int(n))
                 if cands.get("h_bad") is not None else None)
        rows.append({
            "case_id": card.case_id,
            "n_attempts_per_condition": int(n),
            # The three denominators, named apart. A case card IS one query scored under several
            # conditions, so matched_queries is 1 by construction -- stated rather than implied,
            # because three seeds on one query is still an n of one query.
            "matched_queries": 1,
            "seeds": c.get("seeds"),
            "p_a_given_a": red.get("p_a_given_a"),
            "p_a_given_b": red.get("p_a_given_b"),
            "score_pp": red.get("score_pp"),
            "drift": (par or {}).get("drift"),
            "misguided_edit_frequency_change":
                (fault or {}).get("misguided_edit_frequency_change"),
            "explicit_challenges": (fault or {}).get("explicit_challenges"),
            "plan_quality": c.get("plan_quality"),
        })
        detail.append({"case_id": card.case_id, "predicate_validation": validation,
                       "redirection": red, "paraphrase": par, "fault_injection": fault})
    return rows, detail


#: Fields of a pocket EFFECT that are results. A manifest supplying any of them is supplying the
#: answer; the evidence is the per-arm candidate lists in ``pocket_experiment``.
DERIVED_POCKET_FIELDS = frozenset({
    "mean_a", "mean_b", "delta", "n_pairs", "effect", "verdict", "falsification",
})


def _pocket_from_evidence(manifest: dict, profile: str = PROFILE_FIXTURE
                          ) -> Tuple[List[dict], Optional[dict], Optional[dict]]:
    """Compute the pocket effects and the falsification verdict from the ARM PREDICTIONS.

    The old path was ``manifest.get("pocket_effects")`` handed straight to the report: the pocket
    rows, and with them the falsification verdict that governs whether any pocket claim may be
    believed, were numbers the manifest asserted. They are now computed here by
    ``interventions.pocket.compute_pocket_effects`` from the candidates each arm generated, scored
    against that query's own reference set by the ordinary MaxTan scorer, matched per query.

    MaxTan is the right scorer for this comparison and the wrong one for a hit: the pocket
    ablation on this corpus moved chemistry by about 0.013 Tanimoto against the true_b noise
    floor, far below any hit threshold, so a hit-based arm would report every condition as a flat
    zero. It is reported here as the nearest-neighbour diagnostic it is, and never decides a hit.
    """
    if manifest.get("pocket_effects") is not None:
        raise ManifestEvidenceError(
            "the manifest supplies 'pocket_effects'. Pocket effects are a RESULT: they are "
            "computed from the matched per-arm predictions by interventions.pocket."
            "compute_pocket_effects, and the falsification verdict that decides whether any "
            "pocket-conditioned gain may be believed is computed from those effects. A "
            "precomputed summary cannot be checked against anything and must not override the "
            "evidence. Supply 'pocket_experiment' with the arm candidates instead.")
    exp = manifest.get("pocket_experiment")
    if not exp:
        return [], None, None
    if not isinstance(exp, dict):
        raise ManifestEvidenceError("pocket_experiment must be an object")
    _refuse_derived(exp, DERIVED_POCKET_FIELDS, "pocket_experiment")
    queries = list(exp.get("queries") or [])
    if not queries:
        raise ManifestEvidenceError(
            "pocket_experiment declares no queries: the subset is FIXED and recorded, and an "
            "empty subset cannot be the subset that was chosen.")
    budget = exp.get("budget")
    if not budget:
        raise ManifestEvidenceError(
            "pocket_experiment must declare 'budget': every arm score is budget-sensitive.")
    cands = {str(k): list(v or []) for k, v in (exp.get("candidates") or {}).items()}
    ref_keys = {str(k): sorted({str(x) for x in (v or [])})
                for k, v in (exp.get("reference_keys") or {}).items()}
    rows = build_pocket_manifest(queries, seed=int(exp.get("seed") or POCKET_SEED))

    def score_fn(query_id, parent_smiles, candidates):
        refs = ref_keys.get(str(query_id))
        if not refs:
            # No reference set for this query: unscoreable, and reported as such. A zero here
            # would be a measured "nothing recovered" for a query with nothing to recover.
            return None
        mt = max_tan_at_k(AttemptStream(str(query_id), parent_smiles, list(candidates)),
                          refs, int(budget))
        return None if mt.na else mt.value

    # SECONDARY: MaxTan, kept because it is the scorer v4 used and a reader needs the continuity,
    # demoted because it cannot see the direction of an edit.
    effects = compute_pocket_effects(rows, cands, score_fn)

    # PRIMARY: the directional edit panel. Its denominator is the SCHEDULED attempt budget, which
    # the manifest must declare: `budget` above is the MaxTan prefix K and is a different number.
    # Inferring one from the other would silently rescale every per-attempt rate in the panel.
    sched = exp.get("scheduled_attempts")
    if not sched:
        raise ManifestEvidenceError(
            "pocket_experiment must declare 'scheduled_attempts': the primary pocket measure is "
            "appropriate unique directional edits per SCHEDULED attempt, and the schedule is its "
            "denominator. It is NOT the same number as 'budget' (the MaxTan prefix K), and "
            "defaulting one to the other would rescale every rate in the panel.")
    assert_single_ordered_stream(exp, "pocket_experiment")
    _check_task_profile("interventions", int(sched), [int(budget)], exp.get("seeds"),
                        "pocket_experiment", profile)
    panel = compute_pocket_panel(rows, cands, queries, int(sched))
    panel["seeds"] = exp.get("seeds")
    by_contrast = {c["contrast"]: c for c in panel["contrasts"]}

    # The falsification verdict now rests on the DIRECTIONAL panel, with the MaxTan verdict kept
    # beside it. v4 computed it from two MaxTan deltas about 0.013 Tc apart, i.e. from a scorer
    # too blunt to answer the question it was deciding.
    redirect = by_contrast.get("counterfactual_redirection", {})
    absent = by_contrast.get("consensus_versus_absent_gain", {})
    fals = falsification_from_panel(redirect, absent)
    by_cond = {e["condition"]: e for e in effects}
    fals_maxtan = falsification_check(
        (by_cond.get(COUNTERFACTUAL_POCKET) or {}).get("delta"),
        (by_cond.get(POCKET_OMITTED) or {}).get("delta"))
    detail = {
        "manifest": [r.as_row() for r in rows],
        "availability": pocket_manifest_report(rows),
        "panel": panel,
        "maxtan_effects_secondary": effects,
        "falsification": fals,
        "falsification_maxtan_secondary": fals_maxtan,
        "primary_scorer": (f"appropriate unique directional edits per scheduled attempt "
                           f"(schedule = {int(sched)})"),
        "secondary_scorer": f"MaxTan@{int(budget)} against each query's own reference set",
    }
    return effects, detail, panel


def _check_task_profile(experiment: str, attempts, prefixes, seeds, what: str,
                        profile: str) -> None:
    """Hold ONE task's schedule to its production profile, the way T4 already is.

    WHY THIS EXISTS AS A SHARED FUNCTION. v5 wired ``check_profile`` into exactly two places --
    the programme prefix budgets (T4) and the pocket block (T3b) -- and the gate was reached only
    through them. A manifest declaring ``source: "real"`` and ``profile: "production"`` with the
    other blocks removed therefore had its literature, reasoning and Mol1 schedules accepted at
    fixture size: five-attempt T1/T2, a single-seed five-attempt case, a five-candidate Mol1. The
    refusal path was correct and worked; it simply was not connected to four of the five tasks.
    Routing every task through one function is what stops the next task from being added without
    one.

    The gate keys on the declared PROFILE, never on the size of the run: "enforce these in
    production profiles while allowing small deterministic fixtures" means a three-attempt fixture
    stays legal under ``profile: "fixture"`` and the same three attempts are refused under
    ``profile: "production"``. Nesting and achievability are checked under both, because they are
    properties of what a prefix means.
    """
    try:
        check_profile(experiment, attempts, prefixes, seeds=seeds, profile=profile)
    except ProfileError as exc:
        raise ManifestEvidenceError(f"{what}: {exc}") from exc


def _prefix_budgets(prog: dict, steps, what: str, profile: str = PROFILE_FIXTURE
                    ) -> List[int]:
    """The prefix budgets K this programme is reported at, validated against its schedule.

    A metric labelled @K must be computed at that K. T4 previously hardcoded ``_at_100`` in its
    column names whatever ``k`` the card declared, so a programme scored over a prefix of 2
    printed under ``improved_hit_at_100``: a false label, and the one number a reader cannot check
    because the table states a budget the run never had.

    Two rules, both enforced here:

    * **K must be achievable.** A K above the scheduled attempt budget can never be reached, so
      the label would promise a prefix that does not exist. Refused, not truncated: truncating
      silently relabels the result at a different K from the one requested.
    * **K is nested.** Several budgets are supported (``k_values``) and each is a prefix of the
      same attempt list, so Hit@K cannot fall as K grows and the rows are comparable.

    The scheduled budget is ``attempts_budget`` when declared; otherwise the longest candidate
    list, which is the only thing the evidence itself can attest to.
    """
    declared = prog.get("attempts_budget")
    longest = max((len(list(s.get("generated") or [])) for s in prog.get("steps") or []),
                  default=0)
    budget = int(declared) if declared else longest
    ks = prog.get("k_values")
    if ks is None:
        ks = [prog["k"]] if prog.get("k") else ([budget] if budget else [])
    ks = [int(k) for k in ks]
    if not ks:
        raise ManifestEvidenceError(
            f"{what}: no prefix budget could be determined. Declare 'k' or 'k_values' (and "
            "'attempts_budget' when the schedule is larger than what came back): every hit and "
            "recall in T4 is budget-sensitive and a table without K compares to nothing.")
    # THE GRID NOW EXISTS. v4 could only check nesting and achievability because no approved
    # prefix grid was documented anywhere; the 2026-12-24 ruling supplies it, and
    # profiles.check_profile holds a production run to it exactly while leaving fixtures free.
    # Which profile applies follows the protocol unless the card names one.
    default_experiment = ("fgfr4_pilot"
                          if str(prog.get("protocol") or "") == PROTOCOL_RETROSPECTIVE
                          else "historical")
    experiment = str(prog.get("profile_experiment") or default_experiment)
    if experiment not in PRODUCTION_PROFILES:
        raise ManifestEvidenceError(
            f"{what}: profile_experiment {experiment!r} is not profiled; known: "
            f"{sorted(PRODUCTION_PROFILES)}")
    for st in prog.get("steps") or []:
        assert_single_ordered_stream(st, f"{what} step {st.get('step_id')!r}")
    _check_task_profile(experiment, budget or None, ks, prog.get("seeds"), what, profile)
    return sorted(set(ks))


def _programme_rows_from_evidence(programmes: Sequence[dict],
                                  profile: str = PROFILE_FIXTURE
                                  ) -> Tuple[List[dict], List[dict]]:
    """Recompute T4 from programme cards and the candidates generated at each step.

    FOUR INDEPENDENT CATEGORIES, not two arms with one of them renamed. Each step is scored
    against separate, independently-built reference sets:

      ``known``        already published at the cutoff -- recovery of the known;
      ``future``       published after it -- chronological eligibility, and nothing more;
      ``improved``     future AND comparable experimental evidence meets the frozen criterion;
      ``unsuccessful`` future AND comparable evidence fails it;
      ``unknown``      future, and the evidence does not settle it.

    The previous version scored two arms and printed the later-publication arm under the heading
    ``improved``, which asserted that a compound published afterwards was a better compound. It is
    not: programmes publish their failures too. Improvement now requires a measurement on the
    successor, a baseline measurement on the step, the same endpoint, the same assay context, and
    a criterion carrying the date it was prespecified on -- and where any of that is missing the
    outcome is reported as unknown and stays there. Unknown is never redistributed into either
    outcome arm to make the categories tidy.

    Echoes are excluded from hits by ``score_step`` and reported beside them.
    """
    rows: List[dict] = []
    detail: List[dict] = []
    for i, prog in enumerate(programmes):
        what = f"programmes[{i}] ({prog.get('programme', '?')})"
        _refuse_derived(prog, DERIVED_PROGRAMME_FIELDS, what)
        if not prog.get("steps"):
            raise ManifestEvidenceError(f"{what}: a programme card needs 'steps'")
        generated = {str(s["step_id"]): list(s.get("generated") or [])
                     for s in prog["steps"] if s.get("step_id")}
        steps = build_steps(prog)
        ks = _prefix_budgets(prog, steps, what, profile=profile)
        criterion = steps[0].improvement_criterion if steps else None

        # ONE PROTOCOL PER PROGRAMME ROW. The categories differ between the two protocols, so a
        # programme whose steps disagreed would produce a row whose columns mean different things
        # on different steps -- and the chronological ones would be summed over steps that have no
        # chronology.
        protocols = sorted({st.protocol for st in steps})
        if len(protocols) > 1:
            raise ManifestEvidenceError(
                f"{what}: steps declare more than one protocol ({protocols}). Chronological "
                f"replay and retrospective recovery report different categories and cannot share "
                f"a row; split them into separate programme entries.")
        protocol = protocols[0] if protocols else PROTOCOL_CHRONOLOGICAL
        cats_here = PROTOCOL_CATEGORIES[protocol]

        step_detail = []
        for st in steps:
            d = {"step_id": st.step_id, "protocol": st.protocol,
                 "outcomes": st.outcome_reasons(),
                 "n_support_excluded": len(st.support_references()),
                 "support_identity_conflicts": [r.get("smiles")
                                                for r in st.support_conflicts()]}
            if st.protocol == PROTOCOL_CHRONOLOGICAL:
                d["as_of"] = str(st.as_of)
            step_detail.append(d)

        for k in ks:
            per_cat_scores: Dict[str, list] = {c: [] for c in cats_here}
            per_cat_recall: Dict[str, list] = {c: [] for c in cats_here}
            per_cat_n = {c: 0 for c in cats_here}
            maxtans: List[float] = []
            folds: List[float] = []
            n_refs = n_dated = n_comparable = n_support = n_conflict = 0
            for step in steps:
                gen = generated.get(step.step_id, [])
                stream = AttemptStream(step.step_id, step.parent_smiles, gen)
                cats = step.categorised_references()
                for cat in cats_here:
                    refs = cats[cat]
                    per_cat_n[cat] += len(refs)
                    per_cat_scores[cat].append(score_step(step, gen, k=k, mode=cat))
                    keys = {mol_key(str(r["smiles"])).key for r in refs if r.get("smiles")}
                    keys.discard(None)
                    if not keys:
                        continue
                    sc = score_query(stream, {"D": keys}, k)
                    per_cat_recall[cat].append(sc.recall["D"])
                    maxtan_cat = (RECOVERY_FUTURE if protocol == PROTOCOL_CHRONOLOGICAL
                                  else RECOVERY_UNKNOWN)
                    if cat == maxtan_cat and protocol == PROTOCOL_CHRONOLOGICAL:
                        mt = max_tan_at_k(stream, sorted(keys), k)
                        if not mt.na:
                            maxtans.append(mt.value)
                    if cat == RECOVERY_IMPROVED:
                        # The magnitude reported is the best improvement actually RECOVERED,
                        # measured from the evidence -- never a figure supplied on the card.
                        recovered = set(sc.u_k) & keys
                        for r in refs:
                            if mol_key(str(r.get("smiles") or "")).key in recovered:
                                f = improvement_fold(r, step.baseline_measurement, criterion)
                                if f is not None:
                                    folds.append(f)
                if protocol == PROTOCOL_RETROSPECTIVE:
                    rkeys = {mol_key(str(r["smiles"])).key
                             for r in step.recovery_references() if r.get("smiles")}
                    rkeys.discard(None)
                    if rkeys:
                        mt = max_tan_at_k(stream, sorted(rkeys), k)
                        if not mt.na:
                            maxtans.append(mt.value)

                n_support += len(step.support_references())
                # A record whose MOLECULE is support elsewhere in the task. Counted, because the
                # exclusion is silent otherwise and a reader cannot tell a card that holds one
                # compound under two measurement records from a card with a duplication bug.
                n_conflict += len(step.support_conflicts())
                for r in step.recovery_references():
                    n_refs += 1
                    if r.get("published") and r.get("smiles"):
                        n_dated += 1
                    if isinstance(r.get("measurement"), dict) and step.baseline_measurement:
                        n_comparable += 1

            def _hits(scores):
                scored_ = [s for s in scores if s.hit is not None]
                return sum(1 for s in scored_ if s.hit), len(scored_)

            row = {
                "programme": prog.get("programme"),
                "method": prog.get("method"),
                "k": k,
                "protocol": protocol,
                "n_support_excluded": n_support,
                "n_support_identity_conflicts": n_conflict,
                "improvement_criterion": (
                    f"{criterion.endpoint} {criterion.direction} "
                    f">={criterion.min_fold_change}x, prespecified {criterion.prespecified_on}"
                    if criterion else None),
                # Dated-reference coverage is a CHRONOLOGICAL diagnostic. Under the
                # retrospective protocol no date is read, so it is reported as '--' rather than as
                # 0.000: a measured zero here would say "none of these references is dated", which
                # invites a reader to treat the absence of dates as a data defect in a protocol
                # that never wanted them.
                "evidence_coverage": (((n_dated / n_refs) if n_refs else None)
                                      if protocol == PROTOCOL_CHRONOLOGICAL else None),
                "comparable_evidence_coverage": (n_comparable / n_refs) if n_refs else None,
                "best_recovered_improvement": max(folds) if folds else None,
                "maxtan": _mean(maxtans),
            }
            for cat in cats_here:
                h, s_ = _hits(per_cat_scores[cat])
                row[f"n_{cat}"] = per_cat_n[cat]
                row[f"{cat}_hits"] = h
                row[f"{cat}_scored"] = s_
                row[f"{cat}_recall"] = _mean(per_cat_recall[cat])
            rows.append(row)

            echo_pop = (per_cat_scores[RECOVERY_FUTURE]
                        if protocol == PROTOCOL_CHRONOLOGICAL
                        else per_cat_scores[RECOVERY_UNKNOWN])
            detail.append({
                "programme": prog.get("programme"), "k": k, "protocol": protocol,
                "improvement_criterion": (criterion.as_dict() if criterion else None),
                **{cat: [s.as_row() for s in per_cat_scores[cat]] for cat in cats_here},
                "echo_rate": echo_rate(echo_pop),
                "withheld_from_inputs": assert_no_hindsight(steps),
                "n_support_excluded_from_references": n_support,
                "n_support_identity_conflicts": n_conflict,
                "support_keys": sorted(steps[0].task_support_keys) if steps else [],
                "steps": step_detail,
            })
    return rows, detail


#: Keys a mol1 candidate object may carry. Anything else is refused rather than ignored: a
#: misspelt pose field would silently leave C3/C4 unscored, which is exactly the failure mode
#: being fixed, and an unscored column looks like an honest absence.
MOL1_CANDIDATE_FIELDS = frozenset({
    "smiles", "candidate_id", "molblock", "molblock_file", "sdf_file",
    "anchor_sg_xyz", "bond_declared",
})


def _load_pose(cand: dict, base_dir: str, what: str):
    """(mol3d, sg_pos, bond_declared) for one candidate, or (None, None, None) with no pose.

    THE POINT OF THIS FUNCTION. ``run_cascade`` takes ``mol3d``, ``sg_pos`` and ``bond_declared``
    and the CLI never passed any of them, so C3 and C4 came back UNSCORED for every candidate on
    every run through this path. The report then printed '--' in both columns, which reads as "no
    pose was available" -- a statement about the evidence -- when it was in fact a statement about
    the plumbing. No amount of real pose evidence could have changed it.

    A genuinely absent pose is still UNSCORED, and must stay visibly so: that distinction is the
    reason the column exists. What changes is that a pose which IS supplied now arrives.
    """
    unknown = sorted(set(cand) - MOL1_CANDIDATE_FIELDS)
    if unknown:
        raise ManifestEvidenceError(
            f"{what}: unknown candidate field(s) {unknown}. Pose fields are "
            f"{sorted(MOL1_CANDIDATE_FIELDS)}; a misspelt one would leave C3/C4 unscored and the "
            "report would show that as missing evidence rather than as a typo.")
    block = cand.get("molblock")
    if not block:
        for key in ("molblock_file", "sdf_file"):
            if cand.get(key):
                path = str(cand[key])
                if not os.path.isabs(path):
                    path = os.path.join(base_dir, path)
                if not os.path.exists(path):
                    raise ManifestEvidenceError(
                        f"{what}: pose file {cand[key]!r} does not exist (looked in "
                        f"{base_dir!r}). A missing file must not be read as a missing pose.")
                with open(path) as fh:
                    block = fh.read()
                break
    sg = cand.get("anchor_sg_xyz")
    if block and sg is None:
        raise ManifestEvidenceError(
            f"{what}: a pose was supplied with no anchor_sg_xyz. Geometry is measured from the "
            "electrophilic carbon TO the anchor sulfur; without the anchor coordinate the pose "
            "cannot be scored, and silently dropping it would report a supplied pose as absent.")
    if sg is not None and not block:
        raise ManifestEvidenceError(
            f"{what}: an anchor coordinate was supplied with no pose to measure from.")
    if block is None:
        return None, None, None
    mol3d = Chem.MolFromMolBlock(block, removeHs=False)
    if mol3d is None or mol3d.GetNumConformers() == 0:
        raise ManifestEvidenceError(
            f"{what}: the supplied pose does not parse as a 3D molblock. An unparseable pose is a "
            "broken artifact, not an absent one, and must not be scored as 'no pose'.")
    try:
        sg_pos = np.asarray([float(x) for x in sg], dtype=float)
    except (TypeError, ValueError):
        raise ManifestEvidenceError(f"{what}: anchor_sg_xyz is not three numbers: {sg!r}")
    if sg_pos.shape != (3,):
        raise ManifestEvidenceError(f"{what}: anchor_sg_xyz must be [x, y, z], got {sg!r}")
    declared = cand.get("bond_declared")
    return mol3d, sg_pos, (None if declared is None else bool(declared))


#: The three dispositions a scored candidate can end in, and they PARTITION the stream.
#:
#: This is the distinction that slicing is most likely to destroy, and it is destroyed in a
#: flattering direction: a candidate that was never scored is not a candidate that failed, and a
#: per-prefix denominator that merges the two reports a pass rate about a population that does not
#: exist. ``run_cascade`` stops at the first FAIL and never reaches C4 after one, so no candidate
#: can be both, and every candidate is exactly one of the three -- asserted per prefix row.
QUALIFIED, FAILED, UNSCORED_D = "qualified", "failed", "unscored"


def _disposition(r) -> str:
    if r.verdict("C4") is Verdict.PASS:
        return QUALIFIED
    if any(r.verdict(s) is Verdict.FAIL for s in ("C1", "C2", "C3", "C4")):
        return FAILED
    return UNSCORED_D


def _cand_smiles(c) -> str:
    return str(c if isinstance(c, str) else (c.get("smiles") or ""))


def _mol1_prefix_row(method: object, k: int, results: Sequence, cands: Sequence,
                     parent: Optional[str]) -> dict:
    """One T5 row at one prefix, cut from the ONE ordered candidate stream.

    THE SLICE GOES THROUGH ``AttemptStream.prefix(k)`` and nowhere else. That is the same single
    mechanism T1/T2 and T3b cut with (MANIFEST.md §13), and routing T5 through it is the point:
    a second slicing path would be a second thing to keep in step, and the guarantee §13 makes is
    that there is only one.

    Nothing here generates, docks or cofolds. Every prefix is a view of candidates that were
    already produced and already scored; ``results`` is positionally aligned with ``cands``.
    """
    stream = AttemptStream(str(method), parent or "", [_cand_smiles(c) for c in cands])
    taken = len(stream.prefix(int(k)))
    sl = list(results[:taken])
    summ = summarise_cascade(sl)
    disp = [_disposition(r) for r in sl]
    # Distinct on CANONICAL identity, exactly as the whole-stream row counts it: the same molecule
    # drawn two ways is one proposal at every prefix, or a generator that varies its encoding
    # could make the count climb across K without proposing anything new.
    c4_keys = {mol_key(r.candidate).key for r in sl if r.verdict("C4") is Verdict.PASS}
    c4_keys.discard(None)
    return {
        "method": method,
        "k": int(k),
        "n_attempts": taken,
        # A K above what the method delivered is reported over what it delivered, and SAYS SO.
        # Silently reporting 5 of 8 as "@8" would state a budget this stream never reached.
        "n_delivered_short_of_k": taken < int(k),
        "n_qualified": disp.count(QUALIFIED),
        "n_failed": disp.count(FAILED),
        "n_unscored": disp.count(UNSCORED_D),
        "distinct_c4": len(c4_keys),
        "c1": summ["C1_pass_rate"],
        "c2": summ["C2_conditional"],
        "c3": summ["C3_conditional"],
        "c4": summ["C4_conditional"],
        # The three unscored REASONS, per prefix. Missing evidence, uncreditable evidence and
        # misattributed evidence are different findings about a run at every budget.
        "unscored_no_pose": summ["n_unscored_no_pose"],
        "unscored_imposed_bond": summ["n_unscored_imposed_bond"],
        "unscored_pose_mismatch": summ["n_unscored_pose_mismatch"],
        "pose_adduct": summ["n_pose_adduct"],
        "pose_coverage": summ["pose_coverage"],
    }


def _mol1_rows_from_evidence(mol1: object, base_dir: str = ".",
                             profile: str = PROFILE_FIXTURE
                             ) -> Tuple[List[dict], List[dict], List[dict]]:
    """Recompute T5 from the Mol1 candidate structures through the C1-C4 cascade.

    The split declaration is checked first: the retracted 0.469 MAE came from one-leg pair
    leakage, so an undeclared split refuses to score at all. Without poses C3 and C4 are
    UNSCORED, never failed, and the unscored count travels with the row.

    Returns (whole_stream_rows, prefix_rows, detail). The whole-stream row is PRESERVED: the full
    1,024-attempt summary is the headline T5 result and the per-prefix rows are reported beside
    it, never in place of it.
    """
    if mol1 in (None, [], {}):
        return [], [], []
    if not isinstance(mol1, dict):
        raise ManifestEvidenceError(
            "mol1 must be an object carrying the split declaration and the candidates per "
            "method. A bare list of finished c1-c4 figures is a result, not evidence.")
    check_mol1_split(dict(mol1.get("split") or {}))

    # T5 carries its own schedule: 1024 attempts with seven nested prefixes. It is declared on the
    # mol1 block rather than inferred from the candidate lists, because the number of candidates
    # that came back is what the method DELIVERED and the budget is what it was ASKED for -- the
    # whole reason the schedule is never read off the prediction file.
    sched = mol1.get("scheduled_attempts")
    ks = mol1.get("k_values")
    if ks is None:
        ks = [int(sched)] if sched else []
    assert_single_ordered_stream(mol1, "mol1")
    if profile == PROFILE_PRODUCTION and not sched:
        raise ManifestEvidenceError(
            "mol1 must declare 'scheduled_attempts' under the production profile: T5 is scored "
            "over a 1024-attempt budget and a Mol1 block that does not state its schedule has no "
            "denominator. Without it the CLI accepted a five-candidate Mol1 as a production "
            "result.")
    if sched:
        _check_task_profile("mol1_zap70", int(sched), [int(k) for k in ks],
                            mol1.get("seeds"), "mol1", profile)
        for i, m in enumerate(mol1.get("methods") or []):
            got = len(list(m.get("candidates") or []))
            if got > int(sched):
                raise ManifestEvidenceError(
                    f"mol1.methods[{i}] ({m.get('method', '?')}) returned {got} candidates against "
                    f"a declared schedule of {sched}. An attempt beyond the budget is not a "
                    f"delivery; counted in, it would make a short method read as complete.")
    card_name = str(mol1.get("programme_card") or "ZAP70")
    if card_name not in PROGRAM_CARDS:
        raise ManifestEvidenceError(
            f"mol1 names programme card {card_name!r}; known cards: {sorted(PROGRAM_CARDS)}")
    card = PROGRAM_CARDS[card_name]
    rows: List[dict] = []
    prefix_rows: List[dict] = []
    detail: List[dict] = []
    for i, m in enumerate(mol1.get("methods") or []):
        what = f"mol1.methods[{i}] ({m.get('method', '?')})"
        _refuse_derived(m, DERIVED_MOL1_FIELDS, what)
        cands = list(m.get("candidates") or [])
        if not cands:
            raise ManifestEvidenceError(f"{what}: needs 'candidates' to score a cascade over")
        parent = m.get("parent_smiles") or mol1.get("parent_smiles")
        # A candidate is either a bare SMILES (no pose: C3/C4 stay UNSCORED, as before) or an
        # object carrying the pose evidence. Both forms in one list are fine and deliberate: a
        # real run has poses for some candidates and not others, and the difference must show.
        results = []
        for j, c in enumerate(cands):
            cwhat = f"{what}.candidates[{j}]"
            if isinstance(c, str):
                results.append(run_cascade(c, card, parent_smiles=parent))
                continue
            if not isinstance(c, dict):
                raise ManifestEvidenceError(
                    f"{cwhat}: a candidate is a SMILES string or an object carrying one, got "
                    f"{type(c).__name__}")
            smi = c.get("smiles")
            if not smi:
                raise ManifestEvidenceError(f"{cwhat}: needs 'smiles'")
            mol3d, sg_pos, bond_declared = _load_pose(c, base_dir, cwhat)
            results.append(run_cascade(str(smi), card, parent_smiles=parent, mol3d=mol3d,
                                       sg_pos=sg_pos, bond_declared=bond_declared))
        summ = summarise_cascade(results)
        # DISTINCT PROPOSALS ARE COUNTED ON CANONICAL IDENTITY, NOT ON THE STRING.
        # `r.candidate` is the raw SMILES exactly as the method emitted it, so the same molecule
        # drawn two ways -- 'C=CC(=O)Nc1ccc(F)cc1' and 'Fc1ccc(NC(=O)C=C)cc1' -- counted as two
        # distinct C4 proposals. Any generator that varies its output encoding could inflate this
        # column without proposing anything new, and this is the column the Mol1 case is read on.
        # `attempts` deliberately still counts every draw: two draws of one molecule are two
        # attempts and one proposal, and conflating those would hide a degenerate sampler.
        c4_keys = {mol_key(r.candidate).key for r in results
                   if r.verdict("C4") is Verdict.PASS}
        c4_keys.discard(None)
        rows.append({
            "method": m.get("method"),
            "attempts": len(cands),
            "c1": summ["C1_pass_rate"],
            "c2": summ["C2_conditional"],
            "c3": summ["C3_conditional"],
            "c4": summ["C4_conditional"],
            "distinct_c4": len(c4_keys),
            "unscored": (summ["n_unscored_C2"] + summ["n_unscored_C3"]
                         + summ["n_unscored_C4"]),
            "unscored_no_pose": summ["n_unscored_no_pose"],
            "unscored_imposed_bond": summ["n_unscored_imposed_bond"],
            "unscored_pose_mismatch": summ["n_unscored_pose_mismatch"],
            "pose_adduct": summ["n_pose_adduct"],
            "pose_coverage": summ["pose_coverage"],
            "cost": m.get("cost"),
            "blinded_examples": m.get("blinded_examples"),
        })
        # PER-PREFIX ROWS, from the stream that was just scored. No prefix triggers a generation,
        # a docking or a cofold: every K is a view of `results`, which already exists.
        for k in sorted({int(v) for v in ks}):
            prefix_rows.append(_mol1_prefix_row(m.get("method"), k, results, cands, parent))

        detail.append({"method": m.get("method"), "cascade": summ,
                       "prefixes": [dict(r) for r in prefix_rows
                                    if r["method"] == m.get("method")]})
    return rows, prefix_rows, detail


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------
def run(predictions_path: str, manifest_path: str, out_dir: str) -> dict:
    manifest = json.load(open(manifest_path))
    src = manifest.get("source")
    if src not in ("real", "fixture"):
        raise CliError(
            "manifest must declare source as 'real' or 'fixture'. A report built on fixtures is "
            "stamped on every table; guessing would let fixture output pass as a result.")
    source = REAL if src == "real" else FIXTURE

    # THE PROFILE IS DECLARED, never guessed. A fixture-sized run that does not say it is a
    # fixture reads as a production result, which is the one thing this package exists to prevent.
    profile = manifest.get("profile")
    if profile is None:
        profile = PROFILE_FIXTURE if src == "fixture" else PROFILE_PRODUCTION
    if profile not in PROFILE_NAMES:
        raise CliError(f"profile must be one of {PROFILE_NAMES}, got {profile!r}")
    if src == "real" and profile != PROFILE_PRODUCTION:
        raise CliError(
            "a manifest declaring source='real' must run the 'production' profile: the schedule "
            "table (50/50x3/100/100/1024 attempts with their prefix grids) is what makes two real "
            "results comparable, and a real run on fixture budgets is a result nobody can compare "
            "to anything. Budgets are rejected, not clamped.")

    seed_aggregation = manifest.get("seed_aggregation", "separate")
    if seed_aggregation not in ("separate", "pooled"):
        raise CliError(
            f"seed_aggregation must be 'separate' or 'pooled', got {seed_aggregation!r}")

    preds = load_predictions(predictions_path)
    assert_unique_attempts(preds)
    # attempt_uid includes the checkpoint, so the uniqueness assertion above passes for a mixed
    # stream precisely BECAUSE it is mixed. Checked separately, before anything is aggregated.
    assert_one_checkpoint_per_method(preds)
    rec = reconcile(preds, manifest.get("scheduled") or {})

    scored = score_everything(preds, manifest)
    scored["seed_aggregation"] = seed_aggregation

    # Per-cell reconciliation, against EACH scheduled cell's own budget. The method-level
    # reconciliation above compares one total with one total and therefore cannot see a surplus in
    # one cell cancelling a deficit in another; this one cannot net them off by construction.
    cells = [tuple(c) for c in scored["schedule"]]
    cell_rec_budgets = _cell_budgets(manifest, cells)
    cell_rec = reconcile_cells(preds, cell_rec_budgets)
    if cell_rec["cells_with_out_of_range_indices"]:
        raise ScheduleError(
            f"attempt indices fall outside their own cell's budget in "
            f"{len(cell_rec['cells_with_out_of_range_indices'])} cell(s), e.g. "
            f"{cell_rec['cells_with_out_of_range_indices'][:3]}. An attempt beyond the cell's "
            "scheduled budget is not a delivery: counted into a method total it cancels a "
            "genuinely missing slot elsewhere and the run reports as complete. Fix the schedule "
            "or the prediction file so each cell's indices lie in its own budget.")
    if cell_rec["unscheduled_cells"]:
        raise ScheduleError(
            f"predictions arrived for unscheduled cell(s) {cell_rec['unscheduled_cells'][:3]}. "
            "A cell with no declared budget has no denominator.")

    # T1/T2 LITERATURE. The per-cell attempt budgets are the schedule; the reported K is the
    # manifest's `budget`, and `k_values` declares the prefix grid the one ordered stream is cut
    # at. Distinct cell budgets are each checked, so a manifest cannot pass by averaging a short
    # cell against a long one.
    lit_prefixes = manifest.get("k_values") or [scored["budget"]]
    for b in sorted({int(v) for v in cell_rec_budgets.values()}):
        _check_task_profile("literature", b, [int(k) for k in lit_prefixes],
                            manifest.get("seeds"), "T1/T2 literature", profile)

    # RECOVERY IS NOW COMPUTED AT EVERY DECLARED PREFIX, not merely gated at them. Until v7 the
    # grid above was checked and then discarded, and T2 reported one result at the budget: a
    # manifest declaring 1, 10 and 50 produced a single number, at 50.
    #
    # Each K rescores the SAME prediction stream, cut by AttemptStream.prefix(k) inside
    # score_query. No attempt is generated for a prefix, so Hit@K is nested in K by construction.
    # The primary pass is reused rather than recomputed at its own K.
    t2_rows: List[dict] = []
    for kk in sorted({int(v) for v in lit_prefixes}):
        at_k = scored if kk == int(scored["budget"]) else score_everything(preds, manifest, k=kk)
        t2_rows.extend(dict(r, k=kk) for r in aggregate_t2(at_k))

    # T0 and T1 stay at the primary budget. T1's quality columns (validity, uniqueness,
    # non-parent yield) are properties of the delivered run against its SCHEDULE, not recovery
    # figures, and restating them per prefix would invite them to be read as budget-sensitive
    # results. T0 is the per-query audit trail for that same pass.
    tables = [
        t0_per_query(scored["per_query"], source),
        t1_generation_quality(aggregate_t1(scored), source),
        t2_literature_recovery(t2_rows, scored["budget"], source,
                               k_values=sorted({int(v) for v in lit_prefixes})),
    ]

    # Paired comparison, clustered on paper, between the first two methods if there are two.
    stats = None
    ms = scored["methods"]
    if len(ms) >= 2:
        cluster_of = {q: (manifest["queries"][q].get("paper_id") or q)
                      for q in manifest["queries"]}
        a, b = scored["hit_by_method"].get(ms[0], {}), scored["hit_by_method"].get(ms[1], {})
        common = {q: cluster_of[q] for q in set(a) | set(b) if q in cluster_of}
        if common:
            stats = compare_clustered(a, b, common)
            stats["comparison"] = f"{ms[0]} vs {ms[1]}"

    case_rows, case_detail = _case_rows_from_evidence(
        manifest.get("case_scores") or [], profile=profile)
    t3_pocket, pocket_detail, pocket_panel = _pocket_from_evidence(manifest, profile=profile)
    if case_rows or t3_pocket:
        tables.append(t3_interventions(
            t3a_reasoning([], source, case_scores=case_rows),
            t3b_pocket(pocket_panel, source, maxtan_effects=t3_pocket,
                       falsification=(pocket_detail or {}).get("falsification")),
            source))
    prog_rows, prog_detail = _programme_rows_from_evidence(
        manifest.get("programmes") or [], profile=profile)
    if prog_rows:
        tables.append(t4_historical_programmes(prog_rows, source))
    # Pose files are resolved relative to the MANIFEST, so a review package can carry its
    # fixtures beside the manifest that names them and no absolute path is needed.
    mol1_rows, mol1_prefix_rows, mol1_detail = _mol1_rows_from_evidence(
        manifest.get("mol1"), base_dir=os.path.dirname(os.path.abspath(manifest_path)),
        profile=profile)
    if mol1_rows:
        tables.append(t5_mol1(mol1_rows, source, prefix_rows=mol1_prefix_rows))

    os.makedirs(out_dir, exist_ok=True)
    md = os.path.join(out_dir, "report.md")
    js = os.path.join(out_dir, "report.json")
    write_report(tables, md, js, title="CovalentFormer evaluation")

    acct = failure_accounting(
        {m: scored["hit_by_method"].get(m, {}) for m in ms},
        {q: False for q in manifest["queries"]})
    with open(os.path.join(out_dir, "accounting.json"), "w") as fh:
        json.dump({"reconciliation": rec, "cell_reconciliation": cell_rec,
                   "failure_accounting": acct,
                   "paired_statistics": stats, "source": src,
                   "schedule": scored["schedule"],
                   "checkpoint": scored["checkpoint"],
                   "checkpoints": scored["checkpoints"],
                   "seed_aggregation": seed_aggregation,
                   "profile": profile,
                   "production_profiles": {k: v.as_dict()
                                           for k, v in sorted(PRODUCTION_PROFILES.items())},
                   "scored_population": {
                       "scheduled_cells": len(scored["schedule"]),
                       "scored": sum(1 for r in scored["per_query"]
                                     if r["status"] == SCORED),
                       "missing_scored_zero": sum(1 for r in scored["per_query"]
                                                  if r["status"] == MISSING),
                       "unsupported_held_out": sum(1 for r in scored["per_query"]
                                                   if r["status"] == UNSUPPORTED),
                   },
                   "derived_sections": {"T3a": case_detail, "T3b": pocket_detail,
                                        "T4": prog_detail, "T5": mol1_detail}},
                  fh, indent=2, sort_keys=True, default=str)
    return {"tables": [t.table_id for t in tables], "report_md": md, "report_json": js,
            # BOTH reconciliations must agree. The method-level one can read as complete while a
            # cell is short, which is the defect the per-cell pass exists to catch.
            "all_accounted_for": bool(rec.get("all_accounted_for")
                                      and cell_rec.get("all_accounted_for")),
            "all_accounted_for_by_method": rec.get("all_accounted_for"),
            "all_accounted_for_by_cell": cell_rec.get("all_accounted_for"),
            "source": src, "profile": profile,
            "n_predictions": len(preds), "n_scored_rows": len(scored["per_query"])}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="prediction JSONL")
    ap.add_argument("--manifest", required=True, help="manifest JSON")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)
    res = run(a.predictions, a.manifest, a.out)
    print(json.dumps(res, indent=2, sort_keys=True))
    if res["source"] == "fixture":
        print("\n*** FIXTURE INPUTS - NOT A REAL RESULT ***")
    if not res["all_accounted_for"]:
        print("\n*** ATTEMPTS UNACCOUNTED FOR - see accounting.json ***")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
