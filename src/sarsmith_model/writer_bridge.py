"""The boundary between our decoders and the frozen evaluator of record.

WHICH ROUTE WAS TAKEN, as the execution order asks. Not a reimplementation: our attempts are
converted into the EXISTING baseline prediction contract through
``covalentformer_eval.baselines.writers.PredictionStream``, which is the same object every rule
baseline and every language-model baseline writes through. Nothing about the contract, the
reconciliation or the scoring is re-expressed here.

The thin conversion that *is* ours is one table. ``PredictionStream`` translates a native status
into the contract's six words through ``NATIVE_TO_CONTRACT``, which knows the rule baselines'
vocabulary and raises on anything else -- correctly, since defaulting an unrecognised failure into
a familiar-looking one is how a crash becomes a miss. Our decoders emit statuses that table has
never seen (``plan_malformed``, ``unparseable_smiles``, ``backend_error``), so
``NATIVE_TO_CONTRACT_V93`` below declares each mapping and what it costs, and the native status
survives in the trace log and in the accounting. The evaluator's own file is untouched; the
coordinator has been asked whether the table belongs upstream.

THREE ARTIFACTS, THREE PURPOSES, NEVER ONE FILE.

``predictions.jsonl``
    The contract. Six required fields, ordered slots, no evidence, no free text beyond the three
    optional generated-field columns the contract itself declares. This is what gets scored.
``raw_log.jsonl``
    ``PredictionStream``'s own raw log, keyed by ``attempt_uid``: prompts, generations, parse
    reasons. Separate because a quote or a measured value reaching the scorer by riding on a
    prediction is the exact accident the contract forbids.
``traces.jsonl``
    OURS, and lossless. Every field of every ``Attempt``: plan ids, both RNG seeds, the slot's
    position within its plan, the parse policy, the raw text. The contract and the raw log each
    drop fields they have no column for; this one drops nothing, so a run can be audited and
    replayed from it alone.

MULTI-REFERENCE SCORING. ``multi_reference_report`` scores against reference SETS and never
against one chosen member. The shortest product is not the answer, the most-reported product is
not the answer, and a query with four published analogues is a different measurement from a query
with one -- so single-answer and ambiguous groups are reported SEPARATELY and never pooled.
Aggregates come both query-weighted and paper-level, with papers as the resampling cluster and a
query's generations held together.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .inference import (Attempt, GenerationRun, Query, RunConfig, ST_BACKEND_ERROR, ST_EMPTY,
                        json_dumps_strict, json_load_strict, json_loads_strict,
                        ST_OK, ST_PLAN_MALFORMED, ST_UNPARSEABLE_OUTPUT, ST_UNPARSEABLE_SMILES,
                        ST_UNTAGGED_VALID_SMILES, accounting)


class BridgeError(RuntimeError):
    pass


#: Our native statuses -> the prediction contract's six words, with what each mapping loses.
#:
#: ``plan_malformed`` -> ``error`` is the one that matters. The slot was scheduled, no generation
#: call was made, and nothing was emitted, because the PLAN that owned the slot did not parse.
#: The contract has no word for "the first stage failed, so this slot of the second stage is
#: spent": ``empty`` would read as a generator that produced nothing, and ``invalid`` as one that
#: produced unusable text. Neither happened. ``error`` is the closest honest word and the native
#: status is preserved in the trace and counted on its own line in the accounting
#: (``failed_downstream_slots``), which is where a reader must look.
NATIVE_TO_CONTRACT_V93: Dict[str, str] = {
    ST_OK: "ok",
    ST_UNPARSEABLE_OUTPUT: "invalid",
    ST_UNPARSEABLE_SMILES: "invalid",
    ST_UNTAGGED_VALID_SMILES: "invalid",
    ST_PLAN_MALFORMED: "error",
    ST_BACKEND_ERROR: "error",
    ST_EMPTY: "empty",
}

LOSSY_MAPPINGS_V93: Dict[str, Tuple[str, str]] = {
    ST_PLAN_MALFORMED: (
        "error",
        "the plan assigned to this slot did not parse, so no generation call was made and the "
        "slot is spent. The contract cannot distinguish this from a generator that failed; see "
        "failed_downstream_slots in the accounting."),
    ST_UNPARSEABLE_SMILES: (
        "invalid",
        "the tag contract was satisfied and the product string is not an acceptable molecule. "
        "Merged with a malformed completion under 'invalid'; the two are separate lines in "
        "by_native_status."),
    ST_UNPARSEABLE_OUTPUT: (
        "invalid",
        "the completion did not match the tag contract. Format compliance is part of what is "
        "measured, so the attempt is spent rather than reparsed."),
    ST_UNTAGGED_VALID_SMILES: (
        "invalid",
        "THE MOST MISREADABLE MAPPING IN THIS TABLE. The model emitted a VALID MOLECULE with no "
        "contract tags at all -- the frozen M0 control's behaviour, because it was never shown "
        "the tag contract. The attempt genuinely fails and recovers nothing, so 'invalid' is "
        "correct; but pooled with malformed text under one word it reads as 'the backbone "
        "cannot do the chemistry', when the backbone did the chemistry and missed the format. "
        "Those are opposite claims. The count is on its own line in by_native_status and is "
        "spelled out in untagged_but_valid in the accounting."),
}


def to_contract_status(native: str) -> str:
    try:
        return NATIVE_TO_CONTRACT_V93[native]
    except KeyError:
        raise BridgeError(
            f"native status {native!r} has no declared mapping into the prediction contract. Add "
            "it to NATIVE_TO_CONTRACT_V93 deliberately with its information loss written down; "
            "defaulting it would turn an unrecognised failure into a familiar-looking one."
        ) from None


# ---------------------------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------------------------

def attempt_to_stream_row(a: Attempt) -> dict:
    """One attempt as ``PredictionStream.add`` wants it: contract fields plus raw diagnostics.

    ``product_smiles_raw`` is the model's bytes. The canonical form is a counting convenience and
    stays in the trace: writing it on the prediction row would mean the scorer re-canonicalising
    something already canonicalised by a second implementation, which is how two definitions of
    molecular identity enter one result.
    """
    row: Dict[str, Any] = {
        "query_id": a.query_id,
        "method_id": a.method_id,
        "checkpoint": a.checkpoint,
        "condition_id": a.condition_id,
        "seed": int(a.seed),
        "attempt_index": int(a.attempt_index),
        "status": to_contract_status(a.status),
        # Raw diagnostics -- PredictionStream routes these to the raw log, never to the row.
        "raw_text": a.raw_text or None,
        "prompt": a.prompt or None,
        "parse_reason": a.parse_reason,
        "is_parent_copy": a.is_parent_copy or None,
        "note": a.note or None,
        "backend_error": a.backend_error or None,
    }
    if a.product_smiles_raw:
        row["product_smiles_raw"] = a.product_smiles_raw
    if a.generated_hypothesis:
        row["generated_hypothesis"] = a.generated_hypothesis
    if a.generated_strategy:
        row["generated_strategy"] = a.generated_strategy
    if a.tokens:
        row["tokens"] = int(a.tokens)
    if a.runtime:
        row["runtime"] = float(a.runtime)
    return {k: v for k, v in row.items() if v is not None}


def to_stream(run: GenerationRun, n_queries: int):
    """One ``PredictionStream`` per (method, condition, seed), filled and complete."""
    from covalentformer_eval.baselines.writers import PredictionStream

    s = PredictionStream(run.method_id, run.checkpoint, run.condition_id, run.root_seed,
                         budget=run.budget, is_stand_in=run.is_stand_in,
                         policy_disclosure=run.policy_disclosure or "")
    for a in run.attempts:
        s.add(attempt_to_stream_row(a))
    return s


# ---------------------------------------------------------------------------------------------
# Writing a run
# ---------------------------------------------------------------------------------------------

def _identity_join(cfg) -> tuple:
    """query_id -> paper_id, from the SCORING artifact, for a manifest the input cannot supply.

    The supplied E1Dev input carries no paper_id at any level -- `join_keys` is `{query_id}` --
    which is correct for a generation input and leaves this manifest writing `paper_id: null` for
    all 46 rows of the panel the primary comparison runs on. That is not a decision anyone took;
    it is a consequence of the artifact we were handed. The value sits in the scoring artifact
    keyed by query_id and the join is total: 46 of 46, 46 distinct.

    ONLY paper_id CROSSES. The scoring artifact also carries `direct` -- the gold products -- and
    `engine`. This reads one field by name rather than merging records, because a join written as
    a merge is one careless line away from carrying references into a file the generation side
    also reads. The manifest is scoring-side, so paper_id is proper here and the gold is not.

    The path is taken from the config and never guessed: no configured artifact means no join and
    a stated reason, not a silent null.
    """
    path = getattr(cfg, "identity_manifest", None)
    if not path:
        return {}, None, "no identity_manifest configured, so paper_id is whatever the input gave"
    if not os.path.isfile(str(path)):
        return {}, str(path), f"identity_manifest {path} does not exist"
    try:
        raw = json.loads(open(str(path)).read())
    except Exception as exc:                                       # noqa: BLE001
        return {}, str(path), f"identity_manifest {path} is unreadable: {exc}"
    recs = raw.get("queries") if isinstance(raw, dict) and "queries" in raw else raw
    if not isinstance(recs, dict):
        return {}, str(path), (f"identity_manifest {path} is not an object keyed by query_id, so "
                               "there is nothing to join on")
    out = {}
    for qid, rec in recs.items():
        if isinstance(rec, dict) and rec.get("paper_id"):
            out[str(qid)] = str(rec["paper_id"])
    return out, str(path), f"{len(out)} query_id -> paper_id pairs"


def _queries_block(queries: Sequence[Query], cfg: RunConfig) -> Dict[str, dict]:
    """The manifest's ``queries`` block: identity and grouping only, never a reference."""
    joined, src, why = _identity_join(cfg)
    out: Dict[str, dict] = {}
    for q in queries:
        paper = q.paper_id
        # PROVENANCE PER ROW, because an absence with no note is indistinguishable from an
        # omission -- and so is a value, once it is sitting in a field that two artifacts could
        # have supplied. A reader of this manifest must be able to tell which one did.
        if paper:
            source = "input_panel"
        elif q.query_id in joined:
            paper = joined[q.query_id]
            source = f"joined_on_query_id:{src}"
        else:
            source = f"absent: {why}" if not joined else (
                f"absent: query_id not in {src} ({len(joined)} pairs available)")
        out[q.query_id] = {
            "parent_smiles": q.parent_smiles,
            "paper_id": paper,
            "paper_id_source": source,
            "episode_uid": q.episode_uid,
            "target_id": q.target_id,
            "split": q.split,
            "mode": q.mode,
            "condition_id": cfg.condition_id,
        }
    return out


#: ``packaging/verify_package.py`` reads a DIFFERENT schema from the frozen evaluator's: it wants
#: ``method``/``checkpoint_id``/``smiles``/``plan_id``/``attempts_scheduled`` and the ``prompt``
#: and ``reference_set`` on the row, while the prediction contract requires
#: ``method_id``/``checkpoint``/``product_smiles_raw`` and REFUSES raw output and evidence on a
#: scored row -- deliberately, so a quote cannot reach the scorer by riding on a prediction.
#:
#: The two cannot be one file, so the packaging view is written as its own stream from the same
#: attempts. It carries the prompt on purpose: the leakage check needs something to scan, and a
#: check with nothing to scan reports OK.
PACKAGE_STATUS_FAILED_PLAN = "failed_plan"


def attempt_to_package_row(a: Attempt, *, scheduled: int, stage: str) -> dict:
    """One attempt in the packaging verifier's schema. Derived, never a second source of truth."""
    row = {
        "query_id": a.query_id,
        "method": a.method_id,
        "checkpoint_id": a.checkpoint,
        "attempt_index": int(a.attempt_index),
        "stage": stage,
        "attempts_scheduled": int(scheduled),
        # Derived from the NATIVE status, not from "is there a string": an attempt that
        # returned an unparseable SMILES has a raw product and is still a failure, and calling
        # it ok while its canonical key is empty would be incoherent in the slot accounting.
        "status": (PACKAGE_STATUS_FAILED_PLAN if a.status == "plan_malformed"
                   else "ok" if a.status == "ok" else "failed"),
        "native_status": a.status,
        "smiles": a.product_smiles_raw or "",
        "prompt": a.prompt or "",
        "seed": int(a.seed),
        "condition_id": a.condition_id,
    }
    if a.plan_id:
        row["plan_id"] = a.plan_id
        row["plan_index"] = a.plan_index
        row["plan_rng_seed"] = a.plan_rng_seed
    row["product_rng_seed"] = a.product_rng_seed
    return row


def assert_no_held_out_programme_in_prompts(runs: Sequence[GenerationRun],
                                            programmes: Sequence[str]) -> dict:
    """Refuse to write a run whose prompts name a held-out programme.

    Checked here, at write time, rather than left to the reviewer's verifier. By the time a
    package is being verified the GPU hours are spent; the cheap place to catch a leaked
    programme name is before the stream is written.
    """
    hits: List[str] = []
    n_scanned = n_empty = 0
    for r in runs:
        for label, prompt in ([(f"{r.method_id}/{a.query_id}#{a.attempt_index}", a.prompt)
                               for a in r.attempts]
                              + [(f"{r.method_id}/plan {p.plan_id}", p.prompt)
                                 for p in r.plans]):
            # Count what was ACTUALLY examined, not what was iterated over. A scan of an absent
            # prompt finds nothing and would otherwise report a clean pass over a number that
            # looks like real coverage -- indistinguishable from a check that ran.
            if not (prompt or "").strip():
                n_empty += 1
                continue
            n_scanned += 1
            low = prompt.lower()
            for prog in programmes:
                if prog and prog.lower() in low:
                    hits.append(f"{label}: {prog}")
    if hits:
        raise BridgeError(
            f"{len(hits)} prompt(s) name a held-out programme, e.g. {hits[:5]}. These programmes "
            "and their exclusion closures are held out before sampling; a prompt that names one "
            "makes the run unusable for the comparison. Fix the panel, not the prompt.")
    if programmes and n_scanned == 0:
        # Zero examinable prompts is the vacuous case: the check cannot have found anything, so
        # recording that it passed would be a false statement in the run record. Refuse, because
        # the whole point of checking here is to fire BEFORE the GPU hours are spent.
        raise BridgeError(
            f"the held-out programme check had nothing to examine: {n_empty} attempt/plan "
            f"prompt(s), every one of them empty. It cannot pass vacuously -- a clean result "
            f"here would be indistinguishable from a check that ran. Programmes that went "
            f"unchecked: {list(programmes)}.")
    # Empty prompts are legitimate for slots that spent their budget without a generation call
    # (a malformed plan's downstream slots), so they are reported, not refused.
    return {"programmes_checked": list(programmes),
            "n_prompts_scanned": n_scanned,
            "n_prompts_empty_not_scanned": n_empty,
            "hits": 0}


def write_run(runs: Sequence[GenerationRun], queries: Sequence[Query], cfg: RunConfig) -> dict:
    """Write predictions, raw log, traces, plans, accounting and the run record.

    The scoring manifest is written as a SKELETON: queries, schedule, budget and prefix grid, with
    an empty ``pair_rows``. References are the data owner's to supply and are merged in at score
    time; shipping a half-filled reference block from the generator is how a reference set
    acquires a member nobody reviewed.
    """
    from covalentformer_eval.baselines.writers import build_manifest, write_streams

    os.makedirs(cfg.out_dir, exist_ok=True)
    nq = len(queries)
    # Before anything is written: no held-out programme name may appear in a prompt.
    leak_check = assert_no_held_out_programme_in_prompts(runs, cfg.held_out_programs)
    streams = [to_stream(r, nq) for r in runs]
    for s in streams:
        miss = s.missing()
        if miss:
            raise BridgeError(
                f"method {s.method_id} did not emit {sum(len(v) for v in miss.values())} "
                f"scheduled attempts, e.g. {list(miss.items())[:2]}. Every scheduled attempt must "
                "carry an explicit status; a short stream silently shrinks the denominator.")

    pred_path = os.path.join(cfg.out_dir, "predictions.jsonl")
    raw_path = os.path.join(cfg.out_dir, "raw_log.jsonl")
    wrote = write_streams(streams, pred_path, raw_path)

    # The lossless trace. Nothing is dropped and nothing is summarised.
    trace_path = os.path.join(cfg.out_dir, "traces.jsonl")
    with open(trace_path, "w") as fh:
        for r in runs:
            for a in r.attempts:
                fh.write(json_dumps_strict(a.as_trace(), sort_keys=True, default=str) + "\n")

    plans_path = os.path.join(cfg.out_dir, "plans.jsonl")
    with open(plans_path, "w") as fh:
        for r in runs:
            for p in r.plans:
                d = asdict(p)
                d["method_id"] = r.method_id
                fh.write(json_dumps_strict(d, sort_keys=True, default=str) + "\n")

    accts = {r.method_id: accounting(r, n_queries=nq) for r in runs}
    acct_path = os.path.join(cfg.out_dir, "accounting.json")
    with open(acct_path, "w") as fh:
        json.dump(accts, fh, allow_nan=False, indent=2, sort_keys=True, default=str)

    # Plan-handoff artifacts: for every plan the chain actually used, the decoded string, its
    # parsed representation and the exact serialized generator input, as SEPARATE files.
    handoff_dir = os.path.join(cfg.out_dir, "plan_handoff")
    n_handoff = 0
    for r in runs:
        m_in = r.extras.get("m_inputs") or {}
        if not m_in:
            continue
        os.makedirs(handoff_dir, exist_ok=True)
        for plan_id, d in sorted(m_in.items()):
            safe = plan_id.replace("/", "_").replace("#", "__")
            with open(os.path.join(handoff_dir, f"{r.method_id}.{safe}.json"), "w") as fh:
                json.dump(d, fh, allow_nan=False, indent=2, sort_keys=True)
            n_handoff += 1

    # The packaging view of the same attempts, in packaging/verify_package.py's schema.
    # Separate file, because the prediction contract refuses the prompt on a scored row and the
    # leakage check needs a prompt to scan. Derived from the attempts, never re-decided.
    pkg_path = os.path.join(cfg.out_dir, f"{cfg.run_id}.predictions.jsonl")
    n_pkg = 0
    with open(pkg_path, "w") as fh:
        for r in runs:
            stage = "M3" if r.method_id in ("M3", "M3-R", "M3-M") else r.method_id
            per_query = {}
            for a in r.attempts:
                per_query[a.query_id] = per_query.get(a.query_id, 0) + 1
            for a in r.attempts:
                row = attempt_to_package_row(a, scheduled=per_query[a.query_id], stage=stage)
                fh.write(json_dumps_strict(row, sort_keys=True, default=str) + "\n")
                n_pkg += 1

    source = cfg.source
    manifest = build_manifest(
        streams, _queries_block(queries, cfg), budget=cfg.budget, source=source,
        pair_rows=[], primary_condition=cfg.condition_id,
        method_specs={r.method_id: {
            "checkpoint": r.checkpoint, "shape": list(r.shape) if r.shape else None,
            "parse_policy": r.parse_policy, "template_version": r.template_version,
            "decoding_fingerprint": r.decoding_fingerprint,
            # WHAT THIS CERTIFIES, stated because "fingerprint" implies more than it carries:
            # a match means two runs used the same sampling settings AND THE SAME TASK'S
            # generation budget -- not the same budget in the ordinary sense. Budgets are keyed
            # on the task (a product alone, a plan, or both in one completion), so M0-HSY and M2
            # match while M1 and M2 do not, even though all three ran the same profile. That is
            # the property wanted: a control and its arm must be provably decoded alike, and a
            # method emitting more fields must be provably given more room.
            "decoding_fingerprint_certifies": (
                "same sampling settings and same TASK's max_new_tokens; NOT the same absolute "
                "max_new_tokens across different tasks"),
            "decoding_source": r.decoding_source, "pocket_mode": r.pocket_mode,
            "policy_disclosure": r.policy_disclosure or None,
        } for r in runs})
    manifest["k_values"] = list(cfg.k_values)
    manifest["profile"] = "production" if manifest["source"] == "real" else "fixture"
    # THE SOURCE STAMP, IN PLAIN WORDS.
    #
    # The evaluator's enum has exactly two values, 'real' and 'fixture', and no third closer to
    # "real held-out inputs at a non-production attempt budget" -- checked, not assumed. A smoke
    # run on real weights must therefore be stamped 'fixture', and 'fixture' reads as "synthetic
    # data" to anyone who has not read cli.run. It will be misread exactly once, by the reviewer,
    # permanently, so the sentence that corrects it travels with the run rather than in a reply.
    real_inputs = bool(cfg.source == "real" and not any(r.is_stand_in for r in runs))
    manifest["generation_record"]["source_stamp_statement"] = (
        ("The inputs to this run are REAL held-out queries from the development panel. The "
         f"'{manifest['source']}' stamp reflects the ATTEMPT BUDGET, not the data: the evaluator "
         "accepts source='real' only on the production profile (50 attempts, prefixes 1/10/50), "
         f"and this run used {cfg.budget} attempts at prefixes {sorted(cfg.k_values)}. It is a "
         "DEV SMOKE run and is labelled smoke wherever it is reported. Nothing here is synthetic.")
        if (real_inputs and manifest["source"] == "fixture") else
        ("The inputs to this run are FIXTURES and the generator is a stand-in. Nothing here is a "
         "result about any model."
         if not real_inputs else
         "Real held-out inputs at the production attempt budget. A comparable dev result."))
    manifest["generation_record"]["is_smoke"] = bool(cfg.smoke)
    manifest["generation_record"]["real_inputs"] = real_inputs
    if cfg.covf_path:
        manifest["generation_record"]["covf_config_path"] = cfg.covf_path
    manifest["reference_episode_key"] = "episode_uid"
    manifest["generation_record"]["run_id"] = cfg.run_id
    manifest["generation_record"]["config"] = cfg.as_dict()
    manifest["generation_record"]["accounting"] = accts
    manifest["generation_record"]["status_mapping"] = {
        "table": dict(NATIVE_TO_CONTRACT_V93),
        "lossy": {k: {"to": v[0], "cost": v[1]} for k, v in LOSSY_MAPPINGS_V93.items()},
    }
    manifest["generation_record"]["held_out_programme_check"] = leak_check
    manifest["generation_record"]["package_stream"] = {
        "path": os.path.basename(pkg_path), "n_rows": n_pkg,
        "schema": "packaging/verify_package.py",
        "note": ("A SECOND VIEW of the same attempts, not a second result. The prediction "
                 "contract refuses the prompt and evidence on a scored row; the packaging "
                 "leakage check needs a prompt to scan. One file cannot be both, so the "
                 "packaging view is written separately and derived from the same attempts."),
    }
    manifest["generation_record"]["references_note"] = (
        "pair_rows is EMPTY by design. The generator does not supply its own references; they "
        "are merged at score time from the data owner's manifest.")
    man_path = os.path.join(cfg.out_dir, "manifest_skeleton.json")
    with open(man_path, "w") as fh:
        json.dump(manifest, fh, allow_nan=False, indent=2, sort_keys=True, default=str)

    return {
        "run_id": cfg.run_id,
        "out_dir": cfg.out_dir,
        "predictions_path": pred_path,
        "raw_log_path": raw_path,
        "traces_path": trace_path,
        "plans_path": plans_path,
        "accounting_path": acct_path,
        "manifest_skeleton_path": man_path,
        "plan_handoff_dir": handoff_dir if n_handoff else None,
        "n_plan_handoff_artifacts": n_handoff,
        "package_stream_path": pkg_path,
        "n_package_rows": n_pkg,
        "held_out_programme_check": leak_check,
        "by_native_status": {m: a["by_native_status"] for m, a in accts.items()},
        "is_smoke": bool(cfg.smoke),
        "n_predictions": wrote["n_rows"],
        "methods": [r.method_id for r in runs],
        "source": manifest["source"],
        "any_stand_in": bool(wrote.get("any_stand_in")),
        "source_forced_to_fixture": manifest["generation_record"]["source_forced_to_fixture"],
    }


# ---------------------------------------------------------------------------------------------
# Multi-reference evaluation
# ---------------------------------------------------------------------------------------------

def _reference_sets(manifest: dict):
    """The same join the scoring CLI performs, with the manifest's own keys."""
    from covalentformer_eval.references.build import build_reference_sets, reference_query_id
    from covalentformer_eval.molkey import mol_key

    paper_key = manifest.get("reference_paper_key", "paper_id")
    goal_key = manifest.get("reference_goal_key")
    episode_key = manifest.get("reference_episode_key")
    target_key = manifest.get("reference_target_key")
    refs = build_reference_sets(
        manifest.get("pair_rows") or [],
        series_members=manifest.get("series_members"),
        paper_products=manifest.get("paper_products"),
        goal_key=goal_key, paper_key=paper_key, episode_key=episode_key,
        target_key=target_key,
        allow_merge=tuple(manifest.get("allow_reference_merge") or ()),
        merge_papers=bool(manifest.get("merge_reference_papers", False)))
    by_query: Dict[str, object] = {}
    for qid, qmeta in (manifest.get("queries") or {}).items():
        key = reference_query_id(
            mol_key(qmeta["parent_smiles"]).key,
            qmeta.get(goal_key) if goal_key else None,
            qmeta.get(paper_key) if paper_key else None,
            qmeta.get(episode_key) if episode_key else None,
            qmeta.get(target_key) if target_key else None)
        by_query[qid] = refs.get(key)
    return by_query


def _entropy(keys: Sequence[str]) -> Optional[float]:
    """Shannon entropy in bits of the empirical distribution over generated molecules."""
    if not keys:
        return None
    c = Counter(keys)
    n = len(keys)
    return round(-sum((v / n) * math.log2(v / n) for v in c.values()), 6)


SINGLE_ANSWER = "single_answer"
AMBIGUOUS = "ambiguous"
NO_REFERENCE = "no_reference"


def multi_reference_report(predictions_path: str, manifest: dict,
                           k_values: Sequence[int] = (1, 10, 50)) -> dict:
    """Score a stored stream against reference SETS, at every K, from the ONE stream.

    Reported per query and then aggregated two ways:

    * **query-weighted** -- the plain mean over queries, which a paper with twelve design
      episodes dominates;
    * **paper-level** -- the mean of per-paper means, with papers as the resampling cluster for
      the confidence interval, and every one of a query's generations kept together inside its
      paper. Both are given because they answer different questions and neither is the default.

    Single-answer queries (|D| = 1) and ambiguous ones (|D| >= 2) are REPORTED SEPARATELY. A
    model's recovery rate on a query with one published analogue and on a query with six are not
    the same measurement, and pooling them lets the easy group carry the hard one. No member of a
    reference set is ever singled out as the answer: there is no "shortest product" and no "most
    successful product" anywhere in this function.
    """
    from covalentformer_eval.io.predictions import attempts_for_query, load_predictions
    from covalentformer_eval.molkey import accept_generated, mol_key
    from covalentformer_eval.stats.paired import clustered_bootstrap_ci, macro_by_cluster

    preds = load_predictions(predictions_path)
    queries = manifest.get("queries") or {}
    refs = _reference_sets(manifest)
    methods = sorted({p.method_id for p in preds})
    conditions = sorted({p.condition_id for p in preds})

    rows: List[dict] = []
    for method in methods:
        for cond in conditions:
            seeds = sorted({p.seed for p in preds
                            if p.method_id == method and p.condition_id == cond})
            for seed in seeds:
                sel = [p for p in preds if p.seed == seed]
                for qid, qmeta in sorted(queries.items()):
                    attempts = attempts_for_query(sel, qid, method, condition_id=cond)
                    if not attempts and not any(
                            p.query_id == qid and p.method_id == method
                            and p.condition_id == cond and p.seed == seed for p in preds):
                        continue
                    rs = refs.get(qid)
                    D = set(rs.D) if rs is not None else set()
                    group = (NO_REFERENCE if not D
                             else SINGLE_ANSWER if len(D) == 1 else AMBIGUOUS)
                    parent_key = mol_key(qmeta["parent_smiles"]).key
                    for k in sorted({int(v) for v in k_values}):
                        pre = attempts[:k]
                        keys = []
                        for s in pre:
                            mk = accept_generated(s or "")
                            if mk.ok and mk.key != parent_key:
                                keys.append(mk.key)
                        uniq = sorted(set(keys))
                        c = Counter(keys)
                        inter = set(uniq) & D
                        rows.append({
                            "query_id": qid, "method": method, "condition": cond, "seed": seed,
                            "paper_id": qmeta.get("paper_id") or qid,
                            "k": k, "group": group,
                            "n_reference_D": len(D),
                            "n_attempts": k,
                            "n_valid_non_parent": len(keys),
                            "n_unique": len(uniq),
                            "unique_fraction": round(len(uniq) / k, 6) if k else None,
                            "entropy_bits": _entropy(keys),
                            "max_entropy_bits": (round(math.log2(len(uniq)), 6)
                                                 if len(uniq) > 1 else (0.0 if uniq else None)),
                            "top1_share": (round(max(c.values()) / len(keys), 6)
                                           if keys else None),
                            "hit_D": (None if not D else int(bool(inter))),
                            "recall_D": (None if not D else round(len(inter) / len(D), 6)),
                        })

    out: Dict[str, Any] = {"per_query": rows, "methods": methods,
                           "k_values": sorted({int(v) for v in k_values}), "aggregates": []}
    cluster_of = {qid: (m.get("paper_id") or qid) for qid, m in queries.items()}
    for method in methods:
        for cond in conditions:
            for k in out["k_values"]:
                for group in (SINGLE_ANSWER, AMBIGUOUS, NO_REFERENCE, "all"):
                    sel = [r for r in rows
                           if r["method"] == method and r["condition"] == cond and r["k"] == k
                           and (group == "all" or r["group"] == group)]
                    if not sel:
                        continue
                    per_q_hit = {r["query_id"]: r["hit_D"] for r in sel
                                 if r["hit_D"] is not None}
                    agg: Dict[str, Any] = {
                        "method": method, "condition": cond, "k": k, "group": group,
                        "n_queries": len({r["query_id"] for r in sel}),
                        "n_papers": len({r["paper_id"] for r in sel}),
                        # The denominator each mean below was ACTUALLY computed over. _mean drops
                        # None rather than counting it as zero (correct: an unavailable value is
                        # not a miss), but that silently shrinks the denominator, so the counts
                        # that contributed are reported next to the means they produced.
                        "n_contributing": {
                            "hit_D": sum(1 for r in sel if r["hit_D"] is not None),
                            "recall_D": sum(1 for r in sel if r["recall_D"] is not None),
                            "entropy_bits": sum(1 for r in sel
                                                if r["entropy_bits"] is not None),
                            "top1_share": sum(1 for r in sel if r["top1_share"] is not None),
                        },
                        "query_weighted_hit_D": _mean([r["hit_D"] for r in sel]),
                        "query_weighted_recall_D": _mean([r["recall_D"] for r in sel]),
                        "mean_unique": _mean([r["n_unique"] for r in sel]),
                        "mean_unique_fraction": _mean([r["unique_fraction"] for r in sel]),
                        "mean_entropy_bits": _mean([r["entropy_bits"] for r in sel]),
                        "mean_top1_share": _mean([r["top1_share"] for r in sel]),
                        "paper_level_hit_D": None,
                        "paper_level_hit_D_ci95": None,
                    }
                    if per_q_hit:
                        sub_cluster = {q: cluster_of[q] for q in per_q_hit}
                        by_paper = macro_by_cluster(per_q_hit, sub_cluster)
                        vals = [v for v in by_paper.values() if v is not None]
                        agg["paper_level_hit_D"] = _mean(vals)
                        if len(by_paper) >= 2:
                            try:
                                lo, hi = clustered_bootstrap_ci(
                                    {q: float(v) for q, v in per_q_hit.items()}, sub_cluster)
                                agg["paper_level_hit_D_ci95"] = [round(lo, 6), round(hi, 6)]
                            except Exception as exc:      # reported, never silently dropped
                                agg["paper_level_hit_D_ci95_error"] = str(exc)
                    out["aggregates"].append(agg)

    out["group_definitions"] = {
        SINGLE_ANSWER: "|D| == 1: exactly one published directed product for this design problem",
        AMBIGUOUS: "|D| >= 2: several published products, all of them right answers",
        NO_REFERENCE: "|D| == 0: no reference set; hit and recall are UNAVAILABLE, not zero",
    }
    out["note"] = (
        "Scored against reference SETS. No member is singled out as the answer -- not the "
        "shortest, not the most-reported, not the most successful. Single-answer and ambiguous "
        "groups are separate rows and are never pooled. Paper-level aggregates resample PAPERS, "
        "keeping each query's generations together.")
    return out


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 6) if vals else None


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------

#: Blocks the GENERATION manifest owns. The reference manifest never supplies a schedule: the
#: denominator is what the run was asked for, and the reference owner does not know that.
#: ``k_values`` is here and not with the references: the prefix grid is a property of the stream
#: that was generated, and a prefix larger than the budget is a metric labelled at a budget the
#: run never had. The reference manifest may carry a default for the case where no run record
#: exists, and the run record overrides it.
_GENERATION_BLOCKS = ("budget", "k_values", "scheduled", "schedule", "primary_condition",
                      "generation_record", "unsupported")
#: Blocks the REFERENCE manifest owns. The generator never supplies its own references.
_REFERENCE_BLOCKS = ("pair_rows", "series_members", "paper_products", "training_keys",
                     "reference_paper_key", "reference_goal_key", "reference_episode_key",
                     "reference_target_key", "merge_reference_papers", "allow_reference_merge",
                     "case_scores", "programmes", "mol1", "pocket_panel")


def merge_manifests(reference: dict, generation: dict) -> dict:
    """Join the reference owner's manifest with the generator's run record.

    Two different people own the two halves and neither may write the other's. The generator
    knows what was SCHEDULED -- which is the denominator, and the reference owner has no way to
    know it. The reference owner knows what the right answers ARE -- and the generator must never
    be able to write one, or a reference set acquires a member that nobody reviewed.

    ``source`` and ``profile`` take the STRICTER of the two. A stand-in backend forces the
    generation side to ``fixture``, and a reference manifest claiming ``real`` cannot talk it back
    up: a report whose tables look identical either way needs the conservative stamp.
    """
    out = dict(reference)
    for k in _GENERATION_BLOCKS:
        if k in generation:
            out[k] = generation[k]
    for k in _REFERENCE_BLOCKS:
        if k in reference:
            out[k] = reference[k]

    rq = reference.get("queries") or {}
    gq = generation.get("queries") or {}
    disagree = []
    for q in sorted(set(rq) & set(gq)):
        for fld in ("parent_smiles", "paper_id", "episode_uid", "target_id"):
            a, b = rq[q].get(fld), gq[q].get(fld)
            if a is not None and b is not None and a != b:
                disagree.append(f"{q}.{fld}: reference {a!r} vs generation {b!r}")
    if disagree:
        raise BridgeError(
            "the reference manifest and the generation run record describe different queries:\n  - "
            + "\n  - ".join(disagree[:8])
            + "\nOne of the two is stale. Scoring would attach one run's attempts to another "
              "problem's answers.")
    only_gen = sorted(set(gq) - set(rq))
    if only_gen:
        raise BridgeError(
            f"the run produced attempts for quer(ies) {only_gen[:5]} that the reference manifest "
            "does not declare. They have no reference set, so they would score as 'unavailable' "
            "rather than as the join failure this is.")
    merged_q = {q: dict(gq.get(q, {}), **{k: v for k, v in rq[q].items() if v is not None})
                for q in rq}
    out["queries"] = merged_q

    src = "fixture" if "fixture" in (reference.get("source"), generation.get("source")) \
        else generation.get("source") or reference.get("source") or "fixture"
    out["source"] = src
    out["profile"] = "production" if src == "real" else "fixture"
    out["_manifest_merge"] = {
        "reference_source": reference.get("source"),
        "generation_source": generation.get("source"),
        "resolved_source": src,
        "note": ("source is the STRICTER of the two. A stand-in backend forces the generation "
                 "side to fixture and a reference manifest cannot raise it back to real."),
    }
    return out


def score(predictions_path: str, manifest_path: str, out_dir: str,
          k_values: Optional[Sequence[int]] = None,
          generation_manifest_path: Optional[str] = None) -> dict:
    """Produce the T1/T2 report at every prefix FROM A SINGLE STORED STREAM.

    One generation run, one prediction file, three cuts. ``covalentformer_eval.cli.run`` already
    rescores the same stream at each declared K -- ``AttemptStream.prefix(k)`` does the cutting
    and nothing is generated for a prefix -- so Hit@K is nested in K by construction. This entry
    point supplies the prefix grid and the multi-reference companion report; it does not
    reimplement any part of the scoring.
    """
    from covalentformer_eval.cli import run as eval_run

    with open(manifest_path) as fh:
        manifest = json_load_strict(fh)
    gen_path = generation_manifest_path
    if gen_path is None:
        cand = os.path.join(os.path.dirname(os.path.abspath(predictions_path)),
                            "manifest_skeleton.json")
        gen_path = cand if os.path.exists(cand) else None
    if gen_path:
        with open(gen_path) as fh:
            manifest = merge_manifests(manifest, json_load_strict(fh))
    elif not manifest.get("scheduled") and not manifest.get("schedule"):
        raise BridgeError(
            "no schedule: the manifest declares neither 'scheduled' nor 'schedule', and no "
            "generation run record was found beside the predictions. The denominator is what the "
            "run was ASKED for; deriving it from what came back flatters whichever method "
            "returned least. Pass --generation-manifest.")
    if k_values:
        manifest["k_values"] = sorted({int(k) for k in k_values})
    ks = sorted({int(k) for k in (manifest.get("k_values") or [manifest.get("budget")])})

    os.makedirs(out_dir, exist_ok=True)
    eff_path = os.path.join(out_dir, "manifest_effective.json")
    with open(eff_path, "w") as fh:
        json.dump(manifest, fh, allow_nan=False, indent=2, sort_keys=True, default=str)

    res = eval_run(predictions_path, eff_path, out_dir)

    mref = multi_reference_report(predictions_path, manifest, k_values=ks)
    mref_path = os.path.join(out_dir, "multi_reference.json")
    with open(mref_path, "w") as fh:
        json.dump(mref, fh, allow_nan=False, indent=2, sort_keys=True, default=str)

    # by_native_status BELONGS IN THE SHIPPED REPORT, not only in traces.jsonl.
    #
    # plan_malformed -> error is the one mapping that loses a fact, and the fact it loses is the
    # one that makes no-backfill verifiable: a scheduled slot whose plan failed, with no
    # generation call made, is not a generation that was attempted and failed. If it is only
    # visible as "error" in the shipped numbers, a reader cannot tell whether the invalid plan
    # cost its slots or was quietly resampled, and the discipline becomes unauditable.
    gen = (manifest.get("generation_record") or {})
    accts = gen.get("accounting") or {}
    native = {m: a.get("by_native_status") for m, a in accts.items() if a.get("by_native_status")}
    if native:
        res["by_native_status"] = native
        res["native_status_note"] = (
            "Native statuses BEFORE the contract mapping. 'plan_malformed' is a scheduled slot "
            "whose owning plan failed to parse: no generation call was made and the slot was "
            "NOT backfilled. It maps to the contract's 'error', which cannot express that "
            "distinction, so the unmapped counts are reported here as well. "
            "plan_malformed + the generated statuses = the scheduled budget, per method.")
        res["no_backfill_evidence"] = {
            m: {"attempts_scheduled": a.get("attempts_scheduled"),
                "failed_downstream_slots": a.get("failed_downstream_slots"),
                "n_malformed_plans": a.get("n_malformed_plans")}
            for m, a in accts.items() if a.get("n_malformed_plans") is not None}
    # THE FORMAT-COMPLIANCE CAVEAT, per method, in the shipped report.
    #
    # Without it a reader sees M0 near zero and concludes the frozen backbone cannot do the task.
    # What it cannot do is guess an output format it was never trained on -- a statement about
    # our prompt, not about ChemDFM. The caveat appears for ANY method with untagged-but-valid
    # output, not just M0, because whoever has it has the same confound.
    caveats = {}
    for m, a in accts.items():
        ub = a.get("untagged_but_valid") or {}
        nm = ub.get("near_miss_notation") or {}
        total = ub.get("n_format_not_chemistry") or 0
        if total:
            caveats[m] = {
                "n_format_not_chemistry": total,
                "n_untagged_but_valid": ub.get("n", 0),
                "n_named_the_field_wrong_spelling": nm.get("n", 0),
                "by_notation": nm.get("by_notation") or {},
                "rate_of_scheduled": ub.get("rate_of_scheduled"),
                "recovered_as_products": 0,
                "statement": (
                    f"{m}'s score reflects FORMAT COMPLIANCE as well as chemistry. It returned "
                    f"{total} valid molecule(s) the contract did not accept: {ub.get('n', 0)} "
                    f"with no tag at all and {nm.get('n', 0)} naming the field in a non-contract "
                    "spelling. Each was scored as a failed attempt and none was recovered. That "
                    "total is the quantity separating 'cannot do the chemistry' from 'did the "
                    "chemistry in a format the contract does not accept'. For a FROZEN control "
                    "never trained on the tag contract, a low score here is substantially a "
                    "statement about the prompt rather than about the backbone."),
            }
    if caveats:
        res["format_compliance_caveats"] = caveats

    # A run that should be RERUN must say so in the shipped report, not only in accounting.
    aborts = {}
    for m, a in accts.items():
        t = a.get("truncated_by_our_token_budget") or {}
        if t.get("abort"):
            aborts[m] = {k: t[k] for k in ("task", "max_new_tokens", "products", "plans")
                         if k in t}
    if aborts:
        res["truncation_aborts"] = aborts
        res["truncation_abort_statement"] = (
            "One or more methods were truncated by OUR max_new_tokens above the threshold for "
            "this panel. The affected numbers measure the token budget, not the model. Raise "
            "max_new_tokens and rerun before reading them. Each verdict states which rule it "
            "applied and against which task.")

    for key in ("source_stamp_statement", "is_smoke", "real_inputs"):
        if key in gen:
            res[key] = gen[key]
    # The packaging stream, enriched with the reference sets, so the reviewer's independent
    # replay and product-bytes checks have something to examine rather than skipping.
    pkg_src = None
    pred_dir = os.path.dirname(os.path.abspath(predictions_path))
    for name in sorted(os.listdir(pred_dir)):
        if name.endswith(".predictions.jsonl"):
            pkg_src = os.path.join(pred_dir, name)
            break
    if pkg_src:
        try:
            res["package_stream"] = enrich_package_stream(
                pkg_src, manifest, os.path.join(out_dir, os.path.basename(pkg_src)))
        except BridgeError as exc:
            res["package_stream_error"] = str(exc)

    res["generation_manifest_path"] = gen_path
    res["multi_reference_path"] = mref_path
    res["k_values"] = ks
    res["manifest_effective_path"] = eff_path
    res["single_stream"] = True
    res["single_stream_note"] = (
        f"Every prefix in {ks} is a cut of the ONE stored stream at {predictions_path}; no "
        "attempt was generated per K.")

    # EVERY CAVEAT ABOVE MUST EXIST AS A FILE.
    #
    # Found 2026-12-25, and it was mine: report.json as the evaluator writes it has exactly two
    # keys, `tables` and `title`. Everything this function attaches -- the no-backfill evidence,
    # the format-compliance caveat that stops M0's low score being read as incapacity, the source
    # stamp, the truncation abort -- was being attached to the dict score() RETURNS. My tests read
    # that dict, so they passed; a reviewer opening the directory would have found none of it.
    #
    # A caveat that exists only in a return value is not a caveat, it is a comment. The same
    # vacuity pattern as every other defect this week: a step that produces a plausible artifact
    # instead of an error.
    #
    # Written as its OWN file rather than merged into report.json, because report.json is
    # compared byte-for-byte between packages elsewhere in the evaluator and is not mine to
    # reshape.
    caveat_keys = ("truncation_aborts", "truncation_abort_statement", "format_compliance_caveats",
                   "by_native_status", "native_status_note", "no_backfill_evidence",
                   "source_stamp_statement", "is_smoke", "real_inputs", "single_stream",
                   "single_stream_note", "k_values")
    caveats_doc = {k: res[k] for k in caveat_keys if k in res}
    caveats_doc["READ_ME_FIRST"] = (
        "These qualify the numbers in report.json, which carries only `tables` and `title`. Read "
        "this file alongside it. If `truncation_aborts` is present, the affected numbers measure "
        "OUR token budget rather than the model and must not be read before a rerun.")
    caveats_doc["report_json"] = res.get("report_json")
    cav_path = os.path.join(out_dir, "generation_caveats.json")
    with open(cav_path, "w") as fh:
        json.dump(caveats_doc, fh, allow_nan=False, indent=2, sort_keys=True, default=str)
    res["generation_caveats_path"] = cav_path

    return res


# ---------------------------------------------------------------------------------------------
# Prefix stability
# ---------------------------------------------------------------------------------------------

def prefix_stability(stream_a: Sequence[dict], stream_b: Sequence[dict], k: int) -> dict:
    """Is the first ``k`` of ``stream_a`` exactly what ``stream_b`` produced?

    Compares the ordered product strings of two prediction streams for the same query, method and
    seed. Used to demonstrate that prefix(10) of a K=50 run equals a K=10 run, and -- for the M3
    chain across a change of ``n_plans`` -- that it does NOT, which is a fact to report rather
    than a defect to hide.
    """
    def ordered(rows):
        by = {}
        for r in rows:
            by[int(r["attempt_index"])] = (r.get("product_smiles_raw") or ""
                                           if r["status"] == "ok" else "")
        return [by.get(i, "") for i in range(max(by) + 1)] if by else []

    a, b = ordered(stream_a), ordered(stream_b)
    # A COMPARISON OF NOTHING IS NOT A DEMONSTRATION OF INSTABILITY.
    #
    # Two empty streams previously returned stable=False -- conservative, and right not to claim
    # stability, but it collapsed into the SAME value that the chain's genuine instability across
    # a change of n_plans reports. That finding is one I ship deliberately, so an empty or
    # non-overlapping comparison must not be able to impersonate it. Third state, as everywhere
    # else today: proven stable, proven unstable, and nothing to compare.
    if not a or not b or len(a) < k or len(b) < k:
        return {
            "k": k, "n_a": len(a), "n_b": len(b),
            "stable": None,
            "comparable": False,
            "first_divergence_index": None,
            "prefix_a": a[:k], "prefix_b": b[:k],
            "verdict": (f"NOT COMPARABLE: need {k} attempts on both sides, have {len(a)} and "
                        f"{len(b)}. This is NOT evidence of instability -- it is the absence of a "
                        "comparison, and must not be read as the chain's n_plans finding."),
        }
    pa, pb = a[:k], b[:k]
    first_diff = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), None)
    if first_diff is None and len(pa) != len(pb):
        first_diff = min(len(pa), len(pb))
    return {
        "k": k,
        "n_a": len(a), "n_b": len(b),
        "stable": bool(pa == pb and len(pa) == k and len(pb) == k),
        "comparable": True,
        "first_divergence_index": first_diff,
        "prefix_a": pa, "prefix_b": pb,
    }


# ---------------------------------------------------------------------------------------------
# CLI -- the shape `bin/covf` routes to
# ---------------------------------------------------------------------------------------------

def _reference_manifest_from_config(cfg) -> str:
    """Where the data owner's reference manifest lives for this config."""
    cand = getattr(cfg, "reference_manifest", None)
    if cand and os.path.exists(cand):
        return cand
    raise BridgeError(
        "no reference manifest. Scoring needs the data owner's manifest (pair_rows); the "
        "generation run record deliberately ships an EMPTY pair_rows so the generator cannot "
        "supply its own references. Pass --manifest explicitly.")


def enrich_package_stream(package_path: str, manifest: dict, out_path: str) -> dict:
    """Attach each query's reference SET to the packaging rows, at score time.

    Two checks in ``packaging/verify_package.py`` need this and neither can run without it:

    * ``replay`` recomputes Hit@k from the stream alone and compares it with the shipped report.
      Without a reference on the row it has nothing to recompute and skips.
    * ``leakage`` checks that no reference product's bytes appear in the prompt. The packaging
      row already carries the prompt; pairing it with the references makes that half of the
      check real instead of unexercised.

    Added HERE, downstream, from the data owner's manifest -- never at generation time. The
    generator shipping its own references is how a reference set acquires a member nobody
    reviewed, and the generation manifest's ``pair_rows`` stays empty for that reason.

    The whole SET is attached, never one chosen member.
    """
    from covalentformer_eval.molkey import accept_generated

    refs = _reference_sets(manifest)
    n_rows = n_with_ref = 0
    with open(package_path) as src, open(out_path, "w") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json_loads_strict(line)
            rs = refs.get(row.get("query_id"))
            members = sorted(rs.D) if rs is not None else []
            if members:
                # The SET, so no single gold can be cherry-picked downstream.
                row["reference_set"] = members
                n_with_ref += 1
            # MATCHING SEMANTICS. The reviewer's verifier compares `row['smiles'] in refs` as
            # raw strings; the evaluator compares canonical molecule KEYS. Two SMILES for the
            # same molecule are equal to the evaluator and unequal to a string comparison, so
            # leaving the raw output in `smiles` would make the verifier recompute a LOWER
            # Hit@k than the shipped report and fail `replay` spuriously -- a false alarm that
            # trains a reviewer to ignore the check. So `smiles` carries the canonical key, the
            # same thing the reference set carries, and the raw output stays in `smiles_raw`.
            raw = row.get("smiles") or ""
            row["smiles_raw"] = raw
            mk = accept_generated(raw) if raw else None
            key = mk.key if (mk is not None and mk.ok) else ""
            row["smiles"] = key
            # Emitted explicitly as well: the verifier prefers `molkey` over any spelling of
            # `smiles`, so naming it leaves the comparison independent of alias ordering.
            row["molkey"] = key
            row["molkey_semantics"] = "canonical_mol_key"
            n_rows += 1
            dst.write(json_dumps_strict(row, sort_keys=True, default=str) + "\n")
    if n_rows and not n_with_ref:
        raise BridgeError(
            f"no row in {package_path} matched a reference set. Writing the stream anyway would "
            "leave the reviewer's replay and product-bytes checks with nothing to examine, and "
            "they would skip rather than pass -- but silently, one layer down. Check that the "
            "reference manifest covers these queries.")
    return {"path": out_path, "n_rows": n_rows, "n_rows_with_reference_set": n_with_ref,
            "n_rows_without_reference_set": n_rows - n_with_ref}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """`bin/covf score CONFIG PREDICTIONS` and `bin/covf replay CONFIG RUN_DIR`."""
    import argparse
    from .inference import load_config

    ap = argparse.ArgumentParser(
        prog="python -m covalentformer_model.writer_bridge",
        description="Score a stored stream, or re-derive a shipped run's metrics.")
    sub = ap.add_subparsers(dest="op", required=True)

    p_sc = sub.add_parser("score", help="T1/T2 at every k from ONE stored stream")
    p_sc.add_argument("--config", required=True, help="covf config JSON")
    p_sc.add_argument("--predictions", required=True, help="predictions.jsonl to score")
    p_sc.add_argument("--manifest", help="reference manifest (overrides the config)")
    p_sc.add_argument("--generation-manifest", help="the run's manifest_skeleton.json")
    p_sc.add_argument("--out", help="output directory")

    p_rp = sub.add_parser("replay", help="re-derive a shipped run's metrics from its own files")
    p_rp.add_argument("--config", required=True, help="covf config JSON")
    p_rp.add_argument("--run", required=True, help="a run directory written by `covf infer`")
    p_rp.add_argument("--manifest", help="reference manifest (overrides the config)")
    p_rp.add_argument("--out", help="output directory (default: <run>/replay)")

    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    if a.op == "score":
        man = a.manifest or _reference_manifest_from_config(cfg)
        out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.predictions)), "score")
        res = score(a.predictions, man, out, k_values=cfg.k_values,
                    generation_manifest_path=a.generation_manifest)
    else:
        run_dir = os.path.abspath(a.run)
        preds = os.path.join(run_dir, "predictions.jsonl")
        gen = os.path.join(run_dir, "manifest_skeleton.json")
        for path, what in ((preds, "predictions.jsonl"), (gen, "manifest_skeleton.json")):
            if not os.path.exists(path):
                raise BridgeError(
                    f"{run_dir} is not a run directory: no {what}. Replay re-derives metrics from "
                    "a run's OWN stored stream; it does not generate anything.")
        man = a.manifest or _reference_manifest_from_config(cfg)
        out = a.out or os.path.join(run_dir, "replay")
        res = score(preds, man, out, k_values=cfg.k_values, generation_manifest_path=gen)
        res["replayed_from"] = run_dir
        # A replay that silently differs from the shipped report is the thing replay exists to
        # catch, so compare rather than just recompute.
        shipped = os.path.join(run_dir, "score", "report.json")
        if os.path.exists(shipped):
            res["agrees_with_shipped"] = _reports_agree(shipped, res["report_json"])

    print(json_dumps_strict(res, indent=2, sort_keys=True, default=str))
    return 0


def _reports_agree(shipped_path: str, replayed_path: str) -> dict:
    """Compare the metric rows of two reports, ignoring paths and timestamps."""
    def rows(path):
        with open(path) as fh:
            rep = json_load_strict(fh)
        out = {}
        for t in rep.get("tables") or []:
            for r in t.get("rows") or []:
                key = (t["table_id"], r.get("method"), r.get("k"), r.get("query_id"))
                out[str(key)] = {k: v for k, v in r.items()
                                 if k not in ("method", "k", "query_id")}
        return out
    a, b = rows(shipped_path), rows(replayed_path)
    diffs = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return {"agree": not diffs, "n_rows": len(a), "n_differing": len(diffs),
            "examples": diffs[:10]}


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------------------------
# Reference eligibility -- the scored denominator
# ---------------------------------------------------------------------------------------------
#
# 3 of the 16 development queries had EXCLUSIVELY disconnected reference products: every
# reference failed accept_generated, so no generation could ever match them. They contributed
# three guaranteed misses to every arm's denominator, identically -- which is why no arm looked
# wrong and why it took a reviewer to find.
#
# Same rule as the zero-denominator work, in a new costume. That one was a denominator of zero;
# this is a denominator of three that cannot be hit. Both yield an arithmetically correct rate
# that means something other than its label.
#
# EXCLUSIONS ARE A FUNCTION, NOT A LIST. One implementation applied separately to each artifact,
# because the answer is a property of the artifact and not of the corpus. Measured: DEV_QUERIES
# excludes {doc_120830, doc_15926, doc_37284}; matched_core_dev_v1 excludes five, overlapping in
# two. Both are correct for their own panel, and a list copied between them is wrong for whichever
# did not produce it. "The three impossible papers" was never a fact about the corpus.

ELIGIBILITY_RULE = ("a reference is recoverable iff covalentformer_eval.molkey.accept_generated "
                    "passes it; a query is eligible iff at least one of its references is "
                    "recoverable. Applied per artifact, never copied between artifacts.")

#: Fragments that are counterions rather than the species of interest. Used ONLY to classify an
#: exclusion for reporting -- never to strip anything. Desalting is out of scope, and for a
#: quaternary ammonium it would also be WRONG: removing the iodide changes the charge state
#: rather than removing a spectator. Those are different grounds and the weaker one is "out of
#: scope"; record both.
#: THE CRITERION, stated, because a list is not one.
#:
#: A disconnected record is a FORMULATION artifact if every fragment but one comes from how the
#: compound was salted, solvated or co-crystallised. It is an EXTRACTION OR ENCODING error if two
#: or more fragments are substantive species. Applied per molecule by either owner independently.
#:
#: I first adopted this set to match the data owner's republished count, on the grounds that they
#: had given me "a rule". They gave a PROCEDURE -- enumerate the minor fragments actually present
#: in the panel -- which is CIRCULAR with respect to what it measures: if a fragment counts as a
#: counterion because it recurs, "likely extraction defect" can only ever hold RARE fragments.
#: Frequency is a good PROXY (there are only ~20 pharmaceutically common counterions), which is
#: why their list is right even though the procedure does not establish it.
#:
#: SINGLE COPY: imported from the evaluator, which is the lower layer, so the scoring cascade and
#: this report cannot drift into classifying the same molecule differently. Used ONLY to classify
#: an exclusion for reporting -- never to strip anything. Desalting is out of scope, and for a
#: quaternary ammonium it would also be WRONG: removing the iodide changes the charge state rather
#: than removing a spectator. Those are different grounds; record both.
#:
#: OPEN: the list's completeness is the residual risk. A fragment not on it is "unrecognised",
#: which is NOT evidence of an extraction defect -- only the absence of a formulation explanation.
from covalentformer_eval.scoring.cascade import FORMULATION_FRAGMENTS as _COUNTERIONS


def _heavy_atoms(frag: str) -> int:
    """Heavy-atom count, because STRING LENGTH IS NOT MOLECULAR SIZE.

    Caught by my own test minutes after writing this: `max(frags, key=len)` picks `[I-]` (four
    characters, ONE atom) over `CCN` (three characters, three atoms), so the counterion becomes
    the "largest fragment" and the real molecule gets reported as the salt. It happened to give
    the right answer on the development panel only because those molecules are 44-60 characters
    against a 2-4 character counterion -- correct on the data at hand and wrong in general, which
    is the same class of defect as everything else this week.
    """
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(frag, sanitize=False)
        if m is not None:
            return m.GetNumAtoms()
    except Exception:                                          # noqa: BLE001
        pass
    # No silent fallback to the broken measure: an uncountable fragment sorts last rather than
    # being compared on a scale that does not mean what the name says.
    return -1


def classify_disconnected(smiles: str) -> dict:
    """Why a disconnected reference is disconnected, for the exclusion report.

    Returns ``counterion_only`` when every fragment but the largest is a recognised counterion.
    The complement is deliberately named ``not_counterion_only`` rather than "extraction defect":
    this function cannot tell a bad extraction from an unusual-but-real multi-component species,
    and claiming the stronger label would be an assertion it has no evidence for.
    """
    frags = [f for f in (smiles or "").split(".") if f]
    if len(frags) < 2:
        return {"n_fragments": len(frags), "counterion_only": False,
                "note": "not disconnected; this classifier does not apply"}
    # IDENTIFY THE COUNTERIONS, DO NOT INFER THEM FROM SIZE.
    #
    # Keying on the largest fragment assumed a counterion is always the smaller piece. Tartaric
    # acid is 10 heavy atoms and beats a small drug, so a genuine tartrate salt was reported with
    # the DRUG as the unrecognised fragment. Same size assumption as the [I-] bug, pointed the
    # other way -- once by string length, once by atom count, and wrong both times because size
    # was never the property that makes something a counterion.
    #
    # A record is a salt iff exactly one fragment is NOT a recognised counterion. Two or more
    # substantive fragments is the genuine multi-component case.
    unknown = sorted(f for f in frags if f not in _COUNTERIONS)
    largest = max(frags, key=_heavy_atoms)
    species = unknown[0] if len(unknown) == 1 else None
    rest = [f for f in frags if f != (species or largest)]
    return {
        "n_fragments": len(frags),
        "largest_fragment": largest,
        "species_fragment": species,
        "other_fragments": rest,
        "counterion_only": len(unknown) == 1,
        "unrecognised_fragments": unknown if len(unknown) != 1 else [],
        "n_substantive_fragments": len(unknown),
        "note": ("exactly one fragment is not a recognised counterion, so this is its salt"
                 if len(unknown) == 1 else
                 "carries a fragment this classifier does not recognise as a counterion; that is "
                 "NOT a positive finding of an extraction defect, only the absence of a salt "
                 "explanation"),
    }


def reference_eligibility(queries: Sequence[dict], *, ref_field: str = "reference_products",
                          id_field: str = "query_id") -> dict:
    """Which queries can be scored at all, keyed on ``query_id``.

    KEYED ON query_id, NOT paper_id. Eligibility is a property of a query's reference set. On the
    16-query development panel the two are 1:1, which is the reason to key on the query rather
    than a reason it does not matter -- paper_id passes every test writable today and breaks
    silently on the first paper carrying two queries.
    """
    from covalentformer_eval.molkey import accept_generated

    per_query, excluded, n_salt, n_other = {}, [], 0, 0
    for q in queries:
        qid = q.get(id_field)
        if not qid:
            raise BridgeError(f"a query carries no {id_field}; eligibility is keyed on it")
        refs = [s for s in (q.get(ref_field) or []) if s]
        bad = []
        for s in refs:
            mk = accept_generated(s)
            if not mk.ok:
                cls = classify_disconnected(s)
                bad.append({"smiles": s, "reason": mk.reason, **cls})
                if cls.get("counterion_only"):
                    n_salt += 1
                else:
                    n_other += 1
        n_ok = len(refs) - len(bad)
        per_query[qid] = {
            "paper_id": q.get("paper_id"),
            "n_references": len(refs),
            "n_recoverable": n_ok,
            "eligible": bool(n_ok),
            "excluded_references": bad,
        }
        if not n_ok and refs:
            excluded.append(qid)
    return {
        "rule": ELIGIBILITY_RULE,
        "keyed_on": id_field,
        "n_queries": len(queries),
        "n_eligible": sum(1 for v in per_query.values() if v["eligible"]),
        "excluded_query_ids": sorted(excluded),
        "excluded_paper_ids": sorted(per_query[q]["paper_id"] for q in excluded
                                     if per_query[q].get("paper_id")),
        # BOTH SIDES, even when one is empty. A category whose complement is never printed is how
        # the next panel's first genuine extraction defect gets filed as a salt.
        "excluded_references_counterion_only": n_salt,
        "excluded_references_not_counterion_only": n_other,
        "salt_note": (f"{n_salt} of {n_salt + n_other} excluded references are counterion-only. "
                      "NOTHING WAS DESALTED: desalting is out of scope, and for a quaternary "
                      "ammonium it would also be incorrect, since removing the counterion changes "
                      "the charge state rather than removing a spectator. Those are two different "
                      "grounds and the weaker one is 'out of scope'."),
        "per_query": per_query,
    }


def assert_exclusions_match(published: Sequence[str], computed: Sequence[str], *,
                            source: str) -> dict:
    """The published list is the source of membership; the chemistry is the check. Raise, never
    reconcile.

    If the published list says exclude and ``accept_generated`` says recoverable, or the reverse,
    we do not know which is wrong -- and scoring a denominator neither side chose is the defect
    being fixed. So this stops the run rather than taking either side.
    """
    pub, comp = set(published), set(computed)
    if pub != comp:
        raise BridgeError(
            f"exclusion list from {source} disagrees with what accept_generated says about the "
            f"references actually being scored. Published-only: {sorted(pub - comp)}; "
            f"computed-only: {sorted(comp - pub)}. One list is the source of membership and the "
            "chemistry is the check; a disagreement means one of them is stale, and neither "
            "answer may be used. Regenerate the published list FOR THIS ARTIFACT -- exclusions "
            "are a function applied per artifact, never a list copied between them.")
    return {"source": source, "n_excluded": len(pub), "excluded": sorted(pub), "agrees": True}
