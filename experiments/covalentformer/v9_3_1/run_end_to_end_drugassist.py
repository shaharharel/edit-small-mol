#!/usr/bin/env python
"""DrugAssist-7B over the SAME 48 mode-A design problems, through the same writer and evaluator.

WHY THIS IS SPLIT INTO TWO OPERATIONS. DrugAssist's weights live on ai-gpu (a V100); the D5K
reference corpus does not, and shipping the corpus to a GPU box to name 48 queries would put the
references on the same machine as the generator for no reason. So:

    export    (needs the corpus, runs here)   the 48 queries and their reference manifest
    generate  (needs the weights, runs there) K accounted attempts per query, as JSONL
    score     (needs the corpus, runs here)   the SAME writer and the SAME evaluator CLI

The GPU box therefore never sees a reference product. That is a property of the split, not a
promise: `export` writes parent SMILES and nothing else, and `score` reads the attempt JSONL back
without ever sending anything to the generator.

QUERY IDENTITY. This uses ``baselines.ids.stable_query_id`` -- the content-addressed scheme the
rule baselines use -- NOT the positional ``q0000`` names that run_end_to_end_mol2mol.py writes. A
positional name does not bind to a parent, so two streams named that way cannot be joined and a
join on query_id silently returns nothing. The 48 problems are the same problems either way; only
the mol2mol stream's names need a map to reach them.

MODE A, AND WHAT THAT FORBIDS. These 48 problems carry a parent and no objective. DrugAssist is
therefore scored on the same task as mol2mol, random_edit and frequent_edit, and on a DIFFERENT
task from any goal-conditioned model. A mode-A number must never be put head to head with a
mode-B one.

Usage:
    # here
    PYTHONPATH=src python experiments/covalentformer/v9_3_1/run_end_to_end_drugassist.py export \
        --queries-from data/baselines/e2e_rules/manifest.json --out /tmp/da_queries.json
    # on ai-gpu
    PYTHONPATH=src python .../run_end_to_end_drugassist.py generate \
        --queries da_queries.json --weights ~/_lm_checkpoints_baselines/blazerye__DrugAssist-7B \
        --attempts 50 --device cuda --dtype float16 --out da_attempts.jsonl
    # here
    PYTHONPATH=src python .../run_end_to_end_drugassist.py score \
        --attempts da_attempts.jsonl --queries-from data/baselines/e2e_rules/manifest.json \
        --out data/baselines/e2e_drugassist
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if os.path.isdir(os.path.join(REPO, "src")):
    sys.path.insert(0, os.path.join(REPO, "src"))

#: Default method. This runner is METHOD-AGNOSTIC: every step below goes through the adapter
#: registry (`ad.get`) and the generic HF causal backend, so the only thing that was ever
#: DrugAssist-specific was this constant. `--method` overrides it, and the default is left at
#: drugassist so the shipped stream reproduces byte-for-byte from the command already on record.
#: The filename is kept despite now driving any registered LM, because the review package cites
#: this exact path as the DrugAssist run's provenance and a rename would break that citation.
DEFAULT_METHOD_ID = "drugassist"
METHOD_ID = DEFAULT_METHOD_ID            # rebound from --method in main(); see _set_method
EVALUATOR_COMMIT_OF_RECORD = "bfdbd1ad7b0c57d67d31192625be0e3e84027a84"
CONDITION = "direct"
SEED = 20261225          # the seed the other two 50-attempt streams ran under
DECODING_CONFOUND = (
    "DECODING SETTINGS ARE OURS, NOT UPSTREAM'S. blazerye/DrugAssist-7B publishes no recommended "
    "sampling configuration (model card and generation_config.json checked at revision 83337f83), "
    "so temperature 0.7 / top_p 0.9 / top_k 40 are this harness's choice. A weak DrugAssist "
    "result may therefore be ours and not the model's. Recorded on the stream rather than left to "
    "be inferred from a default.")


def _set_method(name: str) -> None:
    """Rebind the module-level method id, validating it against the registry first.

    Validated here rather than at use: an unknown id would otherwise surface deep inside
    generation as a confusing AttributeError after a 28 GB model load.
    """
    global METHOD_ID
    from sarsmith_eval.baselines.lm import adapters as ad
    try:
        ad.get(name)
    except Exception as exc:                                             # noqa: BLE001
        raise SystemExit("unknown method %r: %s" % (name, exc))
    METHOD_ID = name


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=REPO, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------------------------------
# export -- the 48 queries, parents only
# ------------------------------------------------------------------------------------------

def op_export(a) -> int:
    """Read the already-scored rules manifest and re-emit JUST the model-visible fields.

    Reusing that manifest rather than re-running ``pick_problems`` is deliberate: the population
    must be IDENTICAL to the one the other three methods were scored on, and re-deriving it would
    make that a hope about determinism instead of a fact about a file.
    """
    man = json.load(open(a.queries_from))
    queries = man["queries"]
    if len(queries) != a.n_queries:
        print(f"REFUSED: {a.queries_from} holds {len(queries)} queries, expected {a.n_queries}")
        return 2

    from sarsmith_eval.baselines.ids import stable_query_id

    out, rederived = [], 0
    for qid in sorted(queries):
        q = queries[qid]
        want = stable_query_id(q["parent_smiles"], paper_id=q.get("paper_id"),
                               episode_uid=q.get("episode_uid"))
        if want == qid:
            rederived += 1
        # Only these three fields cross to the generator. paper_id and episode_uid stay here:
        # they are accounting, and a paper id in a prompt is a retrieval cue.
        out.append({"query_id": qid, "parent_smiles": q["parent_smiles"], "mode": "A"})
    print(f"query ids that re-derive from their own (parent, paper, episode): "
          f"{rederived}/{len(queries)}")
    if rederived != len(queries):
        print("  NOTE: the source manifest uses positional ids; this export carries them through "
              "unchanged so the stream stays joinable to its own manifest.")

    payload = {"source_manifest": os.path.relpath(a.queries_from, REPO),
               "source_manifest_sha256": _sha256(a.queries_from),
               "n_queries": len(out), "mode": "A", "seed": SEED,
               "exported_fields": ["query_id", "parent_smiles", "mode"],
               "withheld_fields": ["paper_id", "episode_uid", "parent_key", "n_reference",
                                   "pair_rows", "paper_products", "series_members"],
               "queries": out}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
    print(f"wrote {len(out)} queries to {a.out} (parents only; no reference product crosses over)")
    return 0


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------
# generate -- real weights, on the GPU box
# ------------------------------------------------------------------------------------------


def _queries_provenance(payload) -> dict:
    """Provenance of --queries, for either shape it legitimately arrives in.

    `export` emits a dict carrying source_manifest; a delivered panel is a bare LIST of
    records and has no provenance block at all. Calling .get() on the list raised
    AttributeError AFTER a full 2,300-attempt generation had succeeded, destroying the run
    record for work that was already done. The absence of a manifest is now recorded as an
    absence with its reason, which is the true statement, instead of being a crash.
    """
    if isinstance(payload, dict):
        return {"queries_source_manifest": payload.get("source_manifest"),
                "queries_source_manifest_sha256": payload.get("source_manifest_sha256"),
                "queries_source_basis": "source_manifest block read from the queries payload"}
    n = len(payload) if isinstance(payload, (list, tuple)) else "unknown"
    return {"queries_source_manifest": None,
            "queries_source_manifest_sha256": None,
            "queries_source_basis":
                "queries arrived as a bare list of %s records; this shape carries no "
                "source_manifest block, so provenance is the queries_sha256 above" % n}

def op_generate(a) -> int:
    import torch
    from sarsmith_eval.baselines.lm import adapters as ad
    from sarsmith_eval.baselines.lm.backends import HFCausalBackend
    from sarsmith_eval.generation.interface import GenerationQuery, Mode

    payload = json.load(open(a.queries))
    queries = payload["queries"]
    print(f"queries: {len(queries)}  attempts/query: {a.attempts}  "
          f"total scheduled: {len(queries) * a.attempts}")

    # Resolve the mode ONCE, from a required flag, and refuse BEFORE the 28 GB load rather than
    # raising mid-generation. A Mode B query whose row carries no objective would otherwise
    # KeyError after the model is resident, and this file already exists partly because an
    # AttributeError after a completed 2,300-attempt generation destroyed that run's record.
    _MODE = {"A": Mode.A, "B": Mode.B}[a.mode]
    if _MODE is Mode.B:
        missing = [q["query_id"] for q in queries
                   if not str(q.get("objective") or "").strip()]
        if missing:
            raise SystemExit(
                "REFUSING --mode B: %d of %d queries carry no objective (first: %s). Mode B "
                "renders the objective into the prompt; generating without it would produce a "
                "GOAL-BLIND stream under a goal-conditioned arm's name, which completes cleanly "
                "and scores cleanly. Use --mode A deliberately, or supply a panel with "
                "objectives." % (len(missing), len(queries), missing[0]))
    print(f"mode: {a.mode} (declared on the command line; no default exists)")

    spec = ad.get(METHOD_ID)
    ck = spec.checkpoint.checkpoint_id
    # The backend is pointed at a LOCAL directory, so the declared checkpoint id has to be passed
    # explicitly: the adapter refuses a backend whose id is not the one the method declares, and a
    # path is not an identity.
    backend = HFCausalBackend(a.weights, checkpoint_id=ck, device=a.device, dtype=a.dtype,
                              local_files_only=True)
    adapter = ad.LanguageModelAdapter(spec, backend)
    print(f"method={spec.method_id} checkpoint={ck}")
    print(f"decoding: {spec.decoding.to_generate_kwargs()}")

    t_load = time.time()
    _ = backend.model                       # force the load so it is timed on its own
    load_s = time.time() - t_load
    gpu = {}
    if a.device.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "total_bytes": p.total_memory,
               "compute_capability": f"{p.major}.{p.minor}"}
        torch.cuda.reset_peak_memory_stats()
    print(f"loaded in {load_s:.1f}s  gpu={gpu}")

    fh = open(a.out, "w")
    t0 = time.time()
    counts: Counter = Counter()
    n_done = 0
    for q in queries:
        gq = GenerationQuery(query_id=q["query_id"], mode=_MODE,
                             parent_smiles=q["parent_smiles"],
                             **({"goal_text": q["objective"]} if _MODE is Mode.B else {}))
        atts = adapter.run_query(gq, k=a.attempts, seed=SEED, condition_id=CONDITION)
        for att in atts:
            counts[att.status] += 1
            fh.write(json.dumps(asdict(att), sort_keys=True) + "\n")
        fh.flush()
        n_done += 1
        el = time.time() - t0
        print(f"  [{n_done}/{len(queries)}] {el:.0f}s  "
              f"({el / max(1, n_done * a.attempts):.2f}s/attempt)  {dict(counts)}", flush=True)
    fh.close()
    wall = time.time() - t0

    rec = {"method_id": METHOD_ID, "checkpoint_id": ck, "weights_dir": a.weights,
           "mode": a.mode,
           "mode_provenance": "declared_on_command_line",
           "mode_note": ("--mode is REQUIRED on generate with no default, so this value was read "
                         "from the invocation and cannot be an inherited default. The field "
                         "exists because the previous path hardcoded Mode.A while being cited as "
                         "the provenance for a Mode B stream."),
           "run_fingerprint": spec.run_fingerprint(), "condition_id": CONDITION, "seed": SEED,
           "attempts_per_query": a.attempts, "n_queries": len(queries),
           "attempts_total": sum(counts.values()), "status_counts": dict(counts),
           "decoding": asdict(spec.decoding), "decoding_confound": DECODING_CONFOUND,
           "device": a.device, "dtype": a.dtype, "batch_size": 1, "gpu": gpu,
           "load_seconds": round(load_s, 1), "wall_seconds": round(wall, 1),
           "torch": torch.__version__, "python": platform.python_version(),
           "platform": platform.platform(), "git_rev": _git_rev(),
           "queries_sha256": _sha256(a.queries), "attempts_path": a.out,
           **_queries_provenance(payload)}
    if a.device.startswith("cuda"):
        rec.update(peak_memory_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                   peak_memory_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                   peak_memory_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   peak_memory_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3))
    with open(a.out + ".run_record.json", "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    print(f"\n{sum(counts.values())} attempts in {wall:.0f}s -> {a.out}")
    print(json.dumps({k: v for k, v in rec.items() if "memory" in k or k == "status_counts"},
                     indent=1))
    return 0


# ------------------------------------------------------------------------------------------
# score -- the same writer, the same evaluator
# ------------------------------------------------------------------------------------------

def _as_attempt(d: dict):
    """Rebuild just enough of an LMAttempt for attempt_summary().

    The stored JSONL is `asdict(LMAttempt)`, so the fields are all present; reconstructing the
    dataclass directly would fail on any field the running code has added since the run, which
    is exactly the situation a replay has to survive.
    """
    from sarsmith_eval.baselines.lm.adapters import LMAttempt
    import dataclasses
    known = {f.name for f in dataclasses.fields(LMAttempt)}
    unknown = set(d) - known
    if unknown:
        # Loud, not silent: a field the current code does not know about means the stream was
        # written by a different version and the summary below may not describe it.
        print(f"  NOTE: stored attempt carries fields this code does not know: {sorted(unknown)}")
    return LMAttempt(**{k: v for k, v in d.items() if k in known})



GOAL_LINE = "Design goal:"


def _mode_checked_against_prompts(declared: str, atts) -> dict:
    """Reconcile the DECLARED mode with what the stored prompts actually contain.

    goal_blind was hardcoded True and mode hardcoded "A", neither conditioned on anything, so
    op_score asserted both for whatever it scored. For a mode-B run that is factually wrong and
    the consequence is not cosmetic: sequence_based.py gates on
    `self.goal_blind and mode in (Mode.B, Mode.C)` and composes the scored id as
    `<method>+goal_blind`, which files a model that was handed the objective verbatim as a
    goal-BLIND baseline -- turning "a model that received the objective still scored 0/46,
    below the echo-the-input null" into "a goal-blind baseline scored 0/46", which is a far
    weaker claim and the one nobody re-examines.

    The attempt rows carry NO mode field, so the declaration cannot be read off them. It is
    therefore checked against the evidence that IS in them: whether the rendered prompts carry
    the goal line. A declaration the prompts contradict is refused rather than recorded.
    """
    prompts = [a.get("prompt") or "" for a in atts]
    n_goal = sum(1 for t in prompts if GOAL_LINE in t)
    n = len(prompts)
    if declared == "B" and n_goal != n:
        raise SystemExit(
            "REFUSED: --mode B but only %d of %d stored prompts carry a %r line. Either the "
            "run was not goal-conditioned or the prompts were not stored; both make a mode-B "
            "claim unsupportable." % (n_goal, n, GOAL_LINE))
    if declared == "A" and n_goal:
        raise SystemExit(
            "REFUSED: --mode A but %d of %d stored prompts carry a %r line. A mode-A stream "
            "must not contain the objective." % (n_goal, n, GOAL_LINE))
    return {"mode": declared,
            "goal_blind": declared == "A",
            "mode_basis": "declared on the command line and CHECKED against the stored prompts: "
                          "%d of %d carry a %r line" % (n_goal, n, GOAL_LINE)}

def op_score(a) -> int:
    from sarsmith_eval import cli
    from sarsmith_eval.baselines import writers
    from sarsmith_eval.baselines.lm import adapters as ad

    man_src = json.load(open(a.queries_from))
    atts = [json.loads(l) for l in open(a.attempts) if l.strip()]
    _mode = _mode_checked_against_prompts(a.mode, atts)
    rec_path = a.attempts + ".run_record.json"
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
    print(f"attempts: {len(atts)}  run record: {'present' if rec else 'MISSING'}")

    # QUERY COVERAGE, stated rather than assumed. A query with no attempts does not error: it
    # becomes an empty row and Hit@k is computed over the full denominator, which is correct for
    # a complete run and indistinguishable from one for a PARTIAL one. A stream scored halfway
    # through generation therefore reports a real-looking Hit@50 over 48 problems while only
    # covering some of them -- the same shape as a join that silently matched a subset.
    #
    # An attempt naming a query the manifest does not have is a different and worse case: the
    # populations are not the same experiment, so it refuses rather than reporting coverage.
    _att_q = {a.get("query_id") for a in atts}
    _man_q = set(man_src.get("queries") or {})
    _unknown = sorted(_att_q - _man_q)
    if _unknown:
        raise SystemExit(
            "REFUSED: %d attempt query_id(s) are absent from the query manifest, so these are "
            "not the same population: %s" % (len(_unknown), _unknown[:5]))
    _covered = len(_att_q & _man_q)
    print("query coverage: %d/%d queries have attempts%s"
          % (_covered, len(_man_q),
             "" if _covered == len(_man_q) else
             "  <-- PARTIAL: %d queries have none, and their empty rows are counted in the "
             "denominator. Do not report this as a complete run."
             % (len(_man_q) - _covered)))

    # ---- re-derive the parse, on purpose and on the record -------------------------------
    #
    # The GENERATION is the evidence and is immutable; the PARSE is a derived view of it. This
    # run was generated while the product marker was matched case-sensitively, a defect
    # retracted on 2026-12-25. Scoring the stored statuses would publish a validity number that
    # is ~90% artifact of our own regex -- the exact error this project just retracted, shipped
    # knowingly the second time.
    #
    # So the parse is recomputed from `raw_text` with the current parser. Nothing about the
    # generation changes: same tokens, same seed, same checkpoint. What changes is which of
    # those generations we can read. Both the stored and the recomputed accounting go into the
    # manifest, because the delta IS a finding and hiding it would waste it.
    reparse_delta = None
    if not a.no_reparse:
        from sarsmith_eval.baselines.lm.parsing import parse_generation
        before_st = Counter(d.get("status") for d in atts)
        before_ti = Counter(d.get("parse_tier") for d in atts)
        changed = 0
        for d in atts:
            raw = d.get("raw_text")
            if raw is None:
                continue                      # nothing to re-read; leave the row exactly as is
            pg = parse_generation(raw)
            if (d.get("status"), d.get("parse_tier")) != (pg.status, pg.tier):
                changed += 1
            d["status"], d["parse_tier"] = pg.status, pg.tier
            d["parse_reason"] = pg.reason or ""
            d["product_smiles_raw"] = pg.smiles or pg.smiles_raw or ""
            if pg.strategy:
                d["generated_strategy"] = pg.strategy
        after_st = Counter(d.get("status") for d in atts)
        after_ti = Counter(d.get("parse_tier") for d in atts)
        reparse_delta = {
            "why": "Generated under a case-SENSITIVE product-marker match, a defect retracted "
                   "2026-12-25. The generation is unchanged; only which generations we can read "
                   "has changed.",
            "parser_commit": _git_rev(), "rows_whose_parse_changed": changed,
            "status_before": dict(sorted(before_st.items())),
            "status_after": dict(sorted(after_st.items())),
            "tier_before": dict(sorted((str(k), v) for k, v in before_ti.items())),
            "tier_after": dict(sorted((str(k), v) for k, v in after_ti.items())),
        }
        print("REPARSED %d of %d rows: status %s -> %s" %
              (changed, len(atts), dict(sorted(before_st.items())),
               dict(sorted(after_st.items()))))

    spec = ad.get(METHOD_ID)
    ck = rec.get("checkpoint_id") or spec.checkpoint.checkpoint_id
    budget = rec.get("attempts_per_query") or a.budget

    # ---- the SAME writer the rule and mol2mol streams went through -----------------------
    stream = writers.PredictionStream(
        method_id=METHOD_ID, checkpoint=ck, condition_id=CONDITION,
        seed=rec.get("seed", SEED), budget=budget, is_stand_in=False,
        policy_disclosure=DECODING_CONFOUND)
    for d in atts:
        stream.add(d)
    os.makedirs(a.out, exist_ok=True)
    preds = os.path.join(a.out, "predictions.jsonl")
    raw = os.path.join(a.out, "raw_log.jsonl")
    wrote = writers.write_streams([stream], preds, raw)
    print(f"writer accepted {wrote['n_rows']} rows (stand_in={wrote['any_stand_in']})")

    # ---- the manifest: the SAME references, by construction ------------------------------
    qmeta = {q: {k: v for k, v in meta.items()}
             for q, meta in man_src["queries"].items()}
    manifest = writers.build_manifest(
        [stream], qmeta, budget=budget, source="real", pair_rows=man_src["pair_rows"],
        series_members=man_src.get("series_members"),
        paper_products=man_src.get("paper_products"),
        primary_condition=CONDITION,
        method_specs={METHOD_ID: {
            "family": "instruction-tuned chemical language model (Llama-2 derivative)",
            "checkpoint": ck, "device": rec.get("device", "cuda"),
            "dtype": rec.get("dtype", "float16"),
            "goal_blind": _mode["goal_blind"], "mode": _mode["mode"],
            "mode_basis": _mode["mode_basis"],
            "decoding_confound": DECODING_CONFOUND}})
    # The reference-resolution keys the evaluator reads. Copied from the source manifest rather
    # than defaulted, so this stream resolves references exactly as the streams it is compared to.
    manifest["reference_paper_key"] = man_src.get("reference_paper_key", "paper_id")
    manifest["reference_episode_key"] = man_src.get("reference_episode_key", "episode_uid")
    manifest["merge_reference_papers"] = man_src.get("merge_reference_papers", False)
    manifest["profile"] = man_src.get("profile", "production")
    manifest["k_values"] = man_src.get("k_values", [1, 10, 50])
    manifest["evaluator_commit"] = _git_rev()
    from sarsmith_eval.baselines.provenance import generator_record
    manifest["generator"] = generator_record(REPO, __file__)

    # Comparability is MEASURED by the shared helper, so this runner and the rules runner
    # cannot drift in how they establish it -- the rules stream shipped once with no identity
    # block at all because this measurement lived only here.
    from sarsmith_eval.baselines.provenance import scoring_path_identity
    manifest["scoring_path_identity"] = scoring_path_identity(
        REPO, EVALUATOR_COMMIT_OF_RECORD, _git_rev(), manifest)
    _spi = manifest["scoring_path_identity"]
    print("scoring path: " + ("byte-identical to %s" % EVALUATOR_COMMIT_OF_RECORD[:8]
                              if _spi["identical"] else _spi["what_this_means"][:160]))

    # Parse/status accounting over the attempts AS SCORED -- i.e. after the re-parse above, so
    # the tier split describes the stream the numbers come from and not the one on disk.
    #
    # This computation was deleted by my own edit when the private scoring-path block was
    # replaced with the shared helper: the replaced span reached past the block being removed and
    # took `tiers` with it. Caught by a NameError on the next score, not by any test, because no
    # test runs op_score end to end.
    tiers = ad.attempt_summary([_as_attempt(d) for d in atts])
    manifest["parse_accounting"] = tiers
    manifest["parse_rederived"] = reparse_delta
    manifest["parse_accounting_note"] = (
        "`ok` counts generations the PARSER accepted. tiers.tier3_sole_candidate is a fallback "
        "that takes a lone parseable candidate from a generation whose product marker was not "
        "matched. Do NOT read that count as format non-compliance without checking the marker "
        "case first: measured on this model, 94 of 100 such rows DID carry the field and "
        "differed only in case, which was our regex's defect and is now fixed. Quote validity "
        "alongside this split, and quote the split alongside what caused it.")
    print("parse tiers: " + json.dumps(tiers.get("tiers", {}), sort_keys=True))

    man_path = os.path.join(a.out, "manifest.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

    # ---- the SAME evaluator CLI ----------------------------------------------------------
    report_dir = os.path.join(a.out, "report")
    result = cli.run(preds, man_path, report_dir)
    print(json.dumps(result, indent=1, sort_keys=True, default=str))

    summary = {"checkpoint": ck, "run_record": rec, "report_dir": report_dir,
               "predictions": preds, "decoding_confound": DECODING_CONFOUND,
               "mode": _mode["mode"], "mode_basis": _mode["mode_basis"], "result": {k: v for k, v in result.items() if k != "rows"}}
    with open(os.path.join(a.out, "E2E_SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True, default=str)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)

    e = sub.add_parser("export")
    e.add_argument("--queries-from", default="data/baselines/e2e_rules/manifest.json")
    e.add_argument("--n-queries", type=int, default=48)
    e.add_argument("--out", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--queries", required=True)
    g.add_argument("--weights", required=True)
    g.add_argument("--attempts", type=int, default=50)
    g.add_argument("--device", default="cuda")
    g.add_argument("--dtype", default="float16")
    g.add_argument("--out", required=True)
    # REQUIRED, no default. op_generate hardcoded Mode.A while the E1Dev DrugAssist stream it is
    # cited as the provenance for is Mode B on 2,300 of 2,300 attempts -- so the manifest's
    # `generator` sha256 matched a file that could not have produced those attempts, which reads
    # as provenance and is worse than a missing field. A goal-conditioned arm generated through
    # the old path would have emitted prompts with NO objective, completed cleanly, parsed
    # cleanly and scored cleanly as a comparator to the trained arms. A default cannot
    # distinguish "not set" from "set to A", so there is none: the mode is always a read value.
    g.add_argument("--mode", required=True, choices=("A", "B"),
                   help="A: parent only. B: parent plus the objective. Never pooled.")
    g.add_argument("--method", default=DEFAULT_METHOD_ID)

    s = sub.add_parser("score")
    s.add_argument("--attempts", required=True)
    # No default: this selects the QUERY POPULATION. The former default pointed at the
    # Mode A legacy manifest (48 parents), which shares ZERO query_ids with the Mode B
    # E1Dev panel (46), so scoring a Mode B stream with it compared two disjoint
    # populations. The join gate refuses that, but a default that can only ever be wrong
    # for current work is a trap, not a convenience. Mode A and Mode B are never pooled.
    s.add_argument("--queries-from", required=True)
    # No default: a mode that defaults cannot distinguish "not set" from "set to A",
    # and the attempt rows carry no mode field to fall back on. Checked against the
    # stored prompts, so a wrong declaration is refused rather than recorded.
    s.add_argument("--mode", required=True, choices=("A", "B"))
    s.add_argument("--out", required=True)
    s.add_argument("--method", default=DEFAULT_METHOD_ID)
    s.add_argument("--no-reparse", action="store_true",
                   help="score the stored statuses verbatim. Only for reproducing a historical "
                        "scoring; the stored parse for this run carries a known marker defect.")
    s.add_argument("--budget", type=int, default=50,
                   help="fallback per-query budget when the run record is missing")

    a = ap.parse_args()
    if getattr(a, "method", None):
        _set_method(a.method)
    return {"export": op_export, "generate": op_generate, "score": op_score}[a.op](a)


if __name__ == "__main__":
    raise SystemExit(main())
