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
    from covalentformer_eval.baselines.lm import adapters as ad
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

    from covalentformer_eval.baselines.ids import stable_query_id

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

def op_generate(a) -> int:
    import torch
    from covalentformer_eval.baselines.lm import adapters as ad
    from covalentformer_eval.baselines.lm.backends import HFCausalBackend
    from covalentformer_eval.generation.interface import GenerationQuery, Mode

    payload = json.load(open(a.queries))
    queries = payload["queries"]
    print(f"queries: {len(queries)}  attempts/query: {a.attempts}  "
          f"total scheduled: {len(queries) * a.attempts}")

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
        gq = GenerationQuery(query_id=q["query_id"], mode=Mode.A,
                             parent_smiles=q["parent_smiles"])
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
           "run_fingerprint": spec.run_fingerprint(), "condition_id": CONDITION, "seed": SEED,
           "attempts_per_query": a.attempts, "n_queries": len(queries),
           "attempts_total": sum(counts.values()), "status_counts": dict(counts),
           "decoding": asdict(spec.decoding), "decoding_confound": DECODING_CONFOUND,
           "device": a.device, "dtype": a.dtype, "batch_size": 1, "gpu": gpu,
           "load_seconds": round(load_s, 1), "wall_seconds": round(wall, 1),
           "torch": torch.__version__, "python": platform.python_version(),
           "platform": platform.platform(), "git_rev": _git_rev(),
           "queries_sha256": _sha256(a.queries), "attempts_path": a.out,
           "queries_source_manifest": payload.get("source_manifest"),
           "queries_source_manifest_sha256": payload.get("source_manifest_sha256")}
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
    from covalentformer_eval.baselines.lm.adapters import LMAttempt
    import dataclasses
    known = {f.name for f in dataclasses.fields(LMAttempt)}
    unknown = set(d) - known
    if unknown:
        # Loud, not silent: a field the current code does not know about means the stream was
        # written by a different version and the summary below may not describe it.
        print(f"  NOTE: stored attempt carries fields this code does not know: {sorted(unknown)}")
    return LMAttempt(**{k: v for k, v in d.items() if k in known})


def op_score(a) -> int:
    from covalentformer_eval import cli
    from covalentformer_eval.baselines import writers
    from covalentformer_eval.baselines.lm import adapters as ad

    man_src = json.load(open(a.queries_from))
    atts = [json.loads(l) for l in open(a.attempts) if l.strip()]
    rec_path = a.attempts + ".run_record.json"
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
    print(f"attempts: {len(atts)}  run record: {'present' if rec else 'MISSING'}")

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
        from covalentformer_eval.baselines.lm.parsing import parse_generation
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
            "dtype": rec.get("dtype", "float16"), "goal_blind": True,
            "decoding_confound": DECODING_CONFOUND}})
    # The reference-resolution keys the evaluator reads. Copied from the source manifest rather
    # than defaulted, so this stream resolves references exactly as the streams it is compared to.
    manifest["reference_paper_key"] = man_src.get("reference_paper_key", "paper_id")
    manifest["reference_episode_key"] = man_src.get("reference_episode_key", "episode_uid")
    manifest["merge_reference_papers"] = man_src.get("merge_reference_papers", False)
    manifest["profile"] = man_src.get("profile", "production")
    manifest["k_values"] = man_src.get("k_values", [1, 10, 50])
    manifest["evaluator_commit"] = _git_rev()

    # ---- comparability with the three streams scored at the commit of record --------------
    #
    # This stream is scored LATER than bfdbd1ad, so its evaluator_commit differs. That is a fact
    # and is recorded as one; writing bfdbd1ad here would be a lie. What makes the comparison
    # valid is not the commit label but whether the SCORING PATH moved, so that is MEASURED here
    # rather than asserted -- and if it did move, the field says so loudly instead of quietly
    # recording a hash a reader would assume meant equivalence.
    _SCORING_PATH = ("src/covalentformer_eval/cli.py", "src/covalentformer_eval/io",
                     "src/covalentformer_eval/report", "src/covalentformer_eval/scoring",
                     "src/covalentformer_eval/generation", "src/covalentformer_eval/references",
                     "src/covalentformer_eval/molkey.py")
    try:
        diff = subprocess.run(
            ["git", "diff", "--stat", "%s..HEAD" % EVALUATOR_COMMIT_OF_RECORD, "--"]
            + list(_SCORING_PATH), cwd=REPO, capture_output=True, text=True).stdout.strip()
    except Exception as exc:                                             # noqa: BLE001
        diff = "COULD NOT MEASURE: %s" % exc
    # A path-level diff is necessary but not sufficient to decide comparability: what matters is
    # the code this stream actually EXECUTES. `scoring/cascade.py` is imported by cli.py but only
    # reached through T5, which is gated on a `mol1` block. These baseline streams carry none, so
    # the cascade is unreachable for them -- recorded as the measured facts that establish it
    # (no mol1, no T5 table) rather than as a reassurance, and WITHOUT narrowing the compared
    # path list, because weakening a check to obtain a pass is how the check stops meaning
    # anything.
    moved = [ln.split("|")[0].strip() for ln in (diff or "").splitlines() if "|" in ln]
    unreachable = {
        "cascade_reachable_for_this_stream": bool(manifest.get("mol1")),
        "why": ("scoring/cascade.py is reached only via T5, which cli.py gates on a `mol1` block "
                "(`if mol1 in (None, [], {}): return [], [], []`). This manifest carries "
                "mol1=%r and the report contains no T5 table, so no cascade code runs for this "
                "stream." % (manifest.get("mol1"),)),
    } if moved and all(m.endswith("cascade.py") for m in moved) else None
    manifest["scoring_path_identity"] = {
        "commit_of_record": EVALUATOR_COMMIT_OF_RECORD,
        "scored_at": _git_rev(),
        "paths_compared": list(_SCORING_PATH),
        "git_diff_stat": diff or "",
        "files_that_moved": moved,
        "executed_path_unaffected": unreachable,
        "identical": diff == "",
        "what_this_means": (
            "The three streams scored at the commit of record and this one were produced by a "
            "byte-identical scoring path, so the Hit@k figures are comparable despite the "
            "different commit labels. If `identical` is false, they are NOT comparable and the "
            "diff above names what moved."
            if diff == "" else
            "THE SCORING PATH MOVED between the commit of record and this scoring run. These "
            "Hit@k figures are NOT directly comparable with the streams scored at "
            "the commit of record. The diff above names what changed."),
    }
    if diff and unreachable is not None:
        print("scoring path differs from %s ONLY in %s, which this stream never executes "
              "(mol1=%r, no T5): Hit@k remain comparable."
              % (EVALUATOR_COMMIT_OF_RECORD[:8], ", ".join(moved), manifest.get("mol1")))
    elif diff:
        print("WARNING: scoring path differs from the commit of record:\n" + diff)
    else:
        print("scoring path byte-identical to %s (%d paths compared)"
              % (EVALUATOR_COMMIT_OF_RECORD[:8], len(_SCORING_PATH)))
    manifest["run_record"] = rec
    manifest["mode"] = "A"
    manifest["mode_note"] = (
        "MODE A: parent only, no objective. Comparable to mol2mol, random_edit and frequent_edit "
        "on these same 48 problems. NOT comparable to a goal-conditioned (mode B) model, and the "
        "two modes must never be pooled.")
    manifest["decoding_confound"] = DECODING_CONFOUND

    # ---- parse-tier accounting, because `ok` is not self-explanatory ---------------------
    #
    # adapters.attempt_summary() already computes this and its docstring says it is "reported
    # beside every result"; this runner was not reporting it.
    #
    # CORRECTED 2026-12-25. An earlier version of this block said the tier-3 fallback rate
    # measured the model failing the asked-for format. That interpretation was WRONG and the
    # measurement is why: of the 100 tier-3 accepts in the first 500 real attempts, 94 carried
    # the product field and differed from `PRODUCT:` only in CASE (`Product:` x92, `product:`
    # x2). Our marker regex was case-sensitive; the prompt never said case was load-bearing. So
    # the 26.5% was reporting our regex, not the model. Real format non-compliance among
    # accepted rows is 6 of 378, i.e. 1.6%. parsing.py now matches the marker case-insensitively
    # and the same 500 attempts re-parse to tier1 489 / tier3 6 / none 5, with `ok` rising from
    # 378 to 398 -- twenty valid products the old path discarded outright.
    #
    # The split is still reported, for the reason it was added: a fallback accept is a real
    # product but a weaker claim than a marked one, and a reader must be able to see how many
    # there were. It is no longer presented as an instruction-following score.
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
               "mode": "A", "result": {k: v for k, v in result.items() if k != "rows"}}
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
    g.add_argument("--method", default=DEFAULT_METHOD_ID)

    s = sub.add_parser("score")
    s.add_argument("--attempts", required=True)
    s.add_argument("--queries-from", default="data/baselines/e2e_rules/manifest.json")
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
