"""Prepare the DrugAssist E2Dev run: export queries, and PROVE the prompt contract before GPU time.

WHY A NEW SCRIPT RATHER THAN AN EDIT. `run_end_to_end_drugassist.py` is the provenance-recorded
artifact for the E1Dev stream -- its sha256 is stored in that stream's manifest -- and its
`op_generate` hardcodes `Mode.A` with no objective. Editing it would change a recorded hash and
would not be a smaller change than this. The generation loop below is short because the real
logic lives in `sarsmith_eval.baselines.lm.adapters`, which both scripts share.

THE CONTRACT CONTROL, and it is the whole point of `preflight`:
    the E1Dev attempts stream STORES its prompts (2,300 of 2,300 carry the goal line), so the
    Mode B template can be checked rather than trusted. `preflight` rebuilds all 46 E1Dev prompts
    from the current tree and requires them BYTE-IDENTICAL to the stored ones. Measured: 46 of 46.
    A template drift therefore refuses here, on CPU, in seconds -- not after hours of generation
    that silently answered a different question.

    It uses a StubBackend carrying only the declared checkpoint id: prompt construction is tested
    WITHOUT weights, so the control costs nothing and cannot be skipped for being expensive.

MEASURED COST, from the E1Dev run's own record, two routes agreeing to 2 seconds
(`wall_seconds_at_last_query` 7,725 s; sum of per-attempt `runtime` 7,723 s):
    3.36 s/attempt mean (median 3.08, p90 5.07) at batch_size 1, fp16, Tesla V100-SXM2-16GB
    E2Dev 381 x 50 = 19,050 attempts  ->  ~17.8 h of generation, plus 331 s model load

**DO NOT BATCH TO MAKE THAT FIT WITHOUT SAYING SO.** Independent per-attempt sampling at batch 1
and at batch 8 are not the same RNG draw, so a batched run is a DIFFERENT CONDITION and will not
be bit-identical to the E1Dev reference. Reducing K is also a separate declared experiment, since
exact prefix continuation needs the RNG state at attempt k, which this path does not checkpoint.
Either is legitimate if DECLARED; neither is legitimate as a quiet fit.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from sarsmith_eval.baselines.lm import adapters as ad                  # noqa: E402
from sarsmith_eval.generation.interface import GenerationQuery, Mode   # noqa: E402

METHOD_ID = "drugassist"
SEED = 20261222
CONDITION = "e2dev_direct"
GOAL_LINE = "Design goal:"
E1_ATTEMPTS = "data/baselines/e1dev_drugassist/attempts.jsonl"
E1_MANIFEST = "data/baselines/e1dev_drugassist/manifest.json"
MEASURED_S_PER_ATTEMPT = 3.36


def _stub_adapter():
    spec = ad.get(METHOD_ID)

    class StubBackend:
        """Identity only: satisfies the adapter's checkpoint refusal, holds no weights."""
        checkpoint_id = spec.checkpoint.checkpoint_id

        def generate(self, *a, **k):
            raise AssertionError("StubBackend cannot generate; prompt-only")

    return ad.LanguageModelAdapter(spec, StubBackend()), spec


def op_preflight(a) -> int:
    """Refuse unless the current tree rebuilds the E1Dev Mode B prompts byte-for-byte."""
    if not (os.path.exists(E1_ATTEMPTS) and os.path.exists(E1_MANIFEST)):
        print("REFUSED: the E1Dev stream is absent, so the prompt contract cannot be checked.")
        print("         %s / %s" % (E1_ATTEMPTS, E1_MANIFEST))
        return 2                       # absent control is NOT a pass
    adapter, spec = _stub_adapter()
    man = json.load(open(E1_MANIFEST))
    stored = {}
    with open(E1_ATTEMPTS) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                stored.setdefault(r["query_id"], r["prompt"])
    ok, bad = 0, []
    for q, s in stored.items():
        mo = re.search(r"\n%s (.*?)\n" % GOAL_LINE, s, re.S)
        gq = GenerationQuery(query_id=q, mode=Mode.B,
                             parent_smiles=man["queries"][q]["parent_smiles"],
                             goal_text=mo.group(1) if mo else None)
        try:
            built = adapter.build_prompt(gq)
        except Exception as e:                                        # noqa: BLE001
            bad.append((q, "%s: %s" % (type(e).__name__, str(e)[:60]))); continue
        if built == s:
            ok += 1
        else:
            bad.append((q, "differs (stored %d chars, rebuilt %d)" % (len(s), len(built))))
    print("=== prompt contract: rebuild the E1Dev Mode B prompts from the CURRENT tree ===")
    print("   byte-identical: %d of %d" % (ok, len(stored)))
    print("   checkpoint    : %s" % spec.checkpoint.checkpoint_id)
    print("   decoding      : %s" % spec.decoding.to_generate_kwargs())
    print("   NOTE: decoding settings are OURS, not upstream's -- blazerye/DrugAssist-7B")
    print("         publishes no recommended sampling configuration.")
    if bad:
        print("   REFUSED: %d prompt(s) not reproduced:" % len(bad))
        for q, why in bad[:5]:
            print("      %s  %s" % (q, why))
        return 3
    print("   PASS: the Mode B template in this tree is the one that produced the reference.")
    return 0


def op_export(a) -> int:
    """E2Dev panel -> a queries file in the shape the generate step consumes."""
    if op_preflight(a) != 0:
        print("REFUSED: not exporting against an unverified prompt contract.")
        return 3
    inputs = json.load(open(a.inputs))
    queries, skipped = [], []
    for rec in inputs:
        qid = rec["join_keys"]["query_id"]
        parent = rec["inputs"].get("parent_smiles")
        goal = rec["inputs"].get("objective")
        if not parent or not goal:
            skipped.append({"query_id": qid, "parent": bool(parent), "goal": bool(goal)})
            continue
        queries.append({"query_id": qid, "parent_smiles": parent,
                        "mode": "B", "goal_text": goal})
    print()
    print("=== E2Dev query export ===")
    print("   panel records          %d" % len(inputs))
    print("   exported queries       %d" % len(queries))
    print("   SKIPPED (missing parent or goal) %d" % len(skipped))
    if skipped:
        for s in skipped[:5]:
            print("      %s parent=%s goal=%s" % (s["query_id"], s["parent"], s["goal"]))
        print("   REFUSED: a goal-conditioned arm must not silently drop goal-less queries.")
        return 4
    # The adapter is goal_blind=False, so Mode B means the objective IS consumed. Record it,
    # because filing a goal-consuming model as goal-blind inverts what its score means.
    spec = ad.get(METHOD_ID)
    payload = {"queries": queries, "mode": "B", "panel": "E2Dev",
               "method_id": METHOD_ID, "seed": SEED, "condition_id": CONDITION,
               "goal_blind": bool(getattr(spec, "goal_blind", False)),
               "objective_consumed_by_this_method": True,
               "exported_fields": ["query_id", "parent_smiles", "mode", "goal_text"],
               "prompt_contract": "verified byte-identical against the E1Dev stored prompts",
               "source_inputs": a.inputs,
               "source_sha256": hashlib.sha256(open(a.inputs, "rb").read()).hexdigest()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(payload, open(a.out, "w"), indent=1)
    tot = len(queries) * a.attempts
    print("   attempts scheduled     %d x %d = %d" % (len(queries), a.attempts, tot))
    print("   MEASURED cost          %.2f s/attempt -> %.1f h generation + 331 s load"
          % (MEASURED_S_PER_ATTEMPT, tot * MEASURED_S_PER_ATTEMPT / 3600))
    print("   batch_size 1 is the REFERENCE condition; batching changes the RNG draw and is")
    print("   a different condition that must be declared, never a quiet fit to the clock.")
    print("   wrote %s" % a.out)
    return 0


def op_generate(a) -> int:
    """Mode B generation. Kept separate from the E1Dev script, whose op_generate is Mode A."""
    import torch
    from sarsmith_eval.baselines.lm.backends import HFCausalBackend
    if op_preflight(a) != 0:
        print("REFUSED: not generating against an unverified prompt contract.")
        return 3
    payload = json.load(open(a.queries))
    if payload.get("mode") != "B":
        print("REFUSED: queries file declares mode %r; this path is Mode B only."
              % payload.get("mode"))
        return 5
    queries = payload["queries"]
    spec = ad.get(METHOD_ID)
    ck = spec.checkpoint.checkpoint_id
    backend = HFCausalBackend(a.weights, checkpoint_id=ck, device=a.device, dtype=a.dtype,
                              local_files_only=True)
    adapter = ad.LanguageModelAdapter(spec, backend)
    t0 = time.time()
    _ = backend.model
    load_s = time.time() - t0
    gpu = {}
    if a.device.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "total_bytes": p.total_memory,
               "compute_capability": "%d.%d" % (p.major, p.minor)}
        torch.cuda.reset_peak_memory_stats()
    print("loaded in %.1fs gpu=%s" % (load_s, gpu))
    from dataclasses import asdict
    from collections import Counter
    counts: Counter = Counter()
    fh = open(a.out, "w")
    t1 = time.time()
    for i, q in enumerate(queries, 1):
        gq = GenerationQuery(query_id=q["query_id"], mode=Mode.B,
                             parent_smiles=q["parent_smiles"], goal_text=q["goal_text"])
        for att in adapter.run_query(gq, k=a.attempts, seed=SEED, condition_id=CONDITION):
            counts[att.status] += 1
            fh.write(json.dumps(asdict(att), sort_keys=True) + "\n")
        fh.flush()
        el = time.time() - t1
        print("  [%d/%d] %.0fs (%.2fs/attempt) %s"
              % (i, len(queries), el, el / max(1, i * a.attempts), dict(counts)), flush=True)
    fh.close()
    rec = {"method_id": METHOD_ID, "checkpoint_id": ck, "mode": "B", "panel": payload["panel"],
           "seed": SEED, "condition_id": CONDITION, "attempts_per_query": a.attempts,
           "n_queries": len(queries), "attempts_total": sum(counts.values()),
           "status_counts": dict(counts), "device": a.device, "dtype": a.dtype,
           "batch_size": 1, "gpu": gpu, "load_seconds": round(load_s, 1),
           "wall_seconds": round(time.time() - t1, 1),
           "peak_memory_allocated_bytes": (torch.cuda.max_memory_allocated()
                                           if a.device.startswith("cuda") else None),
           "decoding": asdict(spec.decoding),
           "prompt_contract": "verified byte-identical against the E1Dev stored prompts"}
    json.dump(rec, open(a.out + ".run_record.json", "w"), indent=1)
    print(json.dumps(rec, indent=1, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="op", required=True)
    p = sub.add_parser("preflight"); p.set_defaults(fn=op_preflight)
    e = sub.add_parser("export"); e.set_defaults(fn=op_export)
    e.add_argument("--inputs", default="data/e2dev_panel/E2Dev_inputs.json")
    e.add_argument("--attempts", type=int, default=50)
    e.add_argument("--out", required=True)
    g = sub.add_parser("generate"); g.set_defaults(fn=op_generate)
    g.add_argument("--queries", required=True)
    g.add_argument("--weights", required=True)
    g.add_argument("--attempts", type=int, default=50)
    g.add_argument("--device", default="cuda")
    g.add_argument("--dtype", default="float16")
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
