"""END-TO-END SCORING for Mol2Mol: real weights -> predictions -> evaluation CLI -> report.

WHY THIS SCRIPT EXISTS. The baselines readiness matrix carries four independent axes, and the
fourth has been zero for every method:

    interface implemented / executable inference / real-checkpoint generation / END-TO-END SCORING

Mol2Mol is the one method that already clears the third axis on CPU -- it loads the real 80 MB
REINVENT4 mol2mol_mmp prior and samples valid analogues. Nothing had ever carried that output
through `sarsmith_eval.cli` to a report, so the readiness headline's "NOTHING HAS BEEN
SCORED" was accurate. This script closes exactly that gap for exactly that method, and claims
nothing about the other ten.

WHAT IS REAL HERE AND WHAT IS NOT
  REAL  the checkpoint (sha256-pinned, verified before the run), the sampling, the parents, the
        reference products, and every number the CLI computes from them.
  NOT   anything else. `source` is declared "real" and the writer FORCES it to "fixture" if any
        stream is a stand-in, so a mislabelled run cannot render as a result.

THE SCORING POPULATION IS THE SCHEDULE. Every scheduled attempt is emitted and counted, including
refusals and unparseable draws. A query the model answered badly is a real zero in the
denominator, not a missing row.

GOAL BLINDNESS. Mol2Mol is a 2D sequence model with no goal channel, so queries are built in
Mode A (unconditioned). Running it in mode B/C would mean scoring it on a goal it provably
discards -- `Mol2MolAdapter.build_inputs` records the discarded keys -- so mode A is the honest
cell, and the adapter's own disclosure is carried onto the stream.

REFERENCE ISOLATION. One design problem is one (paper, parent, episode). The reference set D for
a query is the set of product keys the corpus records for that problem, and `build_reference_sets`
REFUSES an accidental cross-paper merge rather than widening the denominator. This script passes
reference_paper_key and reference_episode_key so the isolation is keyed, not merely detected.

HELD-OUT PROGRAMME. The FGFR4 pilot and its whole connected component are removed before parents
are chosen -- 4 papers / 99 molecules / 108 pairs, via `baselines.exclusions.fgfr4_exclusion`.

Usage:
    python experiments/covalentformer/v9_3_1/run_end_to_end_mol2mol.py \
        --n-queries 20 --attempts 8 --seed 20261224 --out data/baselines/e2e_mol2mol
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def pick_problems(n: int, seed: int):
    """Design problems: one per (paper, parent, episode), held-out programme removed.

    Stratified by the SIZE of the reference set so the sample is not all singletons: a method
    scored only on one-product problems is scored on a different task than the benchmark.
    """
    import random
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from sarsmith_eval.adapters.v93_reference import V93Reference
    from sarsmith_eval.baselines import exclusions as ex
    from sarsmith_eval.molkey import mol_key

    ref = V93Reference()
    excl = ex.fgfr4_exclusion(ref)
    pairs = ref.eligible_pairs(use="structural", dedupe_identity=True)
    before = len(pairs)
    pairs = pairs[~pairs["paper_id"].astype(str).isin(excl.papers)]
    held = set(excl.molecules)

    ep_col = "episode_uid" if "episode_uid" in pairs.columns else None
    groups = {}
    for row in pairs.itertuples(index=False):
        parent = getattr(row, "parent_smiles", None)
        product = getattr(row, "product_smiles", None)
        if not isinstance(parent, str) or not isinstance(product, str):
            continue
        m = Chem.MolFromSmiles(parent)
        if m is None or m.GetNumHeavyAtoms() < 8:
            continue
        try:
            pk, qk = mol_key(parent).key, mol_key(product).key
        except Exception:
            continue
        if pk in held or qk in held:
            continue                      # reached the programme through the pair graph
        paper = str(getattr(row, "paper_id", ""))
        epi = str(getattr(row, ep_col)) if ep_col else ""
        g = groups.setdefault((paper, pk, epi), {"paper_id": paper, "parent_key": pk,
                                                 "episode_uid": epi, "parent_smiles": parent,
                                                 "products": set()})
        g["products"].add(qk)

    cands = sorted(groups.values(), key=lambda g: (g["paper_id"], g["parent_key"],
                                                   g["episode_uid"]))
    # Stratify on |D|: 1, 2-3, 4+.
    def band(g):
        d = len(g["products"])
        return 0 if d == 1 else (1 if d <= 3 else 2)

    rng = random.Random(seed)
    by_band = {0: [], 1: [], 2: []}
    for g in cands:
        by_band[band(g)].append(g)
    out = []
    per = max(1, n // 3)
    for b in (0, 1, 2):
        rng.shuffle(by_band[b])
        out.extend(by_band[b][:per])
    rng.shuffle(out)
    return out[:n], {"eligible_pairs_before_exclusion": before,
                     "eligible_pairs_after_exclusion": int(len(pairs)),
                     "excluded_papers": sorted(excl.papers),
                     "excluded_molecules": len(excl.molecules),
                     "excluded_pairs": len(excl.pair_uids),
                     "design_problems_available": len(cands),
                     "band_sizes": {str(b): len(v) for b, v in by_band.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=20)
    ap.add_argument("--queries", default=None,
                    help="an INPUTS-ONLY E1Dev panel (E1Dev_inputs.json). Mutually exclusive "
                         "with the sampled mode-A population: these are different experiments "
                         "and their Hit@k answer different questions.")
    ap.add_argument("--scoring-only", default=None,
                    help="E1Dev_scoring_only.json. Scoring side only; never reaches a worker.")
    # 50 is the APPROVED PRODUCTION LITERATURE BUDGET (profiles.PROFILES["literature"]), with
    # prefixes 1/10/50. A manifest declaring source="real" is refused under any other budget, so
    # this default is the only one that yields a production-labelled result.
    ap.add_argument("--attempts", type=int, default=50)
    ap.add_argument("--profile", default="production", choices=("production", "fixture"),
                    help="fixture only for plumbing smoke tests; such a run is NOT a result")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default="data/baselines/e2e_mol2mol")
    a = ap.parse_args()

    from sarsmith_eval.adapters import sequence_based as sq
    from sarsmith_eval.baselines import writers
    from sarsmith_eval.generation.interface import Mode, build_query
    from sarsmith_eval import cli

    os.makedirs(a.out, exist_ok=True)

    # ---- the checkpoint, verified before anything runs ------------------------------------
    adapter = sq.Mol2MolAdapter()
    v = adapter.verify_prior()
    if not v.get("present"):
        print("BLOCKED: the mol2mol prior is not on disk. Set REINVENT4_ROOT to a REINVENT4 "
              "checkout. This script will not download anything and will not substitute a "
              "stand-in.")
        return 2
    if not v.get("matches"):
        print(f"BLOCKED: prior at {v['path']} does not match its pinned size/sha256. "
              f"got {v['size_bytes']}/{v['sha256']}, expected "
              f"{v['expected_size_bytes']}/{v['expected_sha256']}")
        return 2
    print(f"checkpoint OK  {v['path']}\n  bytes={v['size_bytes']} sha256={v['sha256']}")

    # ---- the population --------------------------------------------------------------------
    if a.queries:
        # ---- E1Dev: the SUPPLIED mode-B panel -------------------------------------------
        # Mol2Mol has no goal channel, so it runs here as a CONTEXT-BLIND control: the panel
        # is mode B, the method consumes X only, and those are two separate facts. The adapter
        # encodes the second one in the scored id (`+goal_blind`) and in a mandatory stream
        # disclosure, which is also what keeps this stream from ever merging with the legacy
        # 48-parent mode-A stream -- they carry different method ids by construction, not by
        # anyone remembering to keep two tables apart.
        from sarsmith_eval.baselines import e1dev as E
        from sarsmith_eval.generation.interface import Mode, build_query
        from sarsmith_eval.molkey import mol_key

        rows, scoring = E.resolve_panel(a.queries, a.scoring_only)
        shape = E.panel_shape(rows, scoring)
        print("E1Dev panel: " + json.dumps(shape))
        if not shape["ids_match_scoring_side"]:
            print("BLOCKED: the inputs panel and the scoring panel name different queries.")
            return 2

        queries, qmeta, pair_rows = [], {}, []
        refs_by_q = {}
        for row in E.pair_rows(scoring):
            refs_by_q.setdefault(row["query_id"], []).append(row["product_key"])
        for rec in rows:
            qid = E.query_id(rec)
            # Only the two prompt-legal fields are taken, NAMED not enumerated.
            pi = E.prompt_inputs(rec, goal_aware=True)
            queries.append((qid, build_query(query_id=qid,
                                             parent_smiles=pi["parent_smiles"],
                                             mode=Mode.B, goal_text=pi["objective"])))
            sc = scoring.get(qid, {})
            # THE PARENT KEY IS THE JOIN. build_reference_sets files a reference under
            # (parent_key, goal, paper); the scorer looks it up with mol_key(parent).key. A None
            # here files every reference under a null parent, the lookup misses, and the arm
            # scores a clean 0 that looks exactly like a model that found nothing. Measured on
            # this very stream: 79 attempts across 12 queries produced a product that IS a
            # reference of its own query while Hit@50 printed 0/46.
            pkey = mol_key(pi["parent_smiles"]).key
            qmeta[qid] = {"parent_smiles": pi["parent_smiles"], "paper_id": sc.get("paper_id"),
                          "episode_uid": None, "mode": "B", "split": "dev",
                          "parent_key": pkey, "n_reference": len(refs_by_q.get(qid, [])),
                          "objective_consumed_by_this_method": False}
            for pk in sorted(refs_by_q.get(qid, [])):
                pair_rows.append({"paper_id": sc.get("paper_id"), "episode_uid": None,
                                  "query_id": qid, "parent_key": pkey, "product_key": pk})
        mode_for_stream = Mode.B
        pop = {"source": "E1Dev supplied panel", **shape}
    else:
        problems, pop = pick_problems(a.n_queries, a.seed)
        if not problems:
            print("BLOCKED: no design problems survived selection.")
            return 2
        mode_for_stream = None  # set below, after the mode-A build
    if not a.queries:
      print(f"design problems: {len(problems)} of {pop['design_problems_available']} available; "
            f"|D| band sizes {pop['band_sizes']}")

    from sarsmith_eval.baselines.ids import stable_query_id

    if not a.queries:
      queries, qmeta, pair_rows = [], {}, []
      for g in problems:
        # CONTENT-ADDRESSED, not positional. This was `f"q{i:04d}"`, which names a query by its
        # ROW ORDER in a sample. Two consequences, both measured on the 2026-12-25 stream:
        #   * the name does not bind to a parent, so it cannot be checked against one; and
        #   * run_end_to_end_rules.py imports pick_problems from THIS module and names the very
        #     same 48 problems with stable_query_id, so the two streams carried different names
        #     for identical queries and a join on query_id silently returned zero rows.
        # The stored 48x50 stream keeps its positional names -- it is left exactly as it was
        # scored -- and data/baselines/MOL2MOL_QUERY_ID_MAP.json carries the reversible map.
        qid = stable_query_id(g["parent_smiles"], paper_id=g["paper_id"],
                              episode_uid=g["episode_uid"])
        # Mode A: Mol2Mol has no goal channel. Nothing beyond the parent crosses the boundary.
        queries.append((qid, build_query(query_id=qid, parent_smiles=g["parent_smiles"],
                                         mode=Mode.A)))
        # parent_key and n_reference are recorded because the rules manifest records them and a
        # verifier that can check one stream's identity binding but not the other's checks half
        # the comparison.
        qmeta[qid] = {"parent_smiles": g["parent_smiles"], "paper_id": g["paper_id"],
                      "episode_uid": g["episode_uid"], "mode": "A", "split": "dev",
                      "parent_key": g["parent_key"], "n_reference": len(g["products"])}
        for pk in sorted(g["products"]):
            pair_rows.append({"paper_id": g["paper_id"], "episode_uid": g["episode_uid"],
                              "parent_key": g["parent_key"], "product_key": pk})
      mode_for_stream = Mode.A

    # ---- REAL INFERENCE --------------------------------------------------------------------
    stream = writers.PredictionStream(
        # RESOLVED, not hardcoded: in mode B a goal-blind method's scored id gains the
        # `+goal_blind` qualifier and the stream gains its disclosure, which is what stops an
        # E1Dev control stream from being pooled with the legacy mode-A one.
        method_id=adapter.scored_id(mode_for_stream), checkpoint=adapter.checkpoint_id,
        condition_id="direct", seed=a.seed, budget=a.attempts, is_stand_in=False,
        policy_disclosure=adapter.stream_disclosure(mode_for_stream))

    t0 = time.time()
    status_counts = {}
    for n, (qid, q) in enumerate(queries, 1):
        for att in adapter.run(q, k=a.attempts, seed=a.seed, condition_id="direct"):
            status_counts[att.status] = status_counts.get(att.status, 0) + 1
            stream.add(att)
        if n % 5 == 0 or n == len(queries):
            print(f"  [{n}/{len(queries)}] {time.time() - t0:.1f}s  {status_counts}")
    runtime = time.time() - t0

    preds_path = os.path.join(a.out, "predictions.jsonl")
    raw_path = os.path.join(a.out, "raw_log.jsonl")
    wrote = writers.write_streams([stream], preds_path, raw_path)
    print(f"wrote {wrote['n_rows']} prediction rows (stand_in={wrote['any_stand_in']})")

    manifest = writers.build_manifest(
        [stream], qmeta, budget=a.attempts, source="real", pair_rows=pair_rows,
        primary_condition="direct",
        method_specs={adapter.scored_id(Mode.A): {
            "family": "sequence / 2D generative prior",
            "checkpoint": adapter.checkpoint_id,
            "checkpoint_sha256": v["sha256"],
            "checkpoint_bytes": v["size_bytes"],
            "device": "cpu",
            "goal_blind": True,
        }})
    # Reference isolation keyed, not merely detected: one design problem is one
    # (paper, parent, episode), and an accidental merge is an error rather than a wider D.
    # The evaluator that produced the score is part of the result. A number traceable only to a
    # working tree is what the pre-v5 scoring incident cost us a day over.
    manifest["profile"] = a.profile
    # `k_values` is the key the evaluator reads as the prefix grid (cli.py:1407). It declared
    # [1, 10, 50] under the name literature_prefixes first, which the evaluator ignored, so the
    # grid defaulted to [budget] = [50] and the production gate refused the run. The gate was
    # right: a single-prefix grid is not the approved literature schedule.
    manifest["k_values"] = [1, 10, 50]
    manifest["evaluator_commit"] = _git_rev()
    manifest["reference_paper_key"] = "paper_id"
    # E1Dev HAS NO EPISODE LEVEL. Its references are the per-query `direct` set from the
    # scoring panel, so declaring an episode key would make the evaluator demand a field the
    # panel does not carry -- and the right answer is to stop claiming a level we do not have,
    # not to invent an id to satisfy the check. The guard is correct either way: it refuses to
    # score against an empty set rather than printing the join failure as "unavailable".
    manifest["reference_episode_key"] = None if a.queries else "episode_uid"
    manifest["reference_level_note"] = (
        "matched-subset recovery against E1Dev_scoring_only.json `direct`; there is no episode "
        "or full-paper level in this panel and none is implied" if a.queries else
        "episode-keyed reference sets from the sampled mode-A population")
    manifest["merge_reference_papers"] = False
    manifest["run_record"] = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_rev": _git_rev(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": "cpu",
        "wall_seconds": round(runtime, 2),
        "attempts_total": sum(status_counts.values()),
        "native_status_counts": status_counts,
        "population": pop,
        "seed": a.seed,
        "n_queries": len(queries),
        "attempts_per_query": a.attempts,
        "profile": a.profile,
        "evaluator_commit": _git_rev(),
        "prefix_discipline": (
            "ONE sampler.sample() call per query at the maximum scheduled budget; every prefix is "
            "the first N of that one ordered stream. Invalid and missing attempt POSITIONS are "
            "preserved in place (missing draws are status 'empty' with a note), so a prefix of N "
            "is the first N draws and not the first N usable ones. Mol2Mol is NOT prefix-stable "
            "across budgets -- measured: prefix(4) of a k=8 run != a k=4 run -- so a prefix must "
            "never be obtained by re-running at a smaller k."),
    }
    man_path = os.path.join(a.out, "manifest.json")
    writers.write_manifest(man_path, manifest)

    if manifest["source"] != "real":
        print(f"REFUSING TO SCORE: the writer forced source to {manifest['source']!r} "
              f"({manifest['generation_record'].get('source_forced_reason')})")
        return 3

    # ---- SCORING ---------------------------------------------------------------------------
    report_dir = os.path.join(a.out, "report")
    res = cli.run(preds_path, man_path, report_dir)

    # THE REFERENCE-JOIN GATE. Refuses to let a score out when a broken join could explain it:
    # a product equal to a reference of its OWN query is a hit by definition, so same-query
    # matches with a zero Hit@k cannot both be right. Rejected, not warned about -- a warning
    # beside a plausible zero gets read past, and 0/46 for a context-blind control is the most
    # plausible zero there is.
    from sarsmith_eval.baselines.join_gate import gate_a_scored_stream
    _gate = gate_a_scored_stream(preds_path, man_path,
                                 os.path.join(report_dir, "report.json"),
                                 label=os.path.basename(a.out))
    print("join gate: %d same-query / %d cross-query matches over %d queries -- PASSED"
          % (_gate["n_same_query_matches"], _gate["n_cross_query_matches"],
             _gate["n_queries_with_a_same_query_match"]))
    print(f"\nSCORED. report -> {report_dir}")
    summary = {"checkpoint": v, "run_record": manifest["run_record"],
               "report_dir": report_dir, "predictions": preds_path,
               "cli_result_keys": sorted(res) if isinstance(res, dict) else str(type(res))}
    with open(os.path.join(a.out, "E2E_SUMMARY.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
