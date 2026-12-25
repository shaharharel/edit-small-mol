#!/usr/bin/env python
"""Both rule baselines through the COMPLETE evaluator, on a provisional development vocabulary.

random_edit and frequent_edit are the two controls. They share one vocabulary, so they share a
"checkpoint", but they are two METHODS with two priors (uniform vs paper-support) and they are
written as two streams with two method ids. The per-method checkpoint rule is what lets one run
carry both without averaging them.

*** EVERY NUMBER THIS PRODUCES IS PROVISIONAL AND IS NOT A BENCHMARK RESULT. ***
The vocabulary is a development build that excludes the held-out FGFR4 programme and its connected
component; the FINAL benchmark vocabulary must be rebuilt from the frozen TRAINING partition only.
That caveat is written into the manifest, the summary and this docstring rather than living in a
message, because an artifact outlives the conversation that produced it.

The schedule IS the production literature schedule -- 50 attempts, prefixes 1/10/50 -- so the
mechanics are exercised exactly as they will be at benchmark time. A provisional VOCABULARY and a
production SCHEDULE are independent facts and conflating them would hide which one is provisional.

Usage:
    REINVENT4_ROOT=... PYTHONPATH=src python \
        experiments/covalentformer/v9_3_1/run_end_to_end_rules.py \
        --n-queries 48 --attempts 50 --out data/baselines/e2e_rules
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

PROVISIONAL_DEV = (
    "PROVISIONAL DEVELOPMENT VOCABULARY -- NOT A BENCHMARK RESULT. Built from the development "
    "partition with the held-out FGFR4 programme and its connected component removed. The final "
    "benchmark vocabulary must be rebuilt from the FROZEN TRAINING partition only; the splits are "
    "not frozen (is_frozen: false) and no rule-baseline number may be reported as a scored "
    "benchmark result until they are.")


def _disclosure_for(vocab_json: dict, split_status: str) -> str:
    """DERIVE the disclosure from the vocabulary actually loaded; never assert it.

    The hardcoded text above described a development build. Once a train-only vocabulary was
    mined, that text MISDESCRIBED the run it was attached to -- it still claimed the development
    partition, and it still demanded a rebuild that had already happened. A policy disclosure is
    part of the scored identity (`<method> + <policy>`), so a stale one mislabels a correct
    artifact just as surely as a wrong number misreports it.

    The remaining limitation is real but DIFFERENT from the one the old text named: the split
    assignment itself is still PROVISIONAL, so the partition this was mined from is not frozen.
    Saying so precisely is the point -- "not a benchmark result" for the right reason.
    """
    prov = (vocab_json.get("provenance") or {})
    partition = str(prov.get("partition", "UNSTATED"))
    train_only = partition.startswith("TRAIN_ONLY")
    frozen_split = str(split_status).upper() == "FROZEN"
    if not train_only:
        return PROVISIONAL_DEV
    if not frozen_split:
        return (
            "TRAIN-ONLY VOCABULARY, UNFROZEN SPLITS -- NOT YET A BENCHMARK RESULT. Mined from "
            "the training partition alone (%s), so these controls have NOT seen the evaluation "
            "papers' transforms: that leak is closed. What remains is that the split assignment "
            "is still PROVISIONAL, so the partition itself may change. The number is sound for "
            "the split as it stands and is not a frozen benchmark figure." % partition)
    return ("FROZEN TRAIN-ONLY VOCABULARY. Mined from the frozen training partition alone (%s); "
            "the controls have not seen the evaluation papers' transforms." % partition)


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=48)
    ap.add_argument("--attempts", type=int, default=50,
                    help="production literature budget; prefixes 1/10/50 are derived from it")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--vocab", default="data/baselines/vocab_dev_full.json")
    ap.add_argument("--queries", default=None,
                    help="an INPUTS-ONLY E1Dev panel. The sampled mode-A population and this "
                         "panel are different experiments; their Hit@k are not pooled.")
    ap.add_argument("--scoring-only", default=None,
                    help="E1Dev_scoring_only.json. Scoring side only; never reaches a worker.")
    ap.add_argument("--profile", default="production", choices=("production", "fixture"))
    ap.add_argument("--out", default="data/baselines/e2e_rules")
    a = ap.parse_args()

    from sarsmith_eval import cli
    from sarsmith_eval.baselines import rules, vocabulary, writers
    from sarsmith_eval.baselines.ids import stable_query_id
    from run_end_to_end_mol2mol import pick_problems          # shared query population

    vocab_path = os.path.join(REPO, a.vocab)
    if not os.path.exists(vocab_path):
        print(f"BLOCKED: no vocabulary at {vocab_path}")
        return 2
    vocab = vocabulary.TransformVocabulary.from_json(vocab_path)
    _vj = json.load(open(vocab_path))
    try:
        _split_status = json.load(open(os.path.join(
            REPO, "data", "covf_v93_panels", "SPLIT_ASSIGNMENT.json"))).get("status", "UNKNOWN")
    except Exception:                                                     # noqa: BLE001
        _split_status = "UNKNOWN"
    PROVISIONAL = _disclosure_for(_vj, _split_status)
    print("disclosure (derived from the loaded vocabulary): " + PROVISIONAL[:90] + "...")
    vmeta = _vj.get("meta", {}) or {}
    fingerprint = _vj.get("fingerprint") or vmeta.get("fingerprint") or "nofingerprint"
    if vmeta.get("is_frozen"):
        print("NOTE: this vocabulary declares is_frozen=true; the provisional label may be stale.")
    # The vocabulary IS the checkpoint for a rule baseline: it is the only learned artifact.
    #
    # The id pins the TRANSFORM SET, not only the provenance. `provenance.fingerprint()` hashes
    # the provenance dict -- counts and labels -- so it moves when nothing about the vocabulary
    # moved, and, far worse, it would NOT move if the transforms changed while the counts held.
    # Measured: two builds from byte-identical input gave mcs_timeout 147 vs 144 and
    # identity_transform 28 vs 27 (RDKit's MCS timeout is WALL-CLOCK bounded, so CPU contention
    # reclassifies pairs), which changed the fingerprint 6163f238 -> 192125b2 while the transform
    # set stayed at 528. A checkpoint id that cannot detect a content change is not pinning the
    # thing it exists to pin.
    _content = hashlib.sha256(
        json.dumps(_vj["transforms"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    ck = f"vocab/{os.path.basename(a.vocab)}@{fingerprint}+content.{_content}"
    print(f"vocabulary: {len(vocab.transforms):,} transforms   checkpoint id: {ck}")

    qmeta, queries = {}, []
    if a.queries:
        # ---- E1Dev: the supplied mode-B panel, answered by two CONTEXT-BLIND controls --------
        # The rule methods consume X only. The objective is withheld at the boundary rather than
        # passed and ignored, so "these controls did not see G" is a property of the code.
        from sarsmith_eval.baselines import e1dev as E
        from sarsmith_eval.molkey import mol_key

        rows, scoring = E.resolve_panel(a.queries, a.scoring_only)
        shape = E.panel_shape(rows, scoring)
        print("E1Dev panel: " + json.dumps(shape))
        if not shape["ids_match_scoring_side"]:
            print("BLOCKED: the inputs panel and the scoring panel name different queries.")
            return 2
        refs_by_q = {}
        for row in E.pair_rows(scoring):
            refs_by_q.setdefault(row["query_id"], []).append(row["product_key"])
        for rec in rows:
            qid = E.query_id(rec)
            pi = E.prompt_inputs(rec, goal_aware=False)      # X only, withheld at the boundary
            sc = scoring.get(qid, {})
            # parent_key is THE JOIN: build_reference_sets files references under it and the
            # scorer looks them up with mol_key(parent).key. A None here files every reference
            # under a null parent and the arm scores a clean 0 that looks like a real result --
            # measured on the Mol2Mol E1Dev stream, 0/46 where the truth was 12/46.
            pkey = mol_key(pi["parent_smiles"]).key
            g = {"parent_smiles": pi["parent_smiles"], "paper_id": sc.get("paper_id"),
                 "parent_key": pkey, "episode_uid": None,
                 "products": sorted(refs_by_q.get(qid, []))}
            queries.append((qid, g))
            qmeta[qid] = {"mode": "B", "parent_smiles": g["parent_smiles"],
                          "paper_id": g["paper_id"], "parent_key": pkey,
                          "episode_uid": None, "n_reference": len(g["products"]),
                          "objective_consumed_by_this_method": False}
        popmeta = {"source": "E1Dev supplied panel", **shape}
    else:
        problems, popmeta = pick_problems(a.n_queries, a.seed)
        print(f"design problems: {len(problems)}  (available {popmeta['design_problems_available']})")
        if not problems:
            print("BLOCKED: no eligible design problems")
            return 2

        # One query id per design problem, derived from the WHOLE canonical parent plus its context.
        for g in problems:
            qid = stable_query_id(g["parent_smiles"], paper_id=g["paper_id"],
                                  episode_uid=g["episode_uid"])
            queries.append((qid, g))
            qmeta[qid] = {"mode": "A", "parent_smiles": g["parent_smiles"],
                          "paper_id": g["paper_id"], "parent_key": g["parent_key"],
                          "episode_uid": g["episode_uid"], "n_reference": len(g["products"])}

    t0 = time.time()
    streams, status_counts = [], {}
    for method in ("random_edit", "frequent_edit"):
        st = writers.PredictionStream(
            method_id=method, checkpoint=ck, condition_id="direct", seed=a.seed,
            budget=a.attempts, is_stand_in=False, policy_disclosure=PROVISIONAL)
        counts = Counter()
        for qid, g in queries:
            # ONE ordered stream per (query, method, seed), generated at the MAXIMUM budget.
            # Every prefix is the first N of this list; nothing is regenerated per K. Invalid and
            # no_match attempts keep their POSITION, so prefix(10) is the first ten draws and not
            # the first ten usable ones.
            atts = rules.generate(vocab=vocab, parent_smiles=g["parent_smiles"], query_id=qid,
                                  method=method, condition="direct", seed=a.seed, k=a.attempts)
            if len(atts) != a.attempts:
                print(f"BLOCKED: {method} returned {len(atts)} attempts for a budget of "
                      f"{a.attempts} on {qid}; the accounting is broken, refusing to score")
                return 2
            for at in atts:
                counts[at.status] += 1
                st.add(at)
        streams.append(st)
        status_counts[method] = dict(counts)
        print(f"  {method:15s} " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    wall = time.time() - t0

    out_dir = os.path.join(REPO, a.out)
    os.makedirs(out_dir, exist_ok=True)
    preds_path = os.path.join(out_dir, "predictions.jsonl")
    man_path = os.path.join(out_dir, "manifest.json")
    report_dir = os.path.join(out_dir, "report")

    pair_rows = [{"paper_id": g["paper_id"], "parent_key": g["parent_key"],
                  "episode_uid": g["episode_uid"], "product_key": pk}
                 for _qid, g in queries for pk in sorted(g["products"])]

    raw_path = os.path.join(out_dir, "raw_log.jsonl")
    wrote = writers.write_streams(streams, preds_path, raw_path)
    print(f"wrote {wrote['n_rows']} prediction rows (stand_in={wrote['any_stand_in']})")

    manifest = writers.build_manifest(
        streams, qmeta, budget=a.attempts, source="real", pair_rows=pair_rows,
        primary_condition="direct",
        method_specs={m: {"family": "rule baseline (vocabulary-driven)",
                          "checkpoint": ck,
                          "vocabulary_transforms": len(vocab.transforms),
                          "vocabulary_fingerprint": fingerprint,
                          "device": "cpu",
                          "goal_blind": True,
                          "provisional": PROVISIONAL}
                      for m in ("random_edit", "frequent_edit")})
    manifest["reference_paper_key"] = "paper_id"
    # E1Dev has no episode level; declaring one makes the evaluator demand a field the panel
    # does not carry. Stop claiming a level we do not have rather than inventing an id.
    manifest["reference_episode_key"] = None if a.queries else "episode_uid"
    manifest["merge_reference_papers"] = False
    manifest["profile"] = a.profile
    manifest["k_values"] = [1, 10, 50]              # the key the evaluator reads (cli.py:1407)
    manifest["evaluator_commit"] = _git_rev()
    from sarsmith_eval.baselines.provenance import generator_record
    manifest["generator"] = generator_record(REPO, __file__)
    # Comparability with the streams scored at the commit of record is MEASURED, not assumed.
    # This stream shipped once without it, which is how an archive ends up carrying a stream
    # whose comparability nobody can establish -- see baselines/provenance.py.
    from sarsmith_eval.baselines.provenance import scoring_path_identity
    manifest["scoring_path_identity"] = scoring_path_identity(
        REPO, "bfdbd1ad7b0c57d67d31192625be0e3e84027a84", _git_rev(), manifest)
    manifest["provisional"] = True
    manifest["provisional_reason"] = PROVISIONAL
    manifest["run_record"] = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_rev": _git_rev(),
        "evaluator_commit": _git_rev(),
        "platform": f"{platform.system()} {platform.machine()} python {platform.python_version()}",
        "wall_seconds": round(wall, 1),
        "vocabulary": {"path": a.vocab, "transforms": len(vocab.transforms),
                       "fingerprint": fingerprint,
                       "is_frozen": bool(vmeta.get("is_frozen", False))},
        "status_counts": status_counts,
        "population": popmeta,
        "attempts_per_query": a.attempts,
        "profile": a.profile,
        "provisional": PROVISIONAL,
        "prefix_discipline": (
            "ONE rules.generate call per (query, method) at the maximum scheduled budget; every "
            "prefix is the first N of that one ordered list. invalid and no_match attempts keep "
            "their positions, so a prefix of N is the first N DRAWS."),
    }
    if manifest.get("source") != "real":
        print(f"REFUSING TO SCORE: writer forced source to {manifest.get('source')!r}")
        return 2
    with open(man_path, "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    print(f"\nscoring through sarsmith_eval.cli at {_git_rev()[:12]} ...")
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
    print(f"SCORED -> {report_dir}")

    with open(os.path.join(out_dir, "E2E_SUMMARY.json"), "w") as fh:
        json.dump({"checkpoint": ck, "run_record": manifest["run_record"],
                   "provisional": PROVISIONAL, "result": str(res)[:400]}, fh, indent=2,
                  default=str)
    print("\n*** " + PROVISIONAL + " ***")
    return 0


if __name__ == "__main__":
    sys.exit(main())
